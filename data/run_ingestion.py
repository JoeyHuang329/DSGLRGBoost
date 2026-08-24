#!/usr/bin/env python3
"""
run_ingestion.py
================
Dataset Ingestion 的唯一進入點。

    python -m data.run_ingestion --dataset dgraphfin
    python -m data.run_ingestion --dataset elliptic --cut-points 0 34 39 49
    python -m data.run_ingestion --dataset amazon   --split-protocol random --seed 42
    python -m data.run_ingestion --dataset creditcard --allow-empty-graph
    python -m data.run_ingestion --dataset all --dry-run

執行順序 (Regulation §19 的核心原則，不可調換)::

    adapter.build()
        -> schema check
        -> label audit
        -> birth time  (Eq.2)
        -> split       (OOT / random)
        -> prior & mu  (只讀 training labels)
        -> feature canonicalization (只由 training rows fit)
        -> PIT snapshots
        -> temporal / leakage / graph checks
        -> sanity gate
        -> 落地 + ingestion_report.json

「feature 在 split 之後才擬合」是本順序唯一不可妥協的地方：
任何在切分前計算的統計量都是 preprocessing leakage (Regulation §6, Rule 4)。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# 允許以腳本或模組兩種方式執行
if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import describe_provenance, load_config, get_path
from data.adapters import ADAPTER_REGISTRY, EXECUTION_ORDER, get_adapter

from data.canonical.constants import (
    LABEL_FRAUD,
    PHASES,
    SNAPSHOT_POLICY_FULL,
    SNAPSHOT_POLICY_PIT,
    SPLIT_TRAIN,
    TEMPORAL_UNAVAILABLE,
    unresolved_reviews,
)
from data.canonical.io import write_all, write_json
from data.canonical.schema import CanonicalGraph
from data.preprocessing.cutpoints import derive_cut_points, label_drift
from data.preprocessing import (
    FeatureCanonicalizer,
    assert_no_label_derived_features,
    audit_labels,
    build_all_snapshots,
    compute_birth_time,
    compute_prior,
    oot_split,
    random_split,
)
from data.validation import (
    check_graph,
    check_schema,
    check_temporal,
    format_gate_table,
    run_leakage_audit,
    run_sanity_gate,
)

FRAMEWORK_VERSION = "0.2.0-ingestion"


# --------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DSGLRGBoost Dataset Ingestion (canonical schema + leakage audit)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", required=True,
                   choices=sorted(ADAPTER_REGISTRY) + ["all"],
                   help="要攝取的資料集；'all' 依 Regulation §22 的建議順序逐一執行。")
    p.add_argument("--config-dir", default="configs",
                   help="設定檔目錄；讀 base.yaml 與 <dataset>.yaml。")
    p.add_argument("--raw-root", default="data",
                   help="原始資料根目錄 (會依序搜尋 <root>/raw/ 與 <root>/)。")
    p.add_argument("--out-root", default="data/processed",
                   help="canonical artefact 的輸出根目錄。")

    # ---- split ----
    p.add_argument("--split-protocol", default=None, choices=["oot", "random", "both"],
                   help=("oot / random / both。temporal 資料集兩者皆可，"
                         "輸出分別落在 processed/<dataset>/<protocol>/；"
                         "未指定時採設定檔的 split.protocol。"))
    p.add_argument("--warmup-edge-fraction", type=float, default=None,
                   help="暖機期：累積邊質量達此比例的最早時間步即為 T_warm。")
    p.add_argument("--oot-ratios", nargs=3, type=float, default=None,
                   metavar=("TRAIN", "VAL", "TEST"),
                   help="OOT 目標比例（對可監督節點而言），切點由資料導出。")
    p.add_argument("--cut-points", nargs=4, type=int, default=None,
                   metavar=("T_WARM", "T_TRAIN", "T_VAL", "T_TEST"),
                   help="OOT 切分點；未指定則採該資料集的預設值。")
    p.add_argument("--random-ratios", nargs=3, type=float, default=None,
                   metavar=("TRAIN", "VAL", "TEST"),
                   help="random split 比例，預設見 <<REVIEW:STATIC_SPLIT_RATIO>>。")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--birth-time-source", default=None,
                   choices=["auto", "node_time", "edge_min"],
                   help="未指定時採設定檔的 split.oot.birth_time_source。")
    p.add_argument("--verify-birth-time", action="store_true",
                   help="以 np.minimum.at 交叉驗證 birth time (小圖建議開啟)。")

    # ---- feature ----
    p.add_argument("--normalize", default=None, choices=["none", "standard", "robust"])
    p.add_argument("--nan-policy", default="keep", choices=["keep", "median"])
    p.add_argument("--categorical-max-cardinality", type=int, default=16)

    # ---- graph ----
    p.add_argument("--relations", nargs="*", default=None,
                   help="multi-relation 資料集要保留的 relation key 子集。")
    p.add_argument("--no-per-relation-snapshots", action="store_true",
                   help="不輸出 per-relation CSR (省記憶體，但 R1/R3 實驗將無法直接使用)。")
    p.add_argument("--per-relation-max-nodes", type=int, default=1_000_000,
                   help="超過此節點數就不輸出 per-relation CSR：每個 relation 的 indptr "
                        "就要 4(N+1) bytes，DGraph-Fin 的 11 個 relation × 3 個 phase "
                        "會吃掉約 0.5 GB，違反 <1 GB 的記憶體帳本。")


    # ---- adapter 專屬 ----
    p.add_argument("--dgraphfin-missing-sentinel", type=float, default=None,
                   help="覆寫缺失值哨兵（已裁決為 -1）；傳 nan 可停用。")
    p.add_argument("--elliptic-edge-time-rule", default=None, choices=["max", "min"])

    # ---- 其他 ----
    p.add_argument("--strict", action="store_true",
                   help="任一檢查失敗即以非零狀態碼結束。")
    p.add_argument("--dry-run", action="store_true", help="只跑檢查，不寫檔。")
    p.add_argument("--no-parquet", action="store_true")
    p.add_argument("--resolve-review", nargs="*", default=[],
                   help="宣告某些 <<REVIEW:...>> 已經人工確認 (寫入報告)。")
    return p


# --------------------------------------------------------------------------
def adapter_options(args: argparse.Namespace, dataset: str,
                    cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or {}
    opts: Dict[str, Any] = {}
    relations = args.relations or get_path(cfg, "graph_construction.relations")
    if dataset in ("amazon", "yelpchi") and relations:
        opts["relations"] = list(relations)
    if dataset == "dgraphfin" and args.dgraphfin_missing_sentinel is not None:
        opts["missing_sentinel"] = args.dgraphfin_missing_sentinel
    rule = args.elliptic_edge_time_rule or get_path(cfg, "temporal.edge_time_rule")
    if dataset == "elliptic" and rule:
        opts["edge_time_rule"] = rule
    return opts


def resolve_split_plan(G: CanonicalGraph, cfg: Dict[str, Any],
                       args: argparse.Namespace) -> Dict[str, Any]:
    """
    由設定檔與資料共同決定切分計畫。**不含任何硬編碼的時間常數。**

    回傳 dict：protocol、ratios、warmup_edge_fraction、explicit_cut_points、seed。
    """
    is_temporal = G.temporal_capability != TEMPORAL_UNAVAILABLE
    protocol = args.split_protocol or get_path(cfg, "split.protocol", "oot" if is_temporal else "random")
    if protocol == "oot" and not is_temporal:
        raise ValueError(
            f"{G.dataset_name} 沒有可靠的時間語義（temporal_capability="
            f"{G.temporal_capability}），不得使用 OOT 切分。")
    plan = {
        "protocol": protocol,
        "seed": args.seed if args.seed is not None else get_path(cfg, "split.seed", 42),
        "oot_ratios": (tuple(args.oot_ratios) if args.oot_ratios
                       else tuple(get_path(cfg, "split.oot.ratios", [0.70, 0.15, 0.15]))),
        "random_ratios": (tuple(args.random_ratios) if args.random_ratios
                          else tuple(get_path(cfg, "split.random.ratios", [0.70, 0.15, 0.15]))),
        "stratify": bool(get_path(cfg, "split.random.stratify", True)),
        "warmup_edge_fraction": (args.warmup_edge_fraction
                                 if args.warmup_edge_fraction is not None
                                 else float(get_path(cfg, "split.oot.warmup_edge_fraction", 0.05))),
        "explicit_cut_points": (tuple(args.cut_points) if args.cut_points
                                else get_path(cfg, "split.oot.explicit_cut_points")),
        "birth_time_source": (args.birth_time_source
                              or get_path(cfg, "split.oot.birth_time_source", "edge_min")),
        "snapshot_policy": get_path(
            cfg, "split.snapshot_policy",
            SNAPSHOT_POLICY_PIT if protocol == "oot" else SNAPSHOT_POLICY_FULL),
    }
    return plan


def load_manifest(dataset: str, out_root: str) -> Optional[Dict[str, Any]]:
    """讀取既有的 generate_manifest_*.py 產物，作為交叉比對基準 (Regulation §2)。"""
    for cand in (os.path.join(out_root, f"{dataset}_manifest.json"),
                 os.path.join(os.path.dirname(out_root), "processed", f"{dataset}_manifest.json")):
        if os.path.exists(cand):
            with open(cand, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


def crosscheck_manifest(G: CanonicalGraph, manifest: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Regulation §2 的目的是「防止不同資料集在研究中被默默賦予不同解釋」。
    這裡把 manifest 與 canonical graph 的數字對起來；不一致不必然是錯，
    但必須被看見 (例如 Elliptic 的 node_count 相同、edge_count 因端點缺失而略少)。
    """
    if manifest is None:
        return {"status": "SKIPPED", "reason": "找不到對應的 *_manifest.json"}
    topo = manifest.get("topology", {})
    out: Dict[str, Any] = {"status": "OK", "manifest_source": manifest.get("dataset_name")}
    diffs: Dict[str, Any] = {}
    if "node_count" in topo and topo["node_count"] != G.num_nodes:
        diffs["node_count"] = {"manifest": topo["node_count"], "canonical": G.num_nodes}
    if "edge_count_total" in topo and topo["edge_count_total"] != G.num_edges:
        diffs["edge_count_total"] = {"manifest": topo["edge_count_total"],
                                     "canonical": G.num_edges}
    mf_dist = manifest.get("supervision", {}).get("label_distribution", {})
    if mf_dist and G.label_raw is not None:
        vals, cnts = np.unique(G.label_raw, return_counts=True)
        got = {str(int(v)): int(c) for v, c in zip(vals, cnts)}
        if {k: v for k, v in mf_dist.items()} != got:
            diffs["label_distribution"] = {"manifest": mf_dist, "canonical_raw": got}
    if diffs:
        out["status"] = "DIFFERS"
        out["differences"] = diffs
        out["note"] = ("差異必須有解釋。常見合法原因：端點不存在於 node table 的邊被丟棄、"
                       "relation 子集選擇、顯式零元素被剔除。")
    return out


# --------------------------------------------------------------------------
def ingest_one(dataset: str, args: argparse.Namespace,
               protocol_override: Optional[str] = None) -> Dict[str, Any]:
    t0 = time.time()
    cfg = load_config(dataset, args.config_dir, required=False)
    print("=" * 74)
    print(f"  DSGLRGBoost Dataset Ingestion — {dataset}"
          + (f"  [{protocol_override}]" if protocol_override else ""))
    print("=" * 74)

    # ---------------- 1. Adapter ----------------
    adapter_cls = get_adapter(dataset)
    adapter = adapter_cls(args.raw_root, **adapter_options(args, dataset, cfg))
    G = adapter.build()
    print(f"[1/9] Adapter 完成：N={G.num_nodes:,}  E={G.num_edges:,}  F={G.num_features}  "
          f"relations={G.relation_names}  temporal={G.temporal_capability}")

    # ---------------- 2. Schema ----------------
    schema_res = check_schema(G, allow_nan_features=True)
    print(f"[2/9] Schema check：{'PASS' if schema_res['passed'] else 'FAIL'}")

    # ---------------- 3. Label ----------------
    label_res = audit_labels(G)
    print(f"[3/9] Label audit：supervisable={label_res['supervisable_nodes']:,}  "
          f"fraud={label_res['fraud_nodes']:,}  "
          f"rate={label_res['fraud_rate_over_supervisable']}")

    # ---------------- 4. Birth time ----------------
    plan = resolve_split_plan(G, cfg, args)
    if protocol_override:
        plan["protocol"] = protocol_override
        plan["snapshot_policy"] = get_path(
            cfg, "split.snapshot_policy",
            SNAPSHOT_POLICY_PIT if protocol_override == "oot" else SNAPSHOT_POLICY_FULL)
    is_temporal = G.temporal_capability != TEMPORAL_UNAVAILABLE

    birth = None
    if is_temporal:
        # 先以 T_warm = 時間下限求出 birth time，再據此導出切點；
        # 兩者互為前提，因此必須分兩趟：切點依賴 birth time 的分佈。
        birth = compute_birth_time(G, t_warm=0, source=plan["birth_time_source"],
                                   verify=args.verify_birth_time)
        G.birth_time = birth.birth_time
        print(f"[4/9] Birth time：source={birth.source}  "
              f"range={birth.audit.get('birth_time_range')}")
    else:
        print("[4/9] Birth time：N/A (static dataset，依 Regulation §15 不得虛構)")

    # ---------------- 5. Split ----------------
    # OOT 協定必須配 PIT 快照。兩者脫鉤過一次：snapshot_policy 讀到 None 時
    # 快照退化為全圖，而 cut_points 連帶為 None 使時間檢查全部走 N/A，
    # 於是「訓練節點看得到未來拓撲」這件事一路通過了 sanity gate。
    # 這裡把兩者的耦合寫成執行期斷言，而不是靠設定檔寫對。
    if plan["protocol"] == "oot" and plan["snapshot_policy"] != SNAPSHOT_POLICY_PIT:
        raise ValueError(
            f"OOT 協定的 snapshot_policy 必須是 '{SNAPSHOT_POLICY_PIT}'，"
            f"實得 '{plan['snapshot_policy']}'。全圖快照會讓訓練節點看到未來拓撲，"
            f"而 OOT 的全部意義就是排除它。")

    cut_points = None
    cut_audit: Dict[str, Any] = {}
    if plan["protocol"] == "oot":
        if plan["explicit_cut_points"]:
            cut_points = tuple(int(x) for x in plan["explicit_cut_points"])
            cut_audit = {"method": "explicit", "cut_points": list(cut_points),
                         "warning": "顯式切點是魔術數字，僅供重現舊實驗，不建議用於新結果。"}
        else:
            der = derive_cut_points(
                birth_time=G.birth_time,
                supervisable=G.supervisable_mask(),
                ratios=plan["oot_ratios"],
                edge_time=G.edge_time,
                warmup_edge_fraction=plan["warmup_edge_fraction"])
            cut_points = der.cut_points
            cut_audit = {"method": der.method, "cut_points": list(cut_points), **der.audit}
        split_res = oot_split(G, G.birth_time, cut_points)
        cut_audit["label_drift"] = label_drift(G.birth_time, G.label, cut_points)
        drift = cut_audit["label_drift"].get("drift", {})
        if drift.get("max_over_min") and drift["max_over_min"] > 2.0:
            cut_audit["drift_warning"] = (
                f"三個 phase 的詐騙率相差 {drift['max_over_min']:.2f} 倍 "
                f"({drift['min_rate']:.4f} ~ {drift['max_rate']:.4f})。"
                f"這可能是真實的 regime change，也可能是切點落在資料生成過程的斷點上。"
                f"兩者的區別必須由領域證據判定，不能由指標判定。")
            print(f"      [注意] {cut_audit['drift_warning']}")
        dev = cut_audit.get("max_ratio_deviation")
        if dev and dev > 0.02:
            print(f"      [注意] 實際比例與目標最大偏離 {dev:.2%}："
                  f"時間步的離散性使切分無法更貼近目標，"
                  f"該資料集的時間解析度可能不足以支撐這組比例。")
        print(f"      切點由資料導出：T=(warm={cut_points[0]}, train={cut_points[1]}, "
              f"val={cut_points[2]}, test={cut_points[3]})  "
              f"目標比例={list(plan['oot_ratios'])}  "
              f"實際比例={ {k: round(v, 4) for k, v in cut_audit.get('ratios_achieved', {}).items()} }")
    else:
        split_res = random_split(G, plan["random_ratios"], seed=plan["seed"],
                                 stratify=plan["stratify"])
        if is_temporal:
            split_res.stats["transductive_warning"] = (
                "在具時間語義的資料集上採 random 切分：節點劃分與時間無關，"
                "三個 phase 共用完整圖，訓練節點看得到未來拓撲。"
                "這是既有 GNN 文獻的通行協定，本框架允許但必須在論文中明確標記為 transductive，"
                "且其數字不得與同一資料集的 OOT 數字寫在同一個 claim 之下。")
            print(f"      [注意] {split_res.stats['transductive_warning']}")
    G.split = split_res.split
    st = split_res.stats
    print(f"[5/9] Split ({split_res.protocol})："
          f"train={st['train']['nodes']:,}({st['train']['fraud_rate']})  "
          f"val={st['val']['nodes']:,}({st['val']['fraud_rate']})  "
          f"test={st['test']['nodes']:,}({st['test']['fraud_rate']})")

    # ---------------- 6. Prior (L5) ----------------
    prior = compute_prior(G, G.split)
    print(f"[6/9] Prior：p_train={prior['p_prior_train']:.6f}  mu={prior['mu_from_train']:.4f}")

    # ---------------- 7. Feature (train-fitted) ----------------
    train_idx = np.flatnonzero(G.split == SPLIT_TRAIN)
    fc = FeatureCanonicalizer(
        normalize=(args.normalize or get_path(cfg, "features.normalize", "standard")),
        nan_policy=(args.nan_policy or get_path(cfg, "features.nan_policy", "keep")),
        categorical_max_cardinality=args.categorical_max_cardinality)
    fout = fc.fit_transform(G.features, G.feature_names, G.feature_kinds, train_idx)
    assert_no_label_derived_features(fout.provenance, fout.names)
    G.features = fout.X
    G.feature_names, G.feature_kinds = fout.names, fout.kinds
    print(f"[7/9] Feature：{fout.stats['input_dim']} -> {fout.stats['output_dim']} dims  "
          f"normalize={fout.stats['normalize']}  nan={fout.stats['n_nan_after_policy']}")

    # ---------------- 8. Snapshots ----------------
    per_relation = (not args.no_per_relation_snapshots
                    and G.num_relations > 1
                    and G.num_nodes <= args.per_relation_max_nodes)
    snapshot_cutpoints = cut_points if plan["snapshot_policy"] == SNAPSHOT_POLICY_PIT else None
    snapshots = build_all_snapshots(G, snapshot_cutpoints, per_relation=per_relation)
    print("[8/9] Snapshots：" + "  ".join(
        f"{p}(nnz={snapshots[p].nnz:,},kind={snapshots[p].kind})" for p in PHASES)
        + f"  per_relation={per_relation}")

    # ---------------- 9. Validation & Gate ----------------
    audit_cutpoints = cut_points if plan["snapshot_policy"] == SNAPSHOT_POLICY_PIT else None
    temporal_res = check_temporal(G, snapshots, audit_cutpoints, split_res.protocol)
    leakage_res = run_leakage_audit(G, snapshots, audit_cutpoints,
                                    fout.provenance, fout.names, prior)
    graph_res = check_graph(G, snapshots, allow_empty_graph=False)
    gate = run_sanity_gate(schema_res, temporal_res, leakage_res, graph_res, label_res)
    print("[9/9] Sanity Gate")
    print(format_gate_table(gate))

    # ---------------- Report ----------------
    manifest = load_manifest(dataset, args.out_root)
    protocol = split_res.protocol
    mem = G.memory_bytes()
    snap_mem = int(sum(s.stats.get("memory_bytes_csr", 0) for s in snapshots.values()))
    elapsed = time.time() - t0

    for tok in args.resolve_review:
        from data.canonical.constants import REVIEW_REGISTRY
        if tok in REVIEW_REGISTRY:
            REVIEW_REGISTRY[tok].resolved = True

    report: Dict[str, Any] = {
        "dataset": dataset,
        "framework_version": FRAMEWORK_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "command": " ".join(sys.argv),

        # --- Regulation §18 要求的欄位 ---
        "N": G.num_nodes,
        "E": G.num_edges,
        "F": G.num_features,
        "label_count": label_res["supervisable_nodes"],
        "fraud_rate": label_res["fraud_rate_over_supervisable"],
        "relation_count": G.num_relations,
        "directed": G.is_directed,
        "temporal_capability": G.temporal_capability,
        "T_warm": cut_points[0] if cut_points else None,
        "T_train": cut_points[1] if cut_points else None,
        "T_val": cut_points[2] if cut_points else None,
        "T_test": cut_points[3] if cut_points else None,
        "train_nodes": st["train"]["nodes"],
        "val_nodes": st["val"]["nodes"],
        "test_nodes": st["test"]["nodes"],
        "train_edges": snapshots["train"].stats["edges_in_snapshot"],
        "val_edges": snapshots["val"].stats["edges_in_snapshot"],
        "test_edges": snapshots["test"].stats["edges_in_snapshot"],
        "positive_class_rate": {p: st[p]["fraud_rate"] for p in PHASES},
        "missing_rate": fout.stats["nan_rate_total"],
        "feature_dtype": str(np.asarray(G.features).dtype),
        "edge_dtype": {
            "edge_src": str(G.edge_src.dtype) if G.edge_src is not None else None,
            "edge_dst": str(G.edge_dst.dtype) if G.edge_dst is not None else None,
            "edge_type": str(G.edge_type.dtype) if G.edge_type is not None else None,
            "edge_time": str(G.edge_time.dtype) if G.edge_time is not None else None,
            "edge_weight": str(G.edge_weight.dtype) if G.edge_weight is not None else None,
        },
        "memory_estimate": {
            "canonical_graph_bytes": mem,
            "snapshots_csr_bytes": snap_mem,
            "total_mb": round((mem["total"] + snap_mem) / 1024 ** 2, 2),
        },
        "leakage_audit": leakage_res,

        # --- 額外但必要的細節 ---
        "source": {"name": G.source, "version": G.version, "checksums": G.raw_checksums},
        "identity": G.summary(),
        "label_audit": label_res,
        "birth_time": (birth.audit if birth is not None else
                       {"status": "N/A", "reason": "static dataset"}),
        "split": {**split_res.as_meta(), "stats": st,
                  "plan": plan, "cut_point_derivation": cut_audit,
                  "snapshot_policy": plan["snapshot_policy"],
                  "transductive": bool(is_temporal and plan["protocol"] == "random")},
        "config_provenance": describe_provenance(cfg, args.config_dir, dataset),
        "prior": prior,
        "feature_pipeline": fout.stats,
        "snapshots": {p: snapshots[p].stats for p in PHASES},
        "per_relation_snapshots": {
            "enabled": per_relation,
            "reason": (None if per_relation else
                       ("relation_count <= 1" if G.num_relations <= 1 else
                        "使用者停用" if args.no_per_relation_snapshots else
                        f"N={G.num_nodes} 超過 --per-relation-max-nodes="
                        f"{args.per_relation_max_nodes}；R1/R3 實驗需要時請由 "
                        f"canonical_edges.npz 的 edge_type 自行重建。")),
        },
        "schema_check": schema_res,
        "temporal_check": temporal_res,
        "graph_check": graph_res,
        "sanity_gate": gate,
        "manifest_crosscheck": crosscheck_manifest(G, manifest),
        "adapter_notes": G.notes,
        "human_review_required": unresolved_reviews(dataset),
        "graph_layer_interface": {
            "consumes": ["features.npz:X", "labels.npy", "splits.npz:split",
                         "splits.npz:m_train", "canonical_edges.npz",
                         "snapshots/<phase>.npz"],
            "contract": [
                "snapshot CSR 的 data 全為 1.0；signed weight 由 graph layer 寫入。",
                "csr_to_edge 給出 CSR 第 k 個非零元對應的 canonical edge id，"
                "graph layer 可據此對齊權重而不依賴排序假設 (Methodology §IV-A 的靜默失敗防護)。",
                "descriptor Phi 依 phase 各自從當時 snapshot 抽取；"
                "L̃ 只由 training snapshot 建立，且全程 read-only (Methodology §IV-C)。",
                "phi_7 與判別維度剖析必須且只能使用 splits.npz:m_train。",
                "W 的對稱化 (W + W^T)/2 屬於 graph layer 決定，ingestion 原樣保留方向。",
            ],
            "pending_audit_statistics_for_graph_layer": [
                "positive-edge ratio", "negative-edge ratio", "zero-edge ratio",
                "expert override ratio", "absolute edge energy E_tot",
            ],
        },
        "elapsed_seconds": round(elapsed, 2),
    }

    # ---------------- 落地 ----------------
    if args.dry_run:
        print("\n[dry-run] 未寫入任何檔案。")
    else:
        paths = write_all(
            G, snapshots, report, args.out_root,
            fout.names, fout.kinds, fout.provenance,
            split_res.as_meta(), write_parquet=not args.no_parquet)
        print("\n輸出：")
        for k, v in paths.items():
            print(f"  {k:<18} {v}")

    if report["human_review_required"]:
        print("\n需要人工確認的決策：")
        for item in report["human_review_required"]:
            print(f"  - {item['token']}  ({item['dataset']})  預設值 = {item['default']}")

    print(f"\n耗時 {elapsed:.2f}s；verdict = {gate['verdict']}\n")
    return report


# --------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    datasets = EXECUTION_ORDER if args.dataset == "all" else [args.dataset]

    summaries: List[Dict[str, Any]] = []
    failed: List[str] = []
    jobs: List[tuple] = []
    for ds in datasets:
        if args.split_protocol == "both":
            jobs.extend([(ds, "oot"), (ds, "random")])
        else:
            jobs.append((ds, args.split_protocol))
    for ds, proto in jobs:
        try:
            rep = ingest_one(ds, args, protocol_override=proto)
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] {ds} ingestion 失敗：{type(e).__name__}: {e}\n")
            failed.append(ds)
            if args.strict:
                raise
            continue
        summaries.append({
            "dataset": ds,
            "protocol_dir": rep["split"]["protocol"],
            "N": rep["N"], "E": rep["E"], "F": rep["F"],
            "temporal": rep["temporal_capability"],
            "split": rep["split"]["protocol"],
            "fraud_rate": rep["fraud_rate"],
            "verdict": rep["sanity_gate"]["verdict"],
            "allowed_to_train": rep["sanity_gate"]["allowed_to_train"],
        })
        if not rep["sanity_gate"]["allowed_to_train"]:
            failed.append(ds)

    if len(jobs) > 1 and summaries:
        print("=" * 74)
        print("  Dataset Statistics (可直接作為論文 Table 的來源)")
        print("=" * 74)
        hdr = f"{'dataset':<12}{'N':>12}{'E':>14}{'F':>6}{'temporal':>13}{'split':>20}{'verdict':>22}"
        print(hdr)
        for s in summaries:
            print(f"{s['dataset']:<12}{s['N']:>12,}{s['E']:>14,}{s['F']:>6}"
                  f"{s['temporal']:>13}{s['split']:>20}{s['verdict']:>22}")
        if not args.dry_run:
            write_json({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "framework_version": FRAMEWORK_VERSION,
                        "datasets": summaries},
                       os.path.join(args.out_root, "dataset_statistics.json"))

    if failed:
        print(f"\n未通過 sanity gate 或執行失敗：{failed}")
        return 1 if args.strict else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
