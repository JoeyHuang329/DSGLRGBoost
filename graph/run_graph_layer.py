#!/usr/bin/env python3
"""
run_graph_layer.py
==================
Phase 1 + Phase 2 的進入點。

    python -m graph.run_graph_layer --dataset dgraphfin
    python -m graph.run_graph_layer --config configs/dgraph_fin.yaml
    python -m graph.run_graph_layer --dataset dgraphfin --degree-mode symmetric_degree
    python -m graph.run_graph_layer --dataset amazon --hetero-threshold-mode quantile

執行順序::

    載入 ingestion 產物
      -> SignedWeightBuilder.fit(X, y, m_train)      # 只看訓練資訊
      -> transform(每個 phase 的快照)                 # Phi 依 phase，稍後由 §IV-C 使用
      -> SignedLaplacianOperator.build(train 快照)    # L_tilde 只由 train 建立
      -> 診斷與重現性比對
      -> 落地 + graph_report.json

「fit 只吃訓練資訊、L_tilde 只由 train 快照建立」這兩件事看似重複，其實是兩個不同的
閘門：前者防的是標籤經由判別維度剖析回流，後者防的是訓練期的正則化先驗看到未來拓撲。
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import describe_provenance, load_config
from data.canonical.constants import unresolved_reviews
from data.canonical.io import write_json
from graph.config import GraphLayerConfig
from graph.constants import DEGREE_MODES, DGRAPHFIN_REFERENCE, table_i_defaults
from graph.io import graph_dir, load_ingestion, write_operator, write_signed_weights
from graph.operator import (
    SignedLaplacianOperator,
    build_unsigned_control,
    verify_energy_decomposition,
)
from graph.signed_weights import SignedWeightBuilder, compare_with_reference


def operator_fingerprint(cfg: GraphLayerConfig, art) -> str:
    """
    把「這組運算子是由哪一組設定、在哪一份快照上建的」壓成一個指紋。

    signed 與 unsigned 兩個運算子必須帶同一個指紋，否則 w/o signs 就不再是
    單因子介入 —— 曾經發生過：以不同的 --hetero-quantile-p 重跑 graph layer
    但沒加 --build-unsigned-control，於是 operator.npz 更新了、
    operator_unsigned.npz 卻留在上一組權重上，兩者悄悄地來自不同的 W。
    """
    import hashlib
    import json as _json
    payload = _json.dumps({
        "dataset": cfg.dataset, "protocol": cfg.protocol,
        "signed": cfg.signed.__dict__, "laplacian": cfg.laplacian.__dict__,
        "train_nnz": art.snapshot_meta.get("train", {}).get("nnz"),
    }, sort_keys=True, default=str)
    return hashlib.md5(payload.encode()).hexdigest()[:16]

GRAPH_LAYER_VERSION = "0.2.0-graph"
#: 本層要求的最低 ingestion 版本。0.2.0 修掉了 OOT 退化為全圖快照的靜默失敗，
#: 讀到更舊的產物就等於在一份含未來洩漏的快照上建運算子。
REQUIRED_INGESTION_VERSION = "0.2.0"


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DSGLRGBoost Graph Layer (signed weights + signed Laplacian)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config-dir", default="configs",
                   help="設定檔目錄；讀 base.yaml 與 <dataset>.yaml。")
    p.add_argument("--dataset", required=True)
    p.add_argument("--protocol", default=None, choices=["oot", "random"],
                   help="讀寫 <root>/<dataset>/<protocol>/；未指定時採設定檔的 split.protocol。")
    p.add_argument("--processed-root", default=None)
    p.add_argument("--out-root", default=None)

    g = p.add_argument_group("signed weights (§IV-A)")
    g.add_argument("--critical-features", nargs="*", type=int, default=None,
                   help="同質覆寫的 C；傳入空集合表示停用該覆寫。")
    g.add_argument("--no-homophilic-override", action="store_true")
    g.add_argument("--no-heterophilic-override", action="store_true")
    g.add_argument("--top-k", type=int, default=None)
    g.add_argument("--profiling-metric", choices=["mean_diff", "cohen_d"], default=None)
    g.add_argument("--hetero-threshold-mode", choices=["fixed", "quantile"], default=None)
    g.add_argument("--hetero-thresholds", nargs=2, type=float, default=None,
                   metavar=("THETA_H", "THETA_L"))
    g.add_argument("--hetero-quantile-p", type=float, default=None)
    g.add_argument("--tau", type=float, default=None)
    g.add_argument("--nan-fill", choices=["zero", "train_median", "error"], default=None)
    g.add_argument("--chunk-size", type=int, default=None)

    l = p.add_argument_group("laplacian (§IV-B)")
    l.add_argument("--degree-mode", choices=list(DEGREE_MODES), default=None)
    l.add_argument("--degree-floor", type=float, default=None)
    l.add_argument("--no-compaction", action="store_true")
    l.add_argument("--power-iterations", type=int, default=None)
    l.add_argument("--build-unsigned-control", action="store_true",
                   help="同時以 |W| 建一個對照運算子（w/o signs ablation）。")

    p.add_argument("--reference-check", action="store_true",
                   help="與方法文件報告的 DGraph-Fin 稽核值逐項比對。")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def resolve_config(args: argparse.Namespace) -> GraphLayerConfig:
    from common.config import get_path
    raw = load_config(args.dataset, args.config_dir)
    cfg = GraphLayerConfig.from_experiment_config(raw, args.dataset)
    cfg.raw_config = raw
    cfg.protocol = args.protocol or get_path(raw, "split.protocol", "oot")
    if args.processed_root:
        cfg.processed_root = args.processed_root
    if args.out_root:
        cfg.out_root = args.out_root

    s = cfg.signed
    if args.critical_features is not None:
        s.critical_features = tuple(args.critical_features) if args.critical_features else None
        if not args.critical_features:
            s.enable_homophilic_override = False
    if args.no_homophilic_override:
        s.enable_homophilic_override = False
    if args.no_heterophilic_override:
        s.enable_heterophilic_override = False
    if args.top_k is not None:
        s.top_k = args.top_k
    if args.profiling_metric:
        s.profiling_metric = args.profiling_metric
    if args.hetero_threshold_mode:
        s.hetero_threshold_mode = args.hetero_threshold_mode
    if args.hetero_thresholds:
        s.hetero_thresholds = (float(args.hetero_thresholds[0]), float(args.hetero_thresholds[1]))
        s.hetero_threshold_mode = "fixed"
    if args.hetero_quantile_p is not None:
        s.hetero_quantile_p = args.hetero_quantile_p
    if args.tau is not None:
        s.temperature_tau = args.tau
    if args.nan_fill:
        s.nan_fill = args.nan_fill
    if args.chunk_size:
        s.chunk_size = args.chunk_size

    lp = cfg.laplacian
    if args.degree_mode:
        lp.degree_mode = args.degree_mode
    if args.degree_floor is not None:
        lp.degree_floor = args.degree_floor
    if args.no_compaction:
        lp.eliminate_zeros = False
    if args.power_iterations is not None:
        lp.power_iterations = args.power_iterations
    if args.build_unsigned_control:
        lp.build_unsigned_control = True

    cfg.validate()
    return cfg


# --------------------------------------------------------------------------
def run(cfg: GraphLayerConfig, args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    print("=" * 74)
    print(f"  DSGLRGBoost Graph Layer — {cfg.dataset}  [{cfg.protocol}]")
    print("=" * 74)

    # ---- 1. 載入 ingestion 產物 ----
    art = load_ingestion(cfg.processed_root, cfg.dataset, cfg.phases, protocol=cfg.protocol)
    n_train = int(art.m_train.sum())
    print(f"[1/5] Ingestion 產物：N={art.num_nodes:,}  F={art.X.shape[1]}  "
          f"V_train={n_train:,}  snapshots={list(art.snapshots)}")
    ing_ver = str(art.report.get("framework_version", "0.0.0")).split("-")[0]
    if tuple(int(x) for x in ing_ver.split(".")) < tuple(
            int(x) for x in REQUIRED_INGESTION_VERSION.split(".")):
        raise RuntimeError(
            f"ingestion 產物的版本為 {ing_ver}，低於本層要求的 "
            f"{REQUIRED_INGESTION_VERSION}。0.2.0 之前的 OOT 產物可能是以全圖快照"
            f"產生的（訓練節點看得到未來拓撲），必須重跑 ingestion。")
    if art.report.get("sanity_gate", {}).get("allowed_to_train") is False:
        raise RuntimeError(
            f"{cfg.dataset} 未通過 ingestion 的 sanity gate，不得進入 graph layer。")

    op_phase = cfg.operator_phase
    if op_phase not in art.snapshots:
        raise ValueError(f"缺少 {op_phase} 快照，無法建立運算子。")
    if art.snapshots[op_phase].nnz == 0:
        raise RuntimeError(
            f"{cfg.dataset} 的 {op_phase} 快照沒有任何邊（EMPTY-BY-DESIGN）。"
            f"graph layer 需要 topology；請先解決 <<REVIEW:CREDITCARD_EDGE_POLICY>>。")

    # ---- 2. Phase 1：符號權重 fit ----
    builder = SignedWeightBuilder(cfg.signed)
    fit_rep = builder.fit(art.X, art.labels, art.m_train)
    print(f"[2/5] 判別維度剖析（僅 V_train）：K={list(builder.selected_dims)}  "
          f"metric={cfg.signed.profiling_metric}  "
          f"thresholds={cfg.signed.hetero_threshold_mode}")
    if fit_rep.get("centering_warning"):
        print(f"      [警告] {fit_rep['centering_warning']}")

    # ---- 3. 逐 phase transform ----
    signed: Dict[str, Any] = {}
    for phase, csr in art.snapshots.items():
        sw = builder.transform(csr, phase)
        signed[phase] = sw
        sd = sw.stats.get("sign_distribution", {})
        print(f"      {phase:<6} nnz={sw.nnz:>10,}  "
              f"pos={sd.get('positive_ratio', 0):.4f}  neg={sd.get('negative_ratio', 0):.4f}  "
              f"zero={sd.get('zero_edges', 0)}  "
              f"rho_exp={sw.stats.get('overrides', {}).get('expert_intervention_rate', 0):.4f}  "
              f"E_tot={sw.stats.get('absolute_energy_E_tot', 0):,.2f}")

    # ---- 4. Phase 2：運算子（只由 operator_phase 建立） ----
    print(f"[3/5] 建立 L_tilde（來源：{op_phase} 快照，degree_mode={cfg.laplacian.degree_mode}）")
    operator = SignedLaplacianOperator(cfg.laplacian).build(signed[op_phase].csr)
    d = operator.diagnostics
    print(f"      trace: sum d_bar={d['trace_identity']['sum_absolute_degree']:,.2f} "
          f"vs E_tot={d['trace_identity']['E_tot']:,.2f}  "
          f"match={d['trace_identity']['match']}")
    print(f"      nnz {d['compaction']['nnz_after_construction']:,} -> "
          f"{d['compaction']['nnz_after_compaction']:,}  "
          f"(自環 {d['compaction']['self_loops_in_W']})")
    print(f"      有效節點 {d['degree']['nodes_with_positive_degree']:,} / {art.num_nodes:,}  "
          f"力場外 {d['degree']['fraction_outside_force_field']:.2%}")
    print(f"      對角均值 {d['diagonal_identity']['diagonal_mean_over_valid_nodes']}  "
          f"恆等式 match={d['diagonal_identity']['match']}")
    print(f"      列和非零列 {d['row_sum_identity']['rows_with_nonvanishing_sum']:,}  "
          f"1 在核空間中={d['row_sum_identity']['one_is_in_kernel']}")
    print(f"      取消質量 kappa>0.5 的節點 {d['cancellation_mass']['nodes_with_kappa_gt_0.5']:,}  "
          f"signed 機制有效={d['cancellation_mass']['signed_mechanism_is_active']}")
    if "spectral_bound" in d:
        print(f"      譜界估計 lambda_max={d['spectral_bound']['estimated_lambda_max_of_symmetric_part']:.4f} "
              f"<= 2 ? {d['spectral_bound']['within_bound']}")

    # ---- 5. 驗證與報告 ----
    rng = np.random.default_rng(cfg.seed)
    f_probe = rng.standard_normal(art.num_nodes)
    energy = verify_energy_decomposition(operator.W, operator.L_bar, f_probe)
    print(f"[4/5] Theorem 1 能量分解：relative_error={energy['relative_error']:.3e}  "
          f"match={energy['match']}"
          + ("" if energy["match"] else "  (W 非對稱時預期不成立，差額即對稱性假設的代價)"))

    unsigned_diag = None
    unsigned_operator = None
    if cfg.laplacian.build_unsigned_control:
        ctrl = build_unsigned_control(signed[op_phase].csr, cfg.laplacian)
        unsigned_operator = ctrl
        unsigned_diag = {
            "nnz_after_compaction": ctrl.diagnostics["compaction"]["nnz_after_compaction"],
            "row_sum_identity": ctrl.diagnostics["row_sum_identity"],
            "cancellation_mass": ctrl.diagnostics["cancellation_mass"],
            "note": ("以 |W| 重建：列和應恆為零（1 回到核空間中），"
                     "取消質量應恆為零。這兩件事同時成立，才證明對照組確實只改了符號語義。"),
        }
        print(f"      w/o signs 對照：列和非零列 "
              f"{ctrl.diagnostics['row_sum_identity']['rows_with_nonvanishing_sum']}  "
              f"（應為 0）")

    ref = None
    if args.reference_check and cfg.dataset == "dgraphfin":
        ref = compare_with_reference(signed[op_phase].stats, DGRAPHFIN_REFERENCE)
        print(f"[5/5] 重現性比對：{ref['matched']}/{ref['total']} 項吻合 → {ref['verdict']}")
        for k, v in ref["items"].items():
            if not v["match"]:
                print(f"      [差異] {k}: 參考 {v['reference']} vs 實測 {v['observed']} "
                      f"(相對誤差 {v['relative_error']:.3%})")
    else:
        print("[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）")

    elapsed = time.time() - t0
    report: Dict[str, Any] = {
        "dataset": cfg.dataset,
        "protocol": cfg.protocol,
        "graph_layer_version": GRAPH_LAYER_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "command": " ".join(sys.argv),
        "config": cfg.as_dict(),
        "config_provenance": describe_provenance(
            getattr(cfg, "raw_config", {}), args.config_dir, cfg.dataset),
        "table_i_constants": table_i_defaults(),
        "ingestion_source": {
            "processed_root": cfg.processed_root,
            "N": art.num_nodes,
            "F": int(art.X.shape[1]),
            "V_train": n_train,
            "snapshot_meta": art.snapshot_meta,
            "ingestion_framework_version": art.report.get("framework_version"),
            "ingestion_verdict": art.report.get("sanity_gate", {}).get("verdict"),
        },
        "signed_weights": {
            "fit": fit_rep,
            "per_phase": {p: sw.stats for p, sw in signed.items()},
        },
        "operator": {
            "built_from_phase": op_phase,
            "diagnostics": operator.diagnostics,
            "energy_decomposition_check": energy,
            "unsigned_control": unsigned_diag,
        },
        "reference_check": ref,
        "learning_layer_interface": {
            "consumes": ["graph/<dataset>/operator.npz",
                         "graph/<dataset>/signed/<phase>.npz",
                         "data/processed/<dataset>/snapshots/<phase>.npz"],
            "contract": [
                "signed/<phase>.npz 只存 data 與 expert mask；結構共用 ingestion 的快照，"
                "以 indices / indptr 對齊，不存第二份結構真相。",
                "operator.npz 的 L_tilde 由 train 快照建立，全程 read-only，"
                "推論時永不評估（§IV-C）。",
                "七維 descriptor Phi 依 phase 各自從該 phase 的 signed 快照抽取；"
                "phi_7 必須且只能使用 splits.npz 的 m_train。",
                "d_bar 與 s 一併輸出，供 §IV-D.4 的對角 Hessian 代理與 §IV-E 的誤差界使用。",
                f"Theorem 2 給出 spec(L_tilde) ⊆ [0,2]，這是 §IV-E.3 得以"
                f"一次校準 lambda_base 而不必逐資料集重調的根據。",
            ],
        },
        "human_review_required": unresolved_reviews(cfg.dataset),
        "elapsed_seconds": round(elapsed, 2),
    }

    if args.dry_run:
        print("\n[dry-run] 未寫入任何檔案。")
    else:
        out_dir = graph_dir(cfg.out_root, cfg.dataset, cfg.protocol)
        paths = {p: write_signed_weights(sw, out_dir) for p, sw in signed.items()}
        fp = operator_fingerprint(cfg, art)
        report["operator_fingerprint"] = fp
        paths["operator"] = write_operator(operator, out_dir, fingerprint=fp)
        if unsigned_operator is not None:
            # w/o signs 的 arm 必須是一行介入：對照運算子在此落地，
            # 模型層直接讀，不需要自行重建。
            paths["operator_unsigned"] = write_operator(
                unsigned_operator, out_dir, name="operator_unsigned", fingerprint=fp)
        else:
            # 舊的 unsigned 運算子若還在，指紋會對不上，Phase 4 會攔下。
            stale = os.path.join(out_dir, "operator_unsigned.npz")
            if os.path.exists(stale):
                print(f"      [注意] 未重建 unsigned 對照運算子，但 {stale} 仍存在。"
                      f"它的指紋已與新的 operator.npz 不符，"
                      f"w/o signs 的 arm 會被 Phase 4 攔下。"
                      f"請加 --build-unsigned-control 重跑。")
        report["artifacts"] = paths
        rp = os.path.join(out_dir, "graph_report.json")
        write_json(report, rp)
        paths["report"] = rp
        print("\n輸出：")
        for k, v in paths.items():
            print(f"  {k:<12} {v}")

    if report["human_review_required"]:
        print("\n需要人工確認的決策：")
        for item in report["human_review_required"]:
            print(f"  - {item['token']}  ({item['dataset']})  預設值 = {item['default']}")

    print(f"\n耗時 {elapsed:.2f}s\n")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    cfg = resolve_config(args)
    try:
        run(cfg, args)
    except Exception as e:  # noqa: BLE001
        print(f"[ERROR] graph layer 失敗：{type(e).__name__}: {e}")
        if args.strict:
            raise
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
