#!/usr/bin/env python3
"""
run_descriptors.py
==================
Phase 3 的進入點。

    python -m graph.run_descriptors --dataset dgraphfin --protocol oot
    python -m graph.run_descriptors --dataset elliptic  --protocol oot
    python -m graph.run_descriptors --dataset amazon --protocol random

讀 `data/graph/<ds>/<protocol>/signed/<phase>.npz` 的權重 +
`data/processed/<ds>/<protocol>/snapshots/<phase>.npz` 的結構，
輸出 `data/graph/<ds>/<protocol>/descriptors/<phase>.npz` 與 `descriptor_report.json`。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import describe_provenance, get_path, load_config
from data.canonical.io import write_json
from graph.descriptors import (
    DESCRIPTOR_NAMES,
    audit_relations,
    build_descriptors,
    check_not_degenerate,
    check_phase_invariance,
    check_phi7_leakage,
)
from graph.io import (
    graph_dir,
    load_canonical_edges,
    load_ingestion,
    load_signed_snapshot,
    write_descriptors,
)

DESCRIPTOR_VERSION = "0.3.0-descriptors"


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DSGLRGBoost Phase 3 — 七維拓撲描述子",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--protocol", default=None, choices=["oot", "random"])
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--processed-root", default=None)
    p.add_argument("--graph-root", default=None)
    p.add_argument("--degeneracy-action", default=None, choices=["error", "warn"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--strict", action="store_true")
    return p


def run(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    cfg = load_config(args.dataset, args.config_dir)
    protocol = args.protocol or get_path(cfg, "split.protocol", "oot")
    processed_root = args.processed_root or get_path(cfg, "paths.processed_root", "data/processed")
    graph_root = args.graph_root or get_path(cfg, "paths.graph_root", "data/graph")
    action = args.degeneracy_action or get_path(cfg, "descriptors.degeneracy_action", "error")

    print("=" * 74)
    print(f"  DSGLRGBoost Descriptors — {args.dataset}  [{protocol}]")
    print("=" * 74)

    art = load_ingestion(processed_root, args.dataset, ("train", "val", "test"), protocol)
    snapshot_policy = art.report.get("split", {}).get("snapshot_policy", "unknown")
    print(f"[1/4] 載入：N={art.num_nodes:,}  F={art.X.shape[1]}  "
          f"V_train={int(art.m_train.sum()):,}  snapshot_policy={snapshot_policy}")

    # ---- 逐 phase 建立 Φ ----
    desc: Dict[str, Any] = {}
    relation_audit: Dict[str, Any] = {}
    edges = None
    try:
        edges = load_canonical_edges(processed_root, args.dataset, protocol)
    except FileNotFoundError:
        pass

    for phase in ("train", "val", "test"):
        W, meta = load_signed_snapshot(processed_root, graph_root,
                                       args.dataset, protocol, phase)
        d = build_descriptors(W, art.labels, art.m_train, phase)
        desc[phase] = d
        nz = {nm: d.stats["per_dimension"][nm]["nonzero_fraction"] for nm in DESCRIPTOR_NAMES}
        print(f"      {phase:<6} nnz={W.nnz:>10,}  "
              f"φ7 分母為零 {d.stats['phi7_zero_denominator_fraction']:.2%}  "
              f"非零比例 min={min(nz.values()):.4f}")
        if edges is not None and "edge_type" in edges:
            relation_audit[phase] = audit_relations(
                edges["edge_type"], W.data,
                art.report.get("identity", {}).get("relations", []) or ["relation_0"],
                edge_ids=meta["edge_ids"])

    # ---- 三道檢查 ----
    print("[2/4] 檢查")
    chk_zero = check_not_degenerate(desc, action=action)
    print(f"      (a) 描述子非退化：{'PASS' if chk_zero['passed'] else 'FAIL'}")
    chk_inv = check_phase_invariance(desc, snapshot_policy)
    print(f"      (b) phase 不變性：{chk_inv['descriptors_are_phase_invariant']}  "
          f"（{snapshot_policy} 協定下預期為 {chk_inv['expected_invariant']}）")
    if chk_inv.get("paper_note"):
        print(f"          [注意] {chk_inv['paper_note']}")
    chk_phi7 = check_phi7_leakage(desc, art.m_train)
    print(f"      (c) φ7 分母為零："
          + "  ".join(f"{p}={v['fraction']:.2%}"
                      for p, v in chk_phi7["zero_denominator_by_phase"].items()))

    # ---- X_aug 維度 ----
    f0 = int(art.X.shape[1])
    print(f"[3/4] X_aug = [X ‖ Φ]：{f0} + {len(DESCRIPTOR_NAMES)} = "
          f"{f0 + len(DESCRIPTOR_NAMES)} 維")

    if relation_audit.get("train", {}).get("status") == "OK":
        spread = relation_audit["train"].get("negative_ratio_spread", {})
        if spread:
            print(f"      關係型別稽核：各型別負邊比例 "
                  f"{spread['min']:.4f} ~ {spread['max']:.4f}（range={spread['range']:.4f}）")

    report: Dict[str, Any] = {
        "dataset": args.dataset,
        "protocol": protocol,
        "descriptor_version": DESCRIPTOR_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": " ".join(sys.argv),
        "config_provenance": describe_provenance(cfg, args.config_dir, args.dataset),
        "snapshot_policy": snapshot_policy,
        "descriptor_names": list(DESCRIPTOR_NAMES),
        "X_aug": {"F0": f0, "num_descriptors": len(DESCRIPTOR_NAMES),
                  "total": f0 + len(DESCRIPTOR_NAMES)},
        "per_phase": {p: d.stats for p, d in desc.items()},
        "checks": {"not_degenerate": chk_zero,
                   "phase_invariance": chk_inv,
                   "phi7_leakage": chk_phi7},
        "relation_audit": relation_audit,
        "learning_layer_interface": {
            "consumes": ["data/graph/<ds>/<protocol>/descriptors/<phase>.npz",
                         "data/processed/<ds>/<protocol>/features.npz"],
            "contract": [
                "X_aug = [X ‖ Φ]，欄序為原始特徵在前、七個描述子在後。",
                "Φ 依 phase 各自抽取；L̃ 只由 train 快照建立且 read-only。",
                "φ7 是唯一吃標籤的欄位，且只吃 splits.npz 的 m_train。",
                "vanilla arm 必須只用 X（不含 Φ），w/o Laplacian arm 用 X_aug 但 λ≡0。",
            ],
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    if args.dry_run:
        print("[4/4] [dry-run] 未寫入檔案。")
    else:
        out_dir = graph_dir(graph_root, args.dataset, protocol)
        paths = {p: write_descriptors(d, out_dir) for p, d in desc.items()}
        rp = os.path.join(out_dir, "descriptor_report.json")
        report["artifacts"] = paths
        write_json(report, rp)
        paths["report"] = rp
        print("[4/4] 輸出：")
        for k, v in paths.items():
            print(f"      {k:<8} {v}")

    print(f"\n耗時 {report['elapsed_seconds']:.2f}s\n")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    try:
        run(args)
    except Exception as e:  # noqa: BLE001
        print(f"[ERROR] descriptors 失敗：{type(e).__name__}: {e}")
        if args.strict:
            raise
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
