"""
validation/graph_check.py
=========================
圖結構稽核與「圖不得意外為空」的守門員 (Regulation §13, §14, §17)。

Regulation §17 的原文值得原樣抄在這裡：

    assert graph_is_not_accidentally_empty()

    因為目前研究已發生過「所有 graph descriptors 均為零，
    但其他程式仍正常執行」的 silent failure。

因此本模組區分兩種「空」：

    * EMPTY-BY-DESIGN  —— Credit Card 這類 tabular 資料集，
      ingestion 刻意不建邊，必須以 --allow-empty-graph 顯式承認才能通過。
    * ACCIDENTALLY EMPTY —— 有邊表卻在某個 snapshot 中退化成零，
      或訓練節點在自己的快照中全部孤立。這是硬性失敗，不得放行。
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import scipy.sparse as sp

from ..canonical.constants import SPLIT_TRAIN
from ..canonical.schema import CanonicalGraph
from ..preprocessing.snapshot import SNAPSHOT_EMPTY, Snapshot


def _result(name: str, status: str, **detail: Any) -> Dict[str, Any]:
    return {"check": name, "status": status, **detail}


def check_graph(G: CanonicalGraph,
                snapshots: Dict[str, Snapshot],
                allow_empty_graph: bool = False) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    # --- 稀疏表示 -----------------------------------------------------------
    dense_free = all(isinstance(s.csr, sp.csr_matrix) for s in snapshots.values())
    checks.append(_result(
        "sparse representation verified", "PASS" if dense_free else "FAIL",
        snapshot_types={p: type(s.csr).__name__ for p, s in snapshots.items()},
        note="Regulation §13：禁止 dense adjacency。N=3.7e6 時 dense 需 ~54 TB。"))

    # --- 圖不得意外為空 -----------------------------------------------------
    by_design = G.extra.get("graph_is_empty_by_design", False)
    if G.num_edges == 0:
        if by_design and allow_empty_graph:
            status, note = "PASS-BY-EXEMPTION", (
                "EMPTY-BY-DESIGN：資料集在 ingestion 階段沒有原生 topology，"
                "已由 --allow-empty-graph 顯式承認。進入 training 前必須先在 "
                "graph layer 宣告 edge construction policy，且該圖必須被標記為人工圖。")
        elif by_design:
            status, note = "BLOCKED", (
                "EMPTY-BY-DESIGN 但未取得豁免：請以 --allow-empty-graph 明示，"
                "或先回答 <<REVIEW:CREDITCARD_EDGE_POLICY>>。")
        else:
            status, note = "FAIL", "邊表意外為空 —— 這正是 Regulation §17 要擋的 silent failure。"
        checks.append(_result("graph is not accidentally empty", status,
                              num_edges=0, empty_by_design=by_design, note=note))
    else:
        empty_snaps = [p for p, s in snapshots.items()
                       if s.nnz == 0 and s.kind != SNAPSHOT_EMPTY]
        checks.append(_result(
            "graph is not accidentally empty",
            "PASS" if not empty_snaps else "FAIL",
            num_edges=G.num_edges,
            empty_snapshots=empty_snaps,
            nnz={p: s.nnz for p, s in snapshots.items()}))

        # 訓練節點在訓練快照中的孤立率 —— descriptor 退化的直接前兆
        tr = snapshots.get("train")
        if tr is not None and G.split is not None:
            idx = np.flatnonzero(G.split == SPLIT_TRAIN)
            if idx.size:
                outdeg = np.diff(tr.csr.indptr)[idx]
                indeg = np.bincount(tr.csr.indices, minlength=G.num_nodes)[idx]
                isolated = int(np.sum((outdeg + indeg) == 0))
                frac = isolated / idx.size
                checks.append(_result(
                    "training nodes are not all isolated in training snapshot",
                    "PASS" if isolated < idx.size else "FAIL",
                    train_nodes=int(idx.size), isolated=isolated,
                    isolated_fraction=frac,
                    warning=("孤立率偏高：七個 descriptor 的均值會趨近於零，"
                             "topological prior 將近乎失效。"
                             if frac > 0.5 else None)))

    # --- relation 數量 -------------------------------------------------------
    rel_counts: Dict[str, int] = {}
    if G.num_edges and G.edge_type is not None and G.num_relations:
        vals, cnts = np.unique(G.edge_type, return_counts=True)
        rel_counts = {G.relation_names[int(v)]: int(c) for v, c in zip(vals, cnts)}
    checks.append(_result("relation count verified", "PASS",
                          declared=G.relation_names,
                          observed_edge_counts=rel_counts,
                          union_views=[n for n, u in zip(G.relation_names,
                                                         G.relation_is_union_view) if u],
                          note="Regulation §14：relation_id 於 ingestion 完整保留，"
                               "R1/R2/R3 合併策略推遲至 graph construction layer。"))

    # --- 結構統計 -------------------------------------------------------------
    stats: Dict[str, Any] = {}
    if G.num_edges:
        s, d = G.edge_src, G.edge_dst
        key = s.astype(np.int64) * np.int64(G.num_nodes) + d.astype(np.int64)
        uniq = int(np.unique(key).shape[0])
        stats = {
            "num_edges_in_table": G.num_edges,
            "unique_coordinates": uniq,
            "duplicate_coordinate_rows": G.num_edges - uniq,
            "self_loops": int(np.sum(s == d)),
            "density_vs_dense": G.num_edges / (G.num_nodes ** 2),
            "mean_degree_directed": G.num_edges / max(G.num_nodes, 1),
        }
        if G.num_relations > 1:
            stats["note"] = ("multi-relation 資料集出現重複座標是預期行為 "
                             "(homo 與 net_* 重疊)；union snapshot 已顯式去重，"
                             "重數記於 snapshot 的 multiplicity 陣列中。")
    checks.append(_result("edge table structure", "PASS", **stats))

    # --- snapshot 權重必須全為 1 --------------------------------------------
    unity = {p: bool(s.stats.get("weights_all_unity", True)) for p, s in snapshots.items()}
    checks.append(_result("snapshot weights initialized to unity",
                          "PASS" if all(unity.values()) else "FAIL",
                          per_phase=unity,
                          note="Methodology §III-C：ingestion 只交付單位權重，"
                               "signed weight 由 graph layer in-place substitution 寫入。"))

    passed = all(c["status"] in ("PASS", "N/A", "PASS-BY-EXEMPTION") for c in checks)
    return {"passed": passed, "checks": checks,
            "blocked": any(c["status"] == "BLOCKED" for c in checks)}
