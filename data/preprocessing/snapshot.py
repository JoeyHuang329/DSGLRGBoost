"""
preprocessing/snapshot.py
=========================
PIT Snapshot Construction (Regulation §11 / Methodology §III-B, §III-C)。

    E^(T) = { e : tau(e) <= T }，且 T 採 **phase-end** cutoff。

Methodology §III-B 記載了這條規則的來歷：早期版本以每個 query node 自己的
birth time 截斷，結果把所有 incident edge 全部切掉，七個 descriptor 在三個
split 上的均值都恰為零，模型靜默退化成純 17 維 tabular learner，而所有其他
診斷仍然通過。因此本模組把「containment」與「monotonic filtration」都寫成
執行期斷言，而不是註解。

三個設計決定
------------
1. **CSR 的 shape 必須顯式傳入 (N, N)。** 由觀測到的 index 範圍推斷維度會
   讓不同時間窗產生不相容的矩陣，無法與長度固定為 N 的全域 logit 向量相乘。

2. **保留 `csr_to_edge`。** Methodology §IV-A 指出 signed weight 是以
   pointer substitution 寫回既有稀疏結構的，其前置條件是「邊陣列已按 (row, col)
   字典序排序且無重複座標」，否則權重與邊會錯位而所有 range/NaN/對角檢查
   仍然通過 —— 典型的靜默失敗。這裡直接輸出 CSR 位置到原始 edge id 的映射，
   讓 graph layer 不必依賴排序假設，並額外記錄 `multiplicity` 以偵測重複座標。

3. **multi-relation 的 union 去重。** Amazon/YelpChi 的 homo 與 net_* 高度重疊，
   直接堆疊會在 union CSR 中產生重複座標而被 scipy 靜默相加。這裡以
   np.unique 明確去重並回報重數，同時另外輸出 per-relation CSR，
   供 Graph Construction layer 做 R1/R2/R3 比較 (Regulation §14)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp

from ..canonical.constants import DTYPE_EDGE_WEIGHT, PHASES, UNIT_EDGE_WEIGHT
from ..canonical.schema import CanonicalGraph

SNAPSHOT_PIT = "pit"                # 依 tau(e) <= T 截斷
SNAPSHOT_STATIC_FULL = "static_full"  # 無時間資訊：三個 phase 共用完整圖
SNAPSHOT_EMPTY = "empty_by_design"  # tabular 資料集：0 條邊


@dataclass
class Snapshot:
    phase: str
    kind: str
    cutoff: Optional[int]
    csr: sp.csr_matrix                    # 權重全為 1.0 (signed weight 由 graph layer 寫入)
    csr_to_edge: np.ndarray               # CSR 第 k 個非零元 -> canonical edge id
    multiplicity: np.ndarray              # 該座標在原始邊表中出現幾次 (multi-relation 會 >1)
    edge_ids: np.ndarray                  # 屬於本 snapshot 的所有 canonical edge id
    per_relation: Dict[str, sp.csr_matrix] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def nnz(self) -> int:
        return int(self.csr.nnz)


# --------------------------------------------------------------------------
def _build_csr(n: int, src: np.ndarray, dst: np.ndarray,
               edge_ids: np.ndarray) -> tuple:
    """
    由端點對建立 CSR，並同時產生 csr_to_edge 與 multiplicity。

    去重規則：同一座標保留**第一個**出現的 edge id 作為代表。
    """
    if src.size == 0:
        empty = sp.csr_matrix((n, n), dtype=DTYPE_EDGE_WEIGHT)
        z64 = np.zeros(0, dtype=np.int64)
        return empty, z64, np.zeros(0, dtype=np.int32), 0

    key = src.astype(np.int64) * np.int64(n) + dst.astype(np.int64)
    order = np.argsort(key, kind="stable")           # 穩定排序：代表 = 最先出現者
    key_sorted = key[order]
    first_mask = np.empty(key_sorted.shape[0], dtype=bool)
    first_mask[0] = True
    np.not_equal(key_sorted[1:], key_sorted[:-1], out=first_mask[1:])
    starts = np.flatnonzero(first_mask)
    counts = np.diff(np.append(starts, key_sorted.shape[0])).astype(np.int32)

    rep_pos = order[starts]
    uniq_src = src[rep_pos]
    uniq_dst = dst[rep_pos]
    rep_edge = edge_ids[rep_pos]

    n_dup = int(src.shape[0] - starts.shape[0])

    # 以 edge id + 1 作為 data 建圖，取回 CSR canonical 排序後的位置對應
    id_mat = sp.csr_matrix(
        (rep_edge.astype(np.int64) + 1, (uniq_src, uniq_dst)), shape=(n, n))
    id_mat.sort_indices()
    if int(id_mat.nnz) != int(starts.shape[0]):
        raise AssertionError(
            "CSR 建構後 nnz 與去重後的座標數不符：scipy 可能靜默合併了重複座標。")
    csr_to_edge = id_mat.data.astype(np.int64) - 1

    mult_mat = sp.csr_matrix((counts.astype(np.int32), (uniq_src, uniq_dst)), shape=(n, n))
    mult_mat.sort_indices()

    csr = sp.csr_matrix(
        (np.full(id_mat.nnz, UNIT_EDGE_WEIGHT, dtype=DTYPE_EDGE_WEIGHT),
         id_mat.indices.copy(), id_mat.indptr.copy()),
        shape=(n, n))            # shape 顯式傳入，不由 index 範圍推斷
    csr.sort_indices()
    return csr, csr_to_edge, mult_mat.data.astype(np.int32), n_dup


def _relation_csrs(G: CanonicalGraph, n: int, sel: np.ndarray) -> Dict[str, sp.csr_matrix]:
    out: Dict[str, sp.csr_matrix] = {}
    if G.num_relations <= 1 or G.edge_type is None:
        return out
    for rid, rname in enumerate(G.relation_names):
        m = sel & (G.edge_type == rid)
        if not m.any():
            out[rname] = sp.csr_matrix((n, n), dtype=DTYPE_EDGE_WEIGHT)
            continue
        r, c = G.edge_src[m], G.edge_dst[m]
        mat = sp.csr_matrix(
            (np.full(r.shape[0], UNIT_EDGE_WEIGHT, dtype=DTYPE_EDGE_WEIGHT), (r, c)),
            shape=(n, n))
        mat.sort_indices()
        out[rname] = mat
    return out


def build_snapshot(G: CanonicalGraph, phase: str,
                   cutoff: Optional[int],
                   per_relation: bool = True) -> Snapshot:
    """建立單一 phase 的 snapshot。cutoff=None 代表靜態資料集的完整圖。"""
    n = G.num_nodes
    m = G.num_edges

    if m == 0:
        snap = Snapshot(phase=phase, kind=SNAPSHOT_EMPTY, cutoff=cutoff,
                        csr=sp.csr_matrix((n, n), dtype=DTYPE_EDGE_WEIGHT),
                        csr_to_edge=np.zeros(0, dtype=np.int64),
                        multiplicity=np.zeros(0, dtype=np.int32),
                        edge_ids=np.zeros(0, dtype=np.int64))
        snap.stats = {"edges_in_snapshot": 0, "nnz": 0,
                      "reason": "資料集在 ingestion 階段沒有邊 (EMPTY-BY-DESIGN)"}
        return snap

    if cutoff is None:
        sel = np.ones(m, dtype=bool)
        kind = SNAPSHOT_STATIC_FULL
    else:
        if G.edge_time is None:
            raise ValueError("要求 PIT 截斷但資料集沒有 edge timestamp。")
        sel = G.edge_time <= cutoff      # Θ(|E|) 比較掃描 (Methodology §III-C 的 masking 路線)
        kind = SNAPSHOT_PIT

    edge_ids = np.flatnonzero(sel).astype(np.int64)
    src, dst = G.edge_src[sel], G.edge_dst[sel]
    csr, csr_to_edge, mult, n_dup = _build_csr(n, src, dst, edge_ids)

    snap = Snapshot(phase=phase, kind=kind, cutoff=cutoff, csr=csr,
                    csr_to_edge=csr_to_edge, multiplicity=mult, edge_ids=edge_ids,
                    per_relation=_relation_csrs(G, n, sel) if per_relation else {})

    deg_out = np.diff(csr.indptr)
    stats: Dict[str, Any] = {
        "edges_in_snapshot": int(edge_ids.shape[0]),
        "nnz": int(csr.nnz),
        "duplicate_coordinate_edges_merged": n_dup,
        "self_loops": int(np.sum(src == dst)),
        "isolated_rows": int(np.sum(deg_out == 0)),
        "max_out_degree": int(deg_out.max()) if deg_out.size else 0,
        "mean_out_degree": float(deg_out.mean()) if deg_out.size else 0.0,
        "memory_bytes_csr": int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes),
        "weights_all_unity": bool(np.all(csr.data == UNIT_EDGE_WEIGHT)),
    }
    if cutoff is not None:
        t = G.edge_time[sel]
        stats["max_timestamp_in_snapshot"] = int(t.max()) if t.size else None
        stats["min_timestamp_in_snapshot"] = int(t.min()) if t.size else None
    if snap.per_relation:
        stats["per_relation_nnz"] = {k: int(v.nnz) for k, v in snap.per_relation.items()}
    snap.stats = stats
    return snap


def build_all_snapshots(G: CanonicalGraph,
                        cut_points: Optional[Sequence[int]],
                        per_relation: bool = True) -> Dict[str, Snapshot]:
    """
    產生 snapshot_train / snapshot_val / snapshot_test。

    * temporal 資料集：cutoff = (T_train, T_val, T_test)，形成 monotonic filtration。
    * static 資料集：三個 phase 共用完整圖，並標記 kind=static_full
      (Regulation §15：不得虛構 timestamp，也就不存在真正的 PIT snapshot)。
    """
    if cut_points is None:
        return {p: build_snapshot(G, p, None, per_relation) for p in PHASES}
    _, t_train, t_val, t_test = (int(x) for x in cut_points)
    cutoffs = {"train": t_train, "val": t_val, "test": t_test}
    return {p: build_snapshot(G, p, cutoffs[p], per_relation) for p in PHASES}


def assert_monotone_filtration(snapshots: Dict[str, Snapshot]) -> Dict[str, Any]:
    """
    E_train ⊆ E_val ⊆ E_test (Regulation §11 / Methodology §III-B snapshot monotonicity)。
    以 edge id 集合的差集嚴格驗證，而非只比較 nnz 大小。
    """
    out: Dict[str, Any] = {}
    order = ["train", "val", "test"]
    for a, b in zip(order[:-1], order[1:]):
        sa, sb = snapshots[a], snapshots[b]
        if sa.kind == SNAPSHOT_STATIC_FULL:
            out[f"{a}_subseteq_{b}"] = {"status": "N/A", "reason": "static_full snapshot"}
            continue
        missing = np.setdiff1d(sa.edge_ids, sb.edge_ids, assume_unique=True)
        ok = missing.size == 0 and sa.nnz <= sb.nnz
        out[f"{a}_subseteq_{b}"] = {
            "status": "PASS" if ok else "FAIL",
            "edges_in_former_missing_from_latter": int(missing.size),
            "nnz": [sa.nnz, sb.nnz],
        }
        if not ok:
            raise AssertionError(
                f"Filtration 違反：E_{a} 不是 E_{b} 的子集 ({missing.size} 條邊遺失)。")
    return out
