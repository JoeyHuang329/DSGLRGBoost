"""
adapters/base.py
================
Dataset Adapter 的共同基底 (Ingestion Regulation §3)。

Adapter 的唯一職責::

    load -> identify entities -> extract features -> extract labels
         -> extract edges -> extract timestamps / edge types
         -> canonicalize IDs -> return CanonicalGraph

Adapter 絕對禁止::

    sign inference / graph Laplacian / model-specific feature engineering
    class balancing / oversampling / label-dependent feature construction

前四項無法完全以程式碼證明，但 `CanonicalGraph.assert_adapter_contract()`
以「edge_weight 必須恆為 1.0」「feature_provenance 必須全為 raw」等必要條件
機械式地把守大部分違規路徑。
"""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..canonical.constants import (
    DTYPE_EDGE_ENDPOINT,
    DTYPE_EDGE_TIME,
    DTYPE_EDGE_TYPE,
    DTYPE_EDGE_WEIGHT,
    LABEL_EXCLUDED,
    UNIT_EDGE_WEIGHT,
)
from ..canonical.schema import CanonicalGraph


def compute_checksum(file_path: str, chunk: int = 1 << 20) -> str:
    """MD5 checksum，與既有 generate_manifest_*.py 相容。"""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            hasher.update(block)
    return hasher.hexdigest()


class BaseAdapter(ABC):
    """所有 dataset adapter 的基底。"""

    name: str = "base"
    version: str = "1.0"
    source: str = "unknown"
    #: 相對於 raw_root 的候選路徑，依序嘗試 (支援 data/ 與 data/raw/ 兩種佈局)
    default_files: Dict[str, str] = {}

    def __init__(self, raw_root: str, **options: Any) -> None:
        self.raw_root = raw_root
        self.options = options
        self.notes: List[str] = []
        self.checksums: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # 路徑與檔案
    # ------------------------------------------------------------------
    def resolve(self, relative: str, required: bool = True) -> Optional[str]:
        """
        依序在 <raw_root>/raw/、<raw_root>/、<raw_root>/.. 尋找檔案，
        讓專案可以從目前的 data/*.mat 佈局平順地遷移到 Regulation §19 的 data/raw/。
        """
        candidates = [
            os.path.join(self.raw_root, "raw", relative),
            os.path.join(self.raw_root, relative),
            os.path.join(self.raw_root, "..", relative),
        ]
        for c in candidates:
            if os.path.exists(c):
                return os.path.abspath(c)
        if required:
            raise FileNotFoundError(
                f"[{self.name}] 找不到 {relative}；已嘗試：\n  " + "\n  ".join(candidates)
            )
        return None

    def register_checksum(self, path: str, key: Optional[str] = None) -> None:
        self.checksums[key or os.path.basename(path)] = compute_checksum(path)

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    # ------------------------------------------------------------------
    # ID canonicalization (Regulation §5)
    # ------------------------------------------------------------------
    @staticmethod
    def canonicalize_ids(original_ids: np.ndarray,
                         order_by: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        original id -> contiguous {0..N-1}。

        Parameters
        ----------
        original_ids : 去重後的原始 id 陣列
        order_by     : 若提供，canonical id 依此鍵排序 (Elliptic 以 time step 排序，
                       使 id 與時間單調對齊，方便除錯與 OOT 檢視)

        Returns
        -------
        sorted_original_ids : canonical id -> original id 的查表
        meta                : 供 audit 的中繼資訊
        """
        uniq = np.unique(original_ids)
        if uniq.shape[0] != original_ids.shape[0]:
            raise AssertionError("原始 node id 有重複，違反 Regulation §5 的唯一性 audit。")
        if order_by is not None:
            order = np.lexsort((original_ids, order_by))
            arranged = original_ids[order]
        else:
            arranged = uniq
        return arranged, {
            "num_nodes": int(arranged.shape[0]),
            "ordered_by": "custom_key" if order_by is not None else "original_id_ascending",
            "id_range": [int(np.min(arranged)), int(np.max(arranged))] if arranged.size else None,
        }

    @staticmethod
    def map_ids(values: np.ndarray, canonical_lookup: np.ndarray) -> np.ndarray:
        """
        以 sorted lookup + searchsorted 把原始 id 映射成 canonical id。
        找不到的以 -1 表示 (由呼叫端決定丟棄或報錯)。
        """
        order = np.argsort(canonical_lookup, kind="stable")
        sorted_lookup = canonical_lookup[order]
        pos = np.searchsorted(sorted_lookup, values)
        pos_clipped = np.clip(pos, 0, sorted_lookup.shape[0] - 1)
        hit = sorted_lookup[pos_clipped] == values
        out = np.where(hit, order[pos_clipped], -1)
        return out.astype(np.int64)

    # ------------------------------------------------------------------
    # 邊表組裝
    # ------------------------------------------------------------------
    @staticmethod
    def stack_relations(blocks: Iterable[Tuple[str, np.ndarray, np.ndarray]]
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """把多個 (relation_name, src, dst) 區塊堆成單一 SoA 邊表。"""
        names: List[str] = []
        srcs, dsts, types = [], [], []
        for rid, (rname, s, d) in enumerate(blocks):
            names.append(rname)
            srcs.append(np.asarray(s, dtype=DTYPE_EDGE_ENDPOINT))
            dsts.append(np.asarray(d, dtype=DTYPE_EDGE_ENDPOINT))
            types.append(np.full(len(s), rid, dtype=DTYPE_EDGE_TYPE))
        if not names:
            return (np.zeros(0, DTYPE_EDGE_ENDPOINT), np.zeros(0, DTYPE_EDGE_ENDPOINT),
                    np.zeros(0, DTYPE_EDGE_TYPE), [])
        return (np.concatenate(srcs), np.concatenate(dsts),
                np.concatenate(types), names)

    # ------------------------------------------------------------------
    # 建構
    # ------------------------------------------------------------------
    @abstractmethod
    def build(self) -> CanonicalGraph:
        """讀原始檔案並回傳 CanonicalGraph。"""

    def finalize(self, G: CanonicalGraph) -> CanonicalGraph:
        """統一補齊 dtype、unity weight，並執行 adapter 契約檢查。"""
        if G.edge_src is not None and G.edge_weight is None:
            G.edge_weight = np.full(G.num_edges, UNIT_EDGE_WEIGHT, dtype=DTYPE_EDGE_WEIGHT)
        if G.edge_time is not None:
            G.edge_time = G.edge_time.astype(DTYPE_EDGE_TIME, copy=False)
        if G.edge_type is not None:
            G.edge_type = G.edge_type.astype(DTYPE_EDGE_TYPE, copy=False)
        G.raw_checksums = dict(self.checksums)
        G.notes.extend(self.notes)
        G.enforce_dtypes()
        G.assert_adapter_contract()
        return G


def sparse_to_coo_pairs(matrix) -> Tuple[np.ndarray, np.ndarray]:
    """把 scipy 稀疏矩陣轉成 (row, col) 端點對；顯式零會被剔除。"""
    coo = matrix.tocoo()
    keep = coo.data != 0
    return (coo.row[keep].astype(DTYPE_EDGE_ENDPOINT, copy=False),
            coo.col[keep].astype(DTYPE_EDGE_ENDPOINT, copy=False))


def remap_multiclass_label(raw: np.ndarray, mapping: Dict[int, int]) -> np.ndarray:
    """
    依 Regulation §7 把原始多類別標籤映射到 {0,1,-1}。
    未列於 mapping 的值一律視為 LABEL_EXCLUDED，並非靜默丟棄 —— 呼叫端會 audit。
    """
    out = np.full(raw.shape[0], LABEL_EXCLUDED, dtype=np.int8)
    for src_val, dst_val in mapping.items():
        out[raw == src_val] = dst_val
    return out
