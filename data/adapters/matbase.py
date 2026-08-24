"""
adapters/matbase.py
===================
Amazon 與 YelpChi 共用的 .mat multi-relation 讀取邏輯。

兩者是同一種上游封裝 (CARE-GNN 系列的統一格式)：一個 features 稀疏矩陣、
一個 (1,N) 的 label、以及一個 `homo` 加三個 `net_*` 的關係矩陣族。

Regulation §14 的核心要求在此實作：

    多重關係在 ingestion 階段必須以 relation_id 保留，
    是否合併 (R1 relation-specific / R2 union / R3 relation-weighted)
    推遲到 Graph Construction / Ablation layer 決定。

Regulation §15：這兩個資料集沒有可靠時間資訊，因此
`temporal_capability = unavailable`，且**不得**自行填入假 timestamp。
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.io
import scipy.sparse as sp

from ..canonical.constants import (
    DTYPE_EDGE_ENDPOINT,
    DTYPE_FEATURE,
    LABEL_BENIGN,
    LABEL_FRAUD,
    TEMPORAL_UNAVAILABLE,
    review,
)
from ..canonical.schema import KIND_CONTINUOUS, CanonicalGraph
from .base import BaseAdapter, remap_multiclass_label, sparse_to_coo_pairs

LABEL_MAP: Dict[int, int] = {0: LABEL_BENIGN, 1: LABEL_FRAUD}


class MatMultiRelationAdapter(BaseAdapter):
    """.mat 格式多重關係詐騙資料集的共同實作。"""

    mat_file: str = ""
    relation_keys: Tuple[str, ...] = ()
    #: 哪些 relation 被認定為其餘關係的聯集視圖 —— 見 <<REVIEW:MULTIRELATION_UNION_VIEW>>
    union_view_keys: Tuple[str, ...] = ("homo",)
    entity_semantics: str = ""

    def __init__(self, raw_root: str, **options: Any) -> None:
        super().__init__(raw_root, **options)
        selected = options.get("relations")
        self.selected_relations: List[str] = (
            list(selected) if selected else list(self.relation_keys))

    def build(self) -> CanonicalGraph:
        path = self.resolve(self.mat_file)
        self.register_checksum(path)
        mat = scipy.io.loadmat(path)

        features_sp = mat["features"]
        features = (features_sp.toarray() if sp.issparse(features_sp) else np.asarray(features_sp))
        features = np.ascontiguousarray(features, dtype=DTYPE_FEATURE)
        num_nodes = int(features.shape[0])

        label_raw = np.asarray(mat["label"]).flatten().astype(np.int64)
        if label_raw.shape[0] != num_nodes:
            raise AssertionError(
                f"label 長度 {label_raw.shape[0]} 與 features 列數 {num_nodes} 不一致 "
                f"(Regulation §5 的 alignment audit)。")
        label = remap_multiclass_label(label_raw, LABEL_MAP)

        # --- 逐關係抽邊 ------------------------------------------------------
        blocks: List[Tuple[str, np.ndarray, np.ndarray]] = []
        per_relation_counts: Dict[str, int] = {}
        symmetry: Dict[str, bool] = {}
        for key in self.selected_relations:
            if key not in mat:
                self.note(f"關係 '{key}' 不存在於 {self.mat_file}，略過。")
                continue
            A = mat[key]
            if A.shape != (num_nodes, num_nodes):
                raise AssertionError(f"關係 '{key}' 維度 {A.shape} 與 N={num_nodes} 不符。")
            r, c = sparse_to_coo_pairs(A)
            blocks.append((key, r, c))
            per_relation_counts[key] = int(r.shape[0])
            # 對稱性檢測：抽樣比較 A 與 A^T 的 nnz 與差集大小
            symmetry[key] = bool((A != A.T).nnz == 0)

        src, dst, etype, relation_names = self.stack_relations(blocks)

        # --- union view 檢核 (<<REVIEW:MULTIRELATION_UNION_VIEW>>) ------------
        union_check = self._check_union_view(relation_names, src, dst, etype, num_nodes)

        all_symmetric = all(symmetry.get(k, False) for k in relation_names)
        self.note(
            f"關係對稱性：{symmetry}；"
            + ("四個關係矩陣皆對稱，故每條無向邊已以雙向形式存在於邊表中。"
               if all_symmetric else
               "偵測到非對稱關係矩陣，邊表原樣保留方向，是否對稱化由 graph layer 決定。")
        )
        self.note("Regulation §14：relation_id 完整保留；R1/R2/R3 三種 configuration "
                  "應於 Graph Construction / Ablation layer 比較，ingestion 不做合併。")
        self.note("Regulation §15：本資料集無 edge timestamp，temporal_capability=unavailable，"
                  "禁止自行生成 timestamp；只能進入 Static Signed Graph Protocol。")

        G = CanonicalGraph(
            dataset_name=self.name,
            version=self.version,
            source=self.source,
            num_nodes=num_nodes,
            original_node_id=np.arange(num_nodes, dtype=np.int64),
            features=features,
            feature_names=[f"f{i}" for i in range(features.shape[1])],
            feature_kinds=[KIND_CONTINUOUS] * features.shape[1],
            label=label,
            label_raw=label_raw,
            label_mapping={"0": LABEL_BENIGN, "1": LABEL_FRAUD},
            edge_src=src.astype(DTYPE_EDGE_ENDPOINT, copy=False),
            edge_dst=dst.astype(DTYPE_EDGE_ENDPOINT, copy=False),
            edge_type=etype,
            edge_time=None,                      # 沒有就是沒有 (Rule 1)
            relation_names=relation_names,
            relation_is_union_view=[k in self.union_view_keys for k in relation_names],
            is_directed=False,
            stored_both_directions=all_symmetric,
            temporal_capability=TEMPORAL_UNAVAILABLE,
            node_time=None,
            extra={
                "entity_semantics": self.entity_semantics,
                "edge_counts_by_relation": per_relation_counts,
                "relation_symmetry": symmetry,
                "union_view_check": union_check,
                "static_protocol": "Static Signed Graph Protocol (Regulation §15)",
            },
        )
        return self.finalize(G)

    # ------------------------------------------------------------------
    def _check_union_view(self, relation_names: List[str], src: np.ndarray,
                          dst: np.ndarray, etype: np.ndarray, n: int) -> Dict[str, Any]:
        """
        實測 `homo` 是否等於其餘關係的聯集。
        若差集非空，<<REVIEW:MULTIRELATION_UNION_VIEW>> 的預設假設 (True) 就是錯的，
        R2 union graph 設定必須改寫。
        """
        out: Dict[str, Any] = {"assumed_union_view": list(self.union_view_keys)}
        for uk in self.union_view_keys:
            if uk not in relation_names:
                continue
            uid = relation_names.index(uk)
            key_u = self._pair_key(src[etype == uid], dst[etype == uid], n)
            others = np.concatenate([
                self._pair_key(src[etype == i], dst[etype == i], n)
                for i, name in enumerate(relation_names) if name != uk
            ]) if len(relation_names) > 1 else np.zeros(0, dtype=np.int64)
            others = np.unique(others)
            key_u = np.unique(key_u)
            out[uk] = {
                "nnz_union_view": int(key_u.size),
                "nnz_others_deduplicated": int(others.size),
                "in_others_not_in_union_view": int(np.setdiff1d(others, key_u, assume_unique=True).size),
                "in_union_view_not_in_others": int(np.setdiff1d(key_u, others, assume_unique=True).size),
            }
            if out[uk]["in_others_not_in_union_view"] > 0:
                self.note(
                    f"[警告] '{uk}' 並非其餘關係的聯集：有 "
                    f"{out[uk]['in_others_not_in_union_view']} 條邊存在於 net_* 卻不在 {uk} 中。"
                    f"請重新檢視 <<REVIEW:MULTIRELATION_UNION_VIEW>>。")
        return out

    @staticmethod
    def _pair_key(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
        return src.astype(np.int64) * np.int64(n) + dst.astype(np.int64)
