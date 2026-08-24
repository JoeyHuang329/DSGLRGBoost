"""
canonical/schema.py
===================
DSGLRGBoost 的 canonical representation：G = (V, E, X, y, tau)。

Ingestion Regulation §1 規定模型層禁止讀取 Amazon.mat / dgraphfin.npz 等原始格式，
只能讀取這裡定義的 schema。本檔案是整個 pipeline 唯一的資料契約。

重要邊界
--------
* 本結構「不」持有 signed weight。所有 edge_weight 於 ingestion 階段恆為 1.0，
  signed weight 由 graph layer (Methodology §IV-A) 事後以 pointer substitution 寫入。
* 本結構「不」持有 Laplacian、descriptor、class weight、或任何 label-derived feature。
* 有向性原樣保留：Methodology §IV-B.2 的對稱化 W <- (W + W^T)/2 是 graph layer 的職責。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np

try:  # pandas 僅在 mixed-dtype 資料集 (Credit Card) 才需要
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore

from .constants import (
    DTYPE_BIRTH,
    DTYPE_EDGE_ENDPOINT,
    DTYPE_EDGE_TIME,
    DTYPE_EDGE_TYPE,
    DTYPE_EDGE_WEIGHT,
    DTYPE_FEATURE,
    DTYPE_LABEL,
    DTYPE_SPLIT,
    LABEL_BENIGN,
    LABEL_EXCLUDED,
    LABEL_FRAUD,
    TEMPORAL_UNAVAILABLE,
    UNIT_EDGE_WEIGHT,
)

FeatureMatrix = Union[np.ndarray, "pd.DataFrame"]

# 特徵語義種類 (Regulation §6.2)
KIND_CONTINUOUS = "continuous"
KIND_CATEGORICAL = "categorical"
KIND_BINARY = "binary"
KIND_IDENTIFIER = "identifier"   # 依 §6.1 必須被移除，不得進入 boosting model
VALID_KINDS = {KIND_CONTINUOUS, KIND_CATEGORICAL, KIND_BINARY, KIND_IDENTIFIER}


@dataclass
class CanonicalGraph:
    """統一資料表示。adapter 的唯一合法輸出型別。"""

    # ---- 身分 -------------------------------------------------------------
    dataset_name: str
    version: str
    source: str
    raw_checksums: Dict[str, str] = field(default_factory=dict)

    # ---- 節點 -------------------------------------------------------------
    num_nodes: int = 0
    original_node_id: Optional[np.ndarray] = None   # canonical id -> 原始 id
    features: Optional[FeatureMatrix] = None        # X, shape (N, F)
    feature_names: List[str] = field(default_factory=list)
    feature_kinds: List[str] = field(default_factory=list)

    # ---- 標籤 -------------------------------------------------------------
    label: Optional[np.ndarray] = None              # canonical: {0,1,-1}
    label_raw: Optional[np.ndarray] = None          # 原始標籤，保留供 audit
    label_mapping: Dict[str, int] = field(default_factory=dict)

    # ---- 邊 ---------------------------------------------------------------
    edge_src: Optional[np.ndarray] = None
    edge_dst: Optional[np.ndarray] = None
    edge_type: Optional[np.ndarray] = None          # relation id
    edge_time: Optional[np.ndarray] = None          # tau(e)，靜態資料集為 None
    edge_weight: Optional[np.ndarray] = None        # 恆為 1.0 (Methodology §III-C)

    relation_names: List[str] = field(default_factory=list)
    relation_is_union_view: List[bool] = field(default_factory=list)
    is_directed: bool = True
    stored_both_directions: bool = False            # 無向圖是否已存雙向邊

    # ---- 時間 -------------------------------------------------------------
    temporal_capability: str = TEMPORAL_UNAVAILABLE
    node_time: Optional[np.ndarray] = None          # 節點自帶時間 (Elliptic Time step)
    birth_time: Optional[np.ndarray] = None         # 由 preprocessing/split.py 填入

    # ---- 後處理產生 -------------------------------------------------------
    split: Optional[np.ndarray] = None              # {-1,0,1,2}

    # ---- 其他 -------------------------------------------------------------
    extra: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    # ======================================================================
    # 衍生屬性
    # ======================================================================
    @property
    def num_edges(self) -> int:
        return 0 if self.edge_src is None else int(self.edge_src.shape[0])

    @property
    def num_features(self) -> int:
        if self.features is None:
            return 0
        return int(self.features.shape[1])

    @property
    def num_relations(self) -> int:
        return len(self.relation_names)

    @property
    def is_temporal(self) -> bool:
        return self.temporal_capability != TEMPORAL_UNAVAILABLE

    def supervisable_mask(self) -> np.ndarray:
        """V^lab = {v : y(v) in {0,1}} (Methodology Definition 1)。"""
        if self.label is None:
            return np.zeros(self.num_nodes, dtype=bool)
        return (self.label == LABEL_BENIGN) | (self.label == LABEL_FRAUD)

    def feature_array(self) -> np.ndarray:
        """回傳 float32 的 ndarray 視圖 (DataFrame 亦可，但只在全數值時)。"""
        if self.features is None:
            raise ValueError("features 尚未建立")
        if pd is not None and isinstance(self.features, pd.DataFrame):
            return self.features.to_numpy(dtype=DTYPE_FEATURE, copy=False)
        return np.asarray(self.features, dtype=DTYPE_FEATURE)

    def memory_bytes(self) -> Dict[str, int]:
        """記憶體帳本 (Methodology §III-C 的 memory ledger)。"""
        def nb(a) -> int:
            if a is None:
                return 0
            if pd is not None and isinstance(a, pd.DataFrame):
                return int(a.memory_usage(deep=True).sum())
            return int(np.asarray(a).nbytes)

        ledger = {
            "features": nb(self.features),
            "label": nb(self.label) + nb(self.label_raw),
            "edge_table": (nb(self.edge_src) + nb(self.edge_dst) +
                           nb(self.edge_type) + nb(self.edge_time) + nb(self.edge_weight)),
            "birth_time": nb(self.birth_time),
            "split": nb(self.split),
            "original_node_id": nb(self.original_node_id),
        }
        ledger["total"] = int(sum(ledger.values()))
        return ledger

    # ======================================================================
    # dtype 正規化與最小不變量
    # ======================================================================
    def enforce_dtypes(self) -> "CanonicalGraph":
        """依 Regulation §13 統一 dtype。"""
        if self.edge_src is not None:
            self.edge_src = np.ascontiguousarray(self.edge_src, dtype=DTYPE_EDGE_ENDPOINT)
            self.edge_dst = np.ascontiguousarray(self.edge_dst, dtype=DTYPE_EDGE_ENDPOINT)
            m = self.edge_src.shape[0]
            if self.edge_type is None:
                self.edge_type = np.zeros(m, dtype=DTYPE_EDGE_TYPE)
            else:
                self.edge_type = np.ascontiguousarray(self.edge_type, dtype=DTYPE_EDGE_TYPE)
            if self.edge_time is not None:
                self.edge_time = np.ascontiguousarray(self.edge_time, dtype=DTYPE_EDGE_TIME)
            if self.edge_weight is None:
                self.edge_weight = np.full(m, UNIT_EDGE_WEIGHT, dtype=DTYPE_EDGE_WEIGHT)
            else:
                self.edge_weight = np.ascontiguousarray(self.edge_weight, dtype=DTYPE_EDGE_WEIGHT)
        if self.label is not None:
            self.label = np.ascontiguousarray(self.label, dtype=DTYPE_LABEL)
        if self.birth_time is not None:
            self.birth_time = np.ascontiguousarray(self.birth_time, dtype=DTYPE_BIRTH)
        if self.split is not None:
            self.split = np.ascontiguousarray(self.split, dtype=DTYPE_SPLIT)
        if self.features is not None and not (pd is not None and isinstance(self.features, pd.DataFrame)):
            self.features = np.ascontiguousarray(self.features, dtype=DTYPE_FEATURE)
        # 只有在真的有邊時才補上預設 relation 名稱；
        # 邊表為空的資料集 (Credit Card) 必須誠實地宣告 0 個 relation。
        if not self.relation_names and self.num_edges > 0:
            self.relation_names = ["default"]
        if len(self.relation_is_union_view) != len(self.relation_names):
            self.relation_is_union_view = [False] * len(self.relation_names)
        return self

    def assert_adapter_contract(self) -> None:
        """
        Regulation §3：adapter 禁止做 sign inference / Laplacian / class balancing /
        label-dependent feature construction。這裡以可機械檢查的必要條件把關。
        """
        if self.edge_weight is not None and self.num_edges > 0:
            if not np.all(self.edge_weight == UNIT_EDGE_WEIGHT):
                raise AssertionError(
                    "Adapter 契約違反：ingestion 階段所有 edge_weight 必須為 1.0，"
                    "signed weight 只能由 graph layer 產生 (Methodology §III-C)。"
                )
        if self.label is not None:
            bad = np.setdiff1d(np.unique(self.label), np.array([LABEL_BENIGN, LABEL_FRAUD, LABEL_EXCLUDED]))
            if bad.size:
                raise AssertionError(f"canonical label 只允許 {{0,1,-1}}，卻出現 {bad.tolist()}")
        for k in self.feature_kinds:
            if k not in VALID_KINDS:
                raise AssertionError(f"未知的 feature kind: {k}")
        if KIND_IDENTIFIER in self.feature_kinds:
            raise AssertionError(
                "Regulation §6.1：identifier 欄位必須在 adapter 內就被移除，"
                "不得以 feature 形式進入 canonical schema。"
            )

    def summary(self) -> Dict[str, Any]:
        lab = self.label if self.label is not None else np.zeros(0, dtype=np.int8)
        sup = self.supervisable_mask()
        n_fraud = int(np.sum(lab == LABEL_FRAUD))
        n_sup = int(sup.sum())
        return {
            "dataset": self.dataset_name,
            "N": self.num_nodes,
            "E": self.num_edges,
            "F": self.num_features,
            "relations": self.relation_names,
            "directed": self.is_directed,
            "temporal_capability": self.temporal_capability,
            "supervisable_nodes": n_sup,
            "fraud_nodes": n_fraud,
            "fraud_rate_over_supervisable": (n_fraud / n_sup) if n_sup else None,
            "label_distribution_canonical": {
                str(int(k)): int(v) for k, v in zip(*np.unique(lab, return_counts=True))
            },
        }
