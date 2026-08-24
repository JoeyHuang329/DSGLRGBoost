"""
adapters/creditcard.py
======================
Stage 5 —— tabular-to-graph case study (Ingestion Regulation §20)。

EDA 事實::

    shape (10000, 10)
    columns: transaction_id, amount, transaction_hour, merchant_category,
             foreign_transaction, location_mismatch, device_trust_score,
             velocity_last_24h, cardholder_age, is_fraud
    is_fraud: {0: 9849, 1: 151}  (1.51%)

本 adapter 的關鍵設計決定有二，且兩者都是「刻意不做事」：

1. **不建任何邊。** Regulation §20 要求先回答「什麼是 node / edge /
   edge timestamp」。任何在 ingestion 層自行接出的 kNN 圖或 category 圖都是
   人工圖而非原生 topology，會使跨資料集 robustness 的宣稱失效。
   目前輸出 0 條邊，由 sanity gate 以 EMPTY-BY-DESIGN 擋住它進入 training。
   見 <<REVIEW:CREDITCARD_EDGE_POLICY>>。

2. **不宣稱 temporal。** Regulation §8 指出 `transaction_hour` 只是
   hour-of-day，無法區分日期與交易先後。除非人工確認列順序即時間順序
   (<<REVIEW:CREDITCARD_CHRONOLOGY>>)，否則 temporal_capability 標為
   unavailable，走 random split。

`transaction_id` 依 Regulation §6.1 被移除，只保留於 original_node_id。
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ..canonical.constants import (
    DTYPE_EDGE_ENDPOINT,
    DTYPE_EDGE_TIME,
    DTYPE_EDGE_WEIGHT,
    LABEL_BENIGN,
    LABEL_FRAUD,
    TEMPORAL_DERIVED,
    TEMPORAL_UNAVAILABLE,
    review,
)
from ..canonical.schema import (
    KIND_BINARY,
    KIND_CATEGORICAL,
    KIND_CONTINUOUS,
    CanonicalGraph,
)
from .base import BaseAdapter, remap_multiclass_label

EDGE_POLICY = review("<<REVIEW:CREDITCARD_EDGE_POLICY>>")          # "none"
ID_COLUMNS = ("transaction_id",)
LABEL_COLUMN = "is_fraud"

#: <<REVIEW:CREDITCARD_FEATURE_KINDS>> —— transaction_hour 暫定為連續型
FEATURE_KINDS: Dict[str, str] = {
    "amount": KIND_CONTINUOUS,
    "transaction_hour": KIND_CONTINUOUS,
    "merchant_category": KIND_CATEGORICAL,
    "foreign_transaction": KIND_BINARY,
    "location_mismatch": KIND_BINARY,
    "device_trust_score": KIND_CONTINUOUS,
    "velocity_last_24h": KIND_CONTINUOUS,
    "cardholder_age": KIND_CONTINUOUS,
}


class CreditCardAdapter(BaseAdapter):

    name = "creditcard"
    version = "1.0"
    source = "Kaggle"
    default_files = {"csv": "Kaggle_Credit_Card_Fraud.csv"}

    def __init__(self, raw_root: str, **options: Any) -> None:
        super().__init__(raw_root, **options)
        self.assume_chronological = bool(options.get(
            "assume_row_order_chronological",
            review("<<REVIEW:CREDITCARD_CHRONOLOGY>>")))
        self.edge_policy = options.get("edge_policy", EDGE_POLICY)

    def build(self) -> CanonicalGraph:
        path = self.resolve(self.default_files["csv"])
        self.register_checksum(path)
        df = pd.read_csv(path)

        if LABEL_COLUMN not in df.columns:
            raise KeyError(f"找不到標籤欄 '{LABEL_COLUMN}'。")

        num_nodes = int(len(df))
        original_node_id = (df[ID_COLUMNS[0]].to_numpy(dtype=np.int64)
                            if ID_COLUMNS[0] in df.columns
                            else np.arange(num_nodes, dtype=np.int64))

        # --- 特徵：移除 identifier 與 label ---------------------------------
        drop = set(ID_COLUMNS) | {LABEL_COLUMN}
        feature_cols: List[str] = [c for c in df.columns if c not in drop]
        kinds: List[str] = []
        for c in feature_cols:
            if c in FEATURE_KINDS:
                kinds.append(FEATURE_KINDS[c])
            elif df[c].dtype == object:
                kinds.append(KIND_CATEGORICAL)
            elif set(pd.unique(df[c].dropna())) <= {0, 1}:
                kinds.append(KIND_BINARY)
            else:
                kinds.append(KIND_CONTINUOUS)
                self.note(f"欄位 '{c}' 未列於 FEATURE_KINDS，自動判定為 continuous —— 請人工確認。")
        self.note(f"依 Regulation §6.1 移除 identifier 欄位 {list(ID_COLUMNS)}；"
                  f"僅保留於 original_node_id，不進入 boosting model。")

        features = df[feature_cols].copy()   # 混合型 DataFrame，編碼交由 preprocessing 層

        # --- 標籤 -----------------------------------------------------------
        label_raw = df[LABEL_COLUMN].to_numpy(dtype=np.int64)
        label = remap_multiclass_label(label_raw, {0: LABEL_BENIGN, 1: LABEL_FRAUD})

        # --- 時間 -----------------------------------------------------------
        if self.assume_chronological:
            node_time = np.arange(num_nodes, dtype=DTYPE_EDGE_TIME)
            temporal = TEMPORAL_DERIVED
            self.note("已依 <<REVIEW:CREDITCARD_CHRONOLOGY>>=True 建立 derived event index。"
                      "論文中必須稱之為 derived temporal ordering，不得等同真實 timestamp。")
        else:
            node_time = None
            temporal = TEMPORAL_UNAVAILABLE
            self.note("未確認列順序即時間順序，temporal_capability=unavailable；"
                      "transaction_hour 僅為 hour-of-day，不能作為時間軸 (Regulation §8)。")

        # --- 邊：刻意留空 -----------------------------------------------------
        if self.edge_policy != "none":
            raise NotImplementedError(
                f"edge_policy='{self.edge_policy}' 屬於 Graph Construction layer 的職責，"
                f"不得在 adapter 內實作 (Regulation §3 / §20 Stage 5)。")
        empty = np.zeros(0, dtype=DTYPE_EDGE_ENDPOINT)
        self.note("edge_policy='none'：ingestion 不建構任何邊。"
                  "kNN / merchant-category / card-entity 圖屬於人工 topology，"
                  "必須在 graph layer 明確標記後才可使用 (<<REVIEW:CREDITCARD_EDGE_POLICY>>)。")

        G = CanonicalGraph(
            dataset_name=self.name,
            version=self.version,
            source=self.source,
            num_nodes=num_nodes,
            original_node_id=original_node_id,
            features=features,
            feature_names=feature_cols,
            feature_kinds=kinds,
            label=label,
            label_raw=label_raw,
            label_mapping={"0": LABEL_BENIGN, "1": LABEL_FRAUD},
            edge_src=empty,
            edge_dst=empty.copy(),
            edge_type=np.zeros(0, dtype=np.int16),
            edge_time=(np.zeros(0, dtype=DTYPE_EDGE_TIME) if node_time is not None else None),
            edge_weight=np.zeros(0, dtype=DTYPE_EDGE_WEIGHT),
            relation_names=[],
            relation_is_union_view=[],
            is_directed=False,
            stored_both_directions=False,
            temporal_capability=temporal,
            node_time=node_time,
            extra={
                "node_semantics": "one transaction = one node",
                "edge_policy": self.edge_policy,
                "graph_is_empty_by_design": True,
                "identifier_columns_removed": list(ID_COLUMNS),
                "categorical_columns": [c for c, k in zip(feature_cols, kinds)
                                        if k == KIND_CATEGORICAL],
            },
        )
        return self.finalize(G)
