"""
adapters/elliptic.py
====================
Stage 2 —— 第二個真正的 temporal dataset (Ingestion Regulation §20)。

EDA 事實::

    txs_classes.csv   (203769, 2)    class in {1,2,3}；1=illicit, 2=licit, 3=unknown
    txs_edgelist.csv  (234355, 2)    txId1 -> txId2，有向
    txs_features.csv  (203769, 184)  col0 = txId, col1 = 'Time step' in [1,49]

三個必須被明確處理的資料語義問題：

1. **節點 id 不連續**：txId 是比特幣交易的原始 id，必須建立
   `original txId -> contiguous node_id` 映射 (Regulation §5)。
   本 adapter 依 (Time step, txId) 排序後編號，使 canonical id 與時間單調對齊。
2. **時間掛在節點而非邊上**：manifest 已記錄 `has_edge_timestamp = false`。
   Methodology Eq.(2) 的 b(v) 卻定義在邊的 τ 上，因此必須先由端點時間導出
   τ(e)，規則登記於 <<REVIEW:ELLIPTIC_EDGE_TIME_RULE>>。
3. **標籤含 unknown**：類別 3 佔 77%，依 Regulation §7 映射為 -1
   —— 留在 topology，不進 supervised loss。
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import pandas as pd

from ..canonical.constants import (
    DTYPE_EDGE_ENDPOINT,
    DTYPE_EDGE_TIME,
    DTYPE_FEATURE,
    LABEL_BENIGN,
    LABEL_EXCLUDED,
    LABEL_FRAUD,
    TEMPORAL_NATIVE,
    review,
)
from ..canonical.schema import KIND_CONTINUOUS, CanonicalGraph
from .base import BaseAdapter, remap_multiclass_label

#: 不再有硬編碼切分點；與 DGraph-Fin 共用 preprocessing/cutpoints.py 的導出機制。
DEFAULT_CUT_POINTS = None

#: 已裁決：tau(e) = max(t_u, t_v)。理由與算式變動見 docs/論文債.md 第 2 節。
EDGE_TIME_RULE = "max"

#: 1 = illicit(fraud), 2 = licit(benign), 3 = unknown
LABEL_MAP: Dict[int, int] = {1: LABEL_FRAUD, 2: LABEL_BENIGN}


class EllipticAdapter(BaseAdapter):

    name = "elliptic"
    version = "Elliptic++"
    source = "Elliptic / Kaggle (Weber et al., KDD-AML 2019)"
    default_files = {
        "dir": "Elliptic++ Dataset",
        "classes": "txs_classes.csv",
        "edgelist": "txs_edgelist.csv",
        "features": "txs_features.csv",
    }

    def __init__(self, raw_root: str, **options: Any) -> None:
        super().__init__(raw_root, **options)
        self.edge_time_rule = options.get("edge_time_rule", EDGE_TIME_RULE)

    def _dir(self) -> str:
        for cand in (os.path.join(self.raw_root, "raw", self.default_files["dir"]),
                     os.path.join(self.raw_root, self.default_files["dir"])):
            if os.path.isdir(cand):
                return os.path.abspath(cand)
        raise FileNotFoundError(f"[{self.name}] 找不到資料夾 {self.default_files['dir']}")

    def build(self) -> CanonicalGraph:
        base = self._dir()
        f_feat = os.path.join(base, self.default_files["features"])
        f_cls = os.path.join(base, self.default_files["classes"])
        f_edge = os.path.join(base, self.default_files["edgelist"])
        for p in (f_feat, f_cls, f_edge):
            self.register_checksum(p)

        df_feat = pd.read_csv(f_feat, low_memory=False)
        df_cls = pd.read_csv(f_cls, low_memory=False)
        df_edge = pd.read_csv(f_edge, low_memory=False)

        id_col = df_feat.columns[0]
        time_col = df_feat.columns[1]
        feat_cols = list(df_feat.columns[2:])

        tx_id = df_feat[id_col].to_numpy(dtype=np.int64)
        time_step = pd.to_numeric(df_feat[time_col], errors="coerce").to_numpy()
        if np.isnan(time_step).any():
            raise ValueError("txs_features.csv 的 Time step 欄含有無法解析的值。")
        time_step = time_step.astype(np.int64)

        # --- Node ID canonicalization (Regulation §5) ------------------------
        order = np.lexsort((tx_id, time_step))          # 先按 time step，再按 txId
        original_node_id = tx_id[order]
        node_time = time_step[order].astype(DTYPE_EDGE_TIME, copy=False)
        features = df_feat.iloc[order][feat_cols].to_numpy(dtype=DTYPE_FEATURE)
        num_nodes = int(original_node_id.shape[0])
        if np.unique(original_node_id).shape[0] != num_nodes:
            raise AssertionError("txs_features.csv 中的 txId 有重複，違反節點唯一性 audit。")
        self.note(f"canonical id 依 (Time step, txId) 遞增指派：{original_node_id[0]} -> 0, "
                  f"{original_node_id[1]} -> 1, ...；id 與時間單調對齊。")

        # --- 標籤 -----------------------------------------------------------
        cls_id_col, cls_col = df_cls.columns[0], df_cls.columns[1]
        cls_lookup = pd.Series(
            pd.to_numeric(df_cls[cls_col], errors="coerce").to_numpy(),
            index=df_cls[cls_id_col].to_numpy(dtype=np.int64),
        )
        aligned = cls_lookup.reindex(original_node_id)
        n_missing_label = int(aligned.isna().sum())
        label_raw = aligned.fillna(3).to_numpy(dtype=np.int64)   # 缺標籤者併入 unknown
        label = remap_multiclass_label(label_raw, LABEL_MAP)
        if n_missing_label:
            self.note(f"{n_missing_label} 個節點在 txs_classes.csv 中找不到標籤，"
                      f"併入 unknown(3) -> {LABEL_EXCLUDED}。")
        self.note(f"類別 3 (unknown) 共 {int((label_raw == 3).sum())} 個節點映射為 "
                  f"{LABEL_EXCLUDED}：保留於 topology，不進 supervised loss。")

        # --- 邊 --------------------------------------------------------------
        src_raw = df_edge.iloc[:, 0].to_numpy(dtype=np.int64)
        dst_raw = df_edge.iloc[:, 1].to_numpy(dtype=np.int64)
        src = self.map_ids(src_raw, original_node_id)
        dst = self.map_ids(dst_raw, original_node_id)
        valid = (src >= 0) & (dst >= 0)
        n_dropped = int((~valid).sum())
        if n_dropped:
            self.note(f"{n_dropped} 條邊的端點不存在於 node table，已丟棄 "
                      f"(Regulation §5 的 endpoint audit)。")
        src = src[valid].astype(DTYPE_EDGE_ENDPOINT, copy=False)
        dst = dst[valid].astype(DTYPE_EDGE_ENDPOINT, copy=False)

        # --- 由端點時間導出 τ(e) --------------------------------------------
        ts_src, ts_dst = node_time[src], node_time[dst]
        n_cross = int(np.sum(ts_src != ts_dst))
        if self.edge_time_rule == "max":
            edge_time = np.maximum(ts_src, ts_dst)
        elif self.edge_time_rule == "min":
            edge_time = np.minimum(ts_src, ts_dst)
        else:
            raise ValueError(f"未知的 edge_time_rule: {self.edge_time_rule}")
        edge_time = edge_time.astype(DTYPE_EDGE_TIME, copy=False)
        self.note(f"τ(e) 由端點 Time step 以 '{self.edge_time_rule}' 導出 "
                  f"(<<REVIEW:ELLIPTIC_EDGE_TIME_RULE>>)；跨時間步的邊有 {n_cross} 條 "
                  f"({n_cross / max(len(src), 1):.4%})。")

        G = CanonicalGraph(
            dataset_name=self.name,
            version=self.version,
            source=self.source,
            num_nodes=num_nodes,
            original_node_id=original_node_id,
            features=features,
            feature_names=[str(c) for c in feat_cols],
            feature_kinds=[KIND_CONTINUOUS] * len(feat_cols),
            label=label,
            label_raw=label_raw,
            label_mapping={"1": LABEL_FRAUD, "2": LABEL_BENIGN, "3": LABEL_EXCLUDED},
            edge_src=src,
            edge_dst=dst,
            edge_type=None,
            edge_time=edge_time,
            relation_names=["txs_txs"],
            relation_is_union_view=[False],
            is_directed=True,           # 資金流動具方向性
            stored_both_directions=False,
            temporal_capability=TEMPORAL_NATIVE,
            node_time=node_time,
            extra={
                "default_cut_points": DEFAULT_CUT_POINTS,
                "time_step_range": [int(node_time.min()), int(node_time.max())],
                "edge_time_rule": self.edge_time_rule,
                "cross_timestep_edges": n_cross,
                "dropped_edges_unknown_endpoint": n_dropped,
                "documented_shutdown_step": 43,
                "id_column": str(id_col),
                "time_column": str(time_col),
            },
        )
        return self.finalize(G)
