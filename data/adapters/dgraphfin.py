"""
adapters/dgraphfin.py
=====================
Stage 1 —— reference implementation (Ingestion Regulation §20)。

DGraph-Fin 是唯一同時具備 node/edge scale、edge type、edge timestamp 與官方
split 的資料集，也是 Methodology 全篇的主要實驗背景，因此整條 pipeline 的
正確性以此資料集為準。

EDA 事實 (basic_eda_report.md)::

    x               (3700550, 17)   float64
    y               (3700550,)      int64，值域 {0,1,2,3}
    edge_index      (4300999, 2)    int64
    edge_type       (4300999,)      int64
    edge_timestamp  (4300999,)      int64
    train/valid/test_mask           **索引陣列** (非布林遮罩)
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..canonical.constants import (
    DTYPE_EDGE_ENDPOINT,
    DTYPE_EDGE_TIME,
    DTYPE_EDGE_TYPE,
    DTYPE_FEATURE,
    LABEL_BENIGN,
    LABEL_EXCLUDED,
    LABEL_FRAUD,
    TEMPORAL_NATIVE,
    review,
)
from ..canonical.schema import KIND_CONTINUOUS, CanonicalGraph
from .base import BaseAdapter, remap_multiclass_label

#: 不再有硬編碼切分點。切點由 preprocessing/cutpoints.py 依資料導出，
#: 比例則由 configs/dgraphfin.yaml 指定（DGraph 原論文為 random 70/15/15）。
DEFAULT_CUT_POINTS = None

#: 已裁決：x 矩陣中的 -1 是缺失值哨兵，不是類別編碼。
MISSING_SENTINEL: float = -1.0

#: Regulation §7 / Methodology Definition 1：只有 {0,1} 可監督，{2,3} 留在 topology
LABEL_MAP: Dict[int, int] = {0: LABEL_BENIGN, 1: LABEL_FRAUD}
BACKGROUND_CLASSES = (2, 3)


class DGraphFinAdapter(BaseAdapter):

    name = "dgraphfin"
    version = "1.0"
    source = "DGraph (NeurIPS 2022 Datasets & Benchmarks)"
    default_files = {"npz": "dgraphfin.npz"}

    def __init__(self, raw_root: str, **options: Any) -> None:
        super().__init__(raw_root, **options)
        # 已裁決：-1 為缺失值哨兵，一律轉為 NaN。
        # 下游由 FeatureCanonicalizer 以 train-fitted 標準化處理，
        # graph layer 再以 0（＝標準化後的訓練集平均）填補，見 docs/論文債.md 第 1 節。
        self.missing_sentinel = options.get("missing_sentinel", MISSING_SENTINEL)

    def build(self) -> CanonicalGraph:
        path = self.resolve(self.default_files["npz"])
        self.register_checksum(path)

        with np.load(path, allow_pickle=True) as z:
            x = z["x"]
            y = z["y"]
            edge_index = z["edge_index"]
            edge_type = z["edge_type"] if "edge_type" in z.files else None
            edge_time = z["edge_timestamp"] if "edge_timestamp" in z.files else None
            official = {}
            for key in ("train_mask", "valid_mask", "test_mask"):
                if key in z.files:
                    official[key.replace("_mask", "")] = np.asarray(z[key], dtype=np.int64)

        num_nodes = int(x.shape[0])
        features = np.ascontiguousarray(x, dtype=DTYPE_FEATURE)

        # --- 標籤 ---------------------------------------------------------
        label_raw = np.asarray(y, dtype=np.int64)
        label = remap_multiclass_label(label_raw, LABEL_MAP)
        n_background = int(np.isin(label_raw, BACKGROUND_CLASSES).sum())
        self.note(
            f"{n_background} 個 background/unsupervised 節點 (y in {BACKGROUND_CLASSES}) "
            f"標記為 {LABEL_EXCLUDED}：不進 supervised loss，但完整保留於 topology "
            f"(Methodology Definition 1 的半監督導管)。"
        )

        # --- 邊 -----------------------------------------------------------
        src = np.ascontiguousarray(edge_index[:, 0], dtype=DTYPE_EDGE_ENDPOINT)
        dst = np.ascontiguousarray(edge_index[:, 1], dtype=DTYPE_EDGE_ENDPOINT)
        etype = (np.ascontiguousarray(edge_type, dtype=DTYPE_EDGE_TYPE)
                 if edge_type is not None else None)
        etime = (np.ascontiguousarray(edge_time, dtype=DTYPE_EDGE_TIME)
                 if edge_time is not None else None)

        relation_names = ([f"edge_type_{int(t)}" for t in np.unique(etype)]
                          if etype is not None else ["contact"])
        if etype is not None:
            # relation id 需為 0..R-1 的連續整數，才能與 relation_names 對齊
            uniq, etype_compact = np.unique(etype, return_inverse=True)
            etype = etype_compact.astype(DTYPE_EDGE_TYPE, copy=False)
            self.note(f"原始 edge_type 值 {uniq.tolist()} 已壓縮為 relation id 0..{len(uniq)-1}。")

        # --- 缺失值診斷 (不改值，只報告) ------------------------------------
        missing_report: Dict[str, Any] = {"sentinel": self.missing_sentinel}
        if self.missing_sentinel is not None:
            mask = features == self.missing_sentinel
            features = np.where(mask, np.nan, features).astype(DTYPE_FEATURE, copy=False)
            missing_report["converted_to_nan"] = int(mask.sum())
            missing_report["missing_rate"] = float(mask.mean())
            missing_report["missing_rate_by_column"] = [float(v) for v in mask.mean(axis=0)]
            self.note(f"{int(mask.sum())} 個等於 {self.missing_sentinel} 的特徵值已轉為 NaN "
                      f"（缺失率 {mask.mean():.2%}）。已裁決 -1 為缺失值哨兵。")
        else:
            probe = float(np.mean(features == -1.0))
            missing_report["fraction_equal_minus_one"] = probe
            self.note(f"missing_sentinel 已被顯式停用；特徵中 {probe:.2%} 的 -1 "
                      f"將被視為有效數值。這偏離了已確認的資料語義，請確認是刻意為之。")

        G = CanonicalGraph(
            dataset_name=self.name,
            version=self.version,
            source=self.source,
            num_nodes=num_nodes,
            original_node_id=np.arange(num_nodes, dtype=np.int64),
            features=features,
            feature_names=[f"x{i}" for i in range(features.shape[1])],
            feature_kinds=[KIND_CONTINUOUS] * features.shape[1],
            label=label,
            label_raw=label_raw,
            label_mapping={"0": LABEL_BENIGN, "1": LABEL_FRAUD,
                           "2": LABEL_EXCLUDED, "3": LABEL_EXCLUDED},
            edge_src=src,
            edge_dst=dst,
            edge_type=etype,
            edge_time=etime,
            relation_names=relation_names,
            relation_is_union_view=[False] * len(relation_names),
            is_directed=True,          # u 將 v 登記為緊急聯絡人：本質有向且不對稱
            stored_both_directions=False,
            temporal_capability=TEMPORAL_NATIVE,
            node_time=None,            # 時間掛在邊上，birth time 由 Eq.(2) 導出
            extra={
                "official_split_indices": official,
                "default_cut_points": DEFAULT_CUT_POINTS,
                "paper_split": {"protocol": "random", "ratios": [0.70, 0.15, 0.15],
                                "source": "DGraph 原論文：nodes randomly divided 70/15/15"},
                "missing_value_probe": missing_report,
                "background_classes": list(BACKGROUND_CLASSES),
            },
        )
        self.note("節點 id 原生即為 0..N-1，canonicalization 為恆等映射。")
        return self.finalize(G)
