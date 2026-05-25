"""
DS71_edge_inference_label.py — 純 Label-based 邊符號推斷
==========================================================
用已知 label 判定跨類別邊為負（推斥）、同類別為正（吸引）。
只在防時間洩漏條件下使用 label：兩端節點都必須在 train_end 之前出生。

論文中對應的 baseline：M1 / M2（sparse signed DSL）。
"""

import numpy as np
from typing import Dict, Any

from models.DS70_edge_inference_base import BaseEdgeInferrer


class LabelBasedInferrer(BaseEdgeInferrer):
    """
    純 label-based 邊推斷。

    Parameters
    ----------
    edge_rows, edge_cols : 邊索引
    labels               : 全圖節點 label（0/1，或 -1/其他表 unlabeled）
    node_birth_times     : 節點出生時間
    train_end            : 訓練期截止 timestamp，用於時間防洩漏
    pos_value            : 同類別 / 預設邊權重
    neg_value            : 跨類別邊權重
    default_value        : 不滿足 label 條件邊的權重（通常設 pos_value 或 0）
    """

    def __init__(
        self,
        edge_rows: np.ndarray,
        edge_cols: np.ndarray,
        labels: np.ndarray,
        node_birth_times: np.ndarray,
        train_end: int,
        pos_value: float = +1.0,
        neg_value: float = -1.0,
        default_value: float = +1.0,
    ) -> None:
        self.rows  = np.asarray(edge_rows, dtype=np.int64)
        self.cols  = np.asarray(edge_cols, dtype=np.int64)
        self.labels = np.asarray(labels)
        self.times  = np.asarray(node_birth_times)
        self.train_end = int(train_end)
        self.pos_value = float(pos_value)
        self.neg_value = float(neg_value)
        self.default_value = float(default_value)

    def infer(self) -> np.ndarray:
        n_edges = len(self.rows)
        weights = np.full(n_edges, self.default_value, dtype=np.float32)

        # 時間防洩漏：兩端都在 train_end 之前
        src_safe = self.times[self.rows] <= self.train_end
        dst_safe = self.times[self.cols] <= self.train_end
        both_safe = src_safe & dst_safe

        # 兩端都有合法 label
        src_lab = np.isin(self.labels[self.rows], [0, 1])
        dst_lab = np.isin(self.labels[self.cols], [0, 1])
        both_labeled = src_lab & dst_lab

        eligible = both_safe & both_labeled
        cross    = self.labels[self.rows] != self.labels[self.cols]
        same     = self.labels[self.rows] == self.labels[self.cols]

        weights[eligible & cross] = self.neg_value
        weights[eligible & same]  = self.pos_value

        # 暫存供 report() 用
        self._eligible      = eligible
        self._cross_mask    = eligible & cross
        self._same_mask     = eligible & same
        return weights

    def report(self, weights: np.ndarray) -> Dict[str, Any]:
        n_edges = len(weights)
        return {
            "n_edges":        n_edges,
            "n_eligible":     int(self._eligible.sum()),
            "n_label_neg":    int(self._cross_mask.sum()),
            "n_label_pos":    int(self._same_mask.sum()),
            "n_default":      int((~self._eligible).sum()),
            "neg_ratio":      float((weights < 0).mean()),
            "min_weight":     float(weights.min()),
            "max_weight":     float(weights.max()),
            "mean_weight":    float(weights.mean()),
        }
