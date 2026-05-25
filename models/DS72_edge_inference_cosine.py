"""
DS72_edge_inference_cosine.py — Cosine + Dynamic τ 邊符號推斷
==============================================================
三層融合的負邊推斷（防時間洩漏）：

  Layer 1  對每條邊 (i,j) 算 cosine(x_i, x_j)
  Layer 2  動態 τ = sim 的下 p 百分位；w_sim = tanh(α · (sim - τ))
  Layer 3  已知 label 跨類別 → 強制 neg_value；同類別 → 強制 pos_value

論文中對應：M3+（feature-inferred negative edges）。

注意：raw_features 應使用「邊結構的上游」特徵，
而不是 build_neighbor_features 後的擴增版（會形成迴圈）。
"""

import numpy as np
from typing import Dict, Any, Optional

from models.DS70_edge_inference_base import BaseEdgeInferrer


class FeatureCosineInferrer(BaseEdgeInferrer):
    """
    Cosine similarity + 動態百分位 τ + label 覆寫的邊符號推斷。
    """

    def __init__(
        self,
        edge_rows: np.ndarray,
        edge_cols: np.ndarray,
        raw_features: np.ndarray,
        labels: Optional[np.ndarray] = None,
        node_birth_times: Optional[np.ndarray] = None,
        train_end: Optional[int] = None,
        tau_percentile: float = 20.0,
        alpha: float = 4.0,
        label_neg_value: float = -1.0,
        label_pos_value: float = +1.0,
    ) -> None:
        self.rows = np.asarray(edge_rows, dtype=np.int64)
        self.cols = np.asarray(edge_cols, dtype=np.int64)

        feats = np.asarray(raw_features, dtype=np.float32)
        if feats.ndim != 2:
            raise ValueError(f"raw_features 應為 2D，得到 shape={feats.shape}")
        self.feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        self.labels    = np.asarray(labels) if labels is not None else None
        self.times     = np.asarray(node_birth_times) if node_birth_times is not None else None
        self.train_end = int(train_end) if train_end is not None else None

        self.tau_percentile  = float(tau_percentile)
        self.alpha           = float(alpha)
        self.label_neg_value = float(label_neg_value)
        self.label_pos_value = float(label_pos_value)

        self._cached: Dict[str, Any] = {}

    def _enable_label_override(self) -> bool:
        return (
            self.labels is not None
            and self.times is not None
            and self.train_end is not None
        )

    def infer(self) -> np.ndarray:
        # Layer 1: cosine similarity
        norms = np.linalg.norm(self.feats, axis=1) + 1e-8
        feats_normed = self.feats / norms[:, None]
        sim = np.einsum('ij,ij->i', feats_normed[self.rows], feats_normed[self.cols])

        # Layer 2: 動態 τ + tanh
        tau = float(np.percentile(sim, self.tau_percentile))
        w_sim = np.tanh(self.alpha * (sim - tau)).astype(np.float32)

        # Layer 3: label 覆寫（若有提供）
        weights = w_sim.copy()
        n_label_neg = n_label_pos = 0
        if self._enable_label_override():
            src_safe = self.times[self.rows] <= self.train_end
            dst_safe = self.times[self.cols] <= self.train_end
            both_safe = src_safe & dst_safe

            src_lab = np.isin(self.labels[self.rows], [0, 1])
            dst_lab = np.isin(self.labels[self.cols], [0, 1])
            both_labeled = src_lab & dst_lab

            eligible = both_safe & both_labeled
            cross = eligible & (self.labels[self.rows] != self.labels[self.cols])
            same  = eligible & (self.labels[self.rows] == self.labels[self.cols])

            weights[cross] = self.label_neg_value
            weights[same]  = self.label_pos_value
            n_label_neg = int(cross.sum())
            n_label_pos = int(same.sum())

        # 緩存統計供 report
        self._cached = {
            "tau": tau,
            "sim_min":  float(sim.min()),
            "sim_p25":  float(np.percentile(sim, 25)),
            "sim_p50":  float(np.percentile(sim, 50)),
            "sim_p75":  float(np.percentile(sim, 75)),
            "sim_max":  float(sim.max()),
            "n_layer2_neg": int((w_sim < 0).sum()),
            "n_label_neg":  n_label_neg,
            "n_label_pos":  n_label_pos,
        }
        return weights

    def report(self, weights: np.ndarray) -> Dict[str, Any]:
        n_edges = len(weights)
        n_neg   = int((weights < 0).sum())
        info = {
            "n_edges":           n_edges,
            "tau_percentile":    self.tau_percentile,
            "tau_value":         self._cached.get("tau"),
            "alpha":             self.alpha,
            **self._cached,
            "n_negative_final":  n_neg,
            "neg_ratio":         float(n_neg / n_edges),
            "min_weight":        float(weights.min()),
            "mean_weight":       float(weights.mean()),
            "max_weight":        float(weights.max()),
        }
        return info
