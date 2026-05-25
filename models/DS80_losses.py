"""
DS80_losses.py — 基礎損失函數家族（grad/hess 介面）
======================================================
給 LightGBM fobj 用的損失函數，全部回傳 (g, h) tuple。

設計動機：
  不同實驗組合需要切換不同基礎損失（Focal vs Weighted BCE）；
  做成可注入物件方便在 ablation 時切換。
"""

from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np


class BaseLoss(ABC):
    """損失函數抽象基類。"""

    @abstractmethod
    def grad_hess(
        self,
        preds: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        (g, h): both np.ndarray float32, shape = preds.shape
        """
        ...

    def name(self) -> str:
        return self.__class__.__name__


class WeightedBinaryCrossEntropy(BaseLoss):
    """
    加權 Binary Cross-Entropy。
    與 LightGBM 內建 binary + scale_pos_weight 等效，但走 fobj 介面，
    這樣可以跟 DSL 拓樸梯度疊加。
    """

    def __init__(self, pos_weight: float = 78.0) -> None:
        self.pos_weight = float(pos_weight)

    def grad_hess(self, preds, labels):
        p = 1.0 / (1.0 + np.exp(-preds.astype(np.float64)))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        y = labels.astype(np.float64)
        w = np.where(y == 1, self.pos_weight, 1.0)
        g = w * (p - y)
        h = np.maximum(w * p * (1.0 - p), 1e-6)
        return g.astype(np.float32), h.astype(np.float32)

    def name(self):
        return f"WeightedBCE(pos_weight={self.pos_weight:g})"


class FocalLoss(BaseLoss):
    """
    二元 Focal Loss。
    FL(p) = -(1-p)^γ · [y log p + (1-y) log(1-p)]

    注意：實務上對 GBDT 樹模型不一定比 WeightedBCE 好，
    保留供 ablation 對照（M0/M2 之前的 stage 3.5 配置）。
    """

    def __init__(self, gamma: float = 2.0) -> None:
        self.gamma = float(gamma)

    def grad_hess(self, preds, labels):
        p = np.clip(1.0 / (1.0 + np.exp(-preds.astype(np.float64))), 1e-7, 1 - 1e-7)
        y = labels.astype(np.float64)
        gamma = self.gamma

        ce_grad = p - y
        focal_w = np.where(y == 1, (1.0 - p) ** gamma, p ** gamma)
        correction = np.where(
            y == 1,
            -gamma * (1.0 - p) ** (gamma - 1) * p * np.log(p + 1e-10),
            -gamma * p ** (gamma - 1) * (1.0 - p) * np.log(1.0 - p + 1e-10),
        )
        g = focal_w * ce_grad + correction * (p - y)
        h = np.maximum(focal_w * p * (1.0 - p), 1e-6)
        return g.astype(np.float32), h.astype(np.float32)

    def name(self):
        return f"FocalLoss(gamma={self.gamma:g})"
