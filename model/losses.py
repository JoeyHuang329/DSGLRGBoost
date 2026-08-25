"""
model/losses.py
===============
可注入的基礎損失家族。

**為什麼要有這個檔案**

Phase 4.5 證實了一件事：DGraph-Fin OOT 上「沒有圖就學不起來」不是資料的性質，
而是 focal loss 的二階項在極不平衡下為負、被地板壓成 `ΣH = N·ε_h = 7.60`，
低於 `2·min_child_weight = 10`，於是每棵樹退化為單一葉子。

α 加權交叉熵沒有這個問題，而且是**結構上**沒有：

$$h_{\text{WBCE}} = w_i\, p_i(1-p_i) > 0 \quad \text{恆成立}$$

在同一個點（`p̄ = 0.0113`、`pos_weight = 78`）實測：

| 損失 | h(y=1) | h(y=0) | ΣH |
|---|---|---|---|
| focal γ=2（地板後） | −3.085e−02 → 1e−5 | 3.229e−06 → 1e−5 | **7.60** |
| WeightedBCE | +8.746e−01 | +1.121e−02 | **15,962.7** |

相差 2,100 倍。**曲率塌陷不是這個方法的性質，是 focal loss 的性質。**
把基礎損失做成可注入物件之後，「用哪個損失」變成一個 ablation 軸，
而不是一個埋在目標函數裡的隱式假設。

`scale_pos_weight` 的自然值是 `(1−p̄)/p̄ = 87.2`；文獻慣用的 78 與它同量級。
本實作預設由訓練集先驗自動推導，避免又一個魔術數字。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np

DTYPE = np.float32


class BaseLoss(ABC):
    """所有基礎損失的介面：給 logit 與標籤，回傳 (g, h)。"""

    #: 二階項是否結構上恆為正。False 時目標函數非凸，Newton 步在負曲率區無定義。
    is_convex: bool = True

    @abstractmethod
    def grad_hess(self, y: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ...

    @abstractmethod
    def loss(self, y: np.ndarray, f: np.ndarray) -> np.ndarray:
        ...

    def name(self) -> str:
        return self.__class__.__name__

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name(), "is_convex": self.is_convex}


# ==========================================================================
class WeightedBCE(BaseLoss):
    """
    α 平衡（以 `pos_weight` 表達）的二元交叉熵。

        g = w_i (p - y),      h = w_i p(1-p)

    `h > 0` 恆成立，因此 Newton 步永遠有定義，`ε_h` 退回它原本該有的角色
    —— 純粹的除零防護，而不是決定分母量級的那個量。

    `pos_weight = None` 時由訓練先驗推導 `(1 − p̄) / p̄`，
    這是使正負兩類的總梯度質量相等的值。
    """

    is_convex = True

    def __init__(self, pos_weight: Optional[float] = None,
                 prior: Optional[float] = None,
                 clip_eps: float = 1e-6, hessian_floor: float = 1e-6) -> None:
        if pos_weight is None:
            if prior is None or not (0 < prior < 1):
                raise ValueError("pos_weight 為 None 時必須提供合法的 prior。")
            pos_weight = (1.0 - prior) / prior
        self.pos_weight = float(pos_weight)
        self.clip_eps = float(clip_eps)
        self.hessian_floor = float(hessian_floor)
        self.derived_from_prior = prior is not None

    def _p(self, f: np.ndarray) -> np.ndarray:
        return np.clip(1.0 / (1.0 + np.exp(-np.asarray(f, dtype=np.float64))),
                       self.clip_eps, 1.0 - self.clip_eps)

    def grad_hess(self, y: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p = self._p(f)
        y = np.asarray(y, dtype=np.float64)
        w = np.where(y > 0.5, self.pos_weight, 1.0)
        g = w * (p - y)
        h = np.maximum(w * p * (1.0 - p), self.hessian_floor)
        return g, h

    def loss(self, y: np.ndarray, f: np.ndarray) -> np.ndarray:
        p = self._p(f)
        y = np.asarray(y, dtype=np.float64)
        w = np.where(y > 0.5, self.pos_weight, 1.0)
        return -w * (y * np.log(p) + (1 - y) * np.log(1 - p))

    def name(self) -> str:
        return f"WeightedBCE(pos_weight={self.pos_weight:g})"

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.update({"pos_weight": self.pos_weight,
                  "derived_from_prior": self.derived_from_prior,
                  "note": "h = w·p(1−p) > 0 恆成立，不存在曲率塌陷。"})
        return d


# ==========================================================================
class FocalLoss(BaseLoss):
    """
    α 平衡 focal loss。**非凸**：對難正例的二階項為負。

    保留三種二階項處置（與 `model/objective.py` 的 `hessian_mode` 對應），
    但預設改為 `focal_curvature`：以同權重 logloss 的曲率 `w·p(1−p)` 為下界，
    在 `h > 0` 處退化為真實 Newton，在 `h < 0` 處給出正的、與樣本難度相稱的曲率。

    `hessian_mode = "floor"` 保留下來，**只為了重現 Phase 4.5 的失效模式**，
    不應作為任何正式結果的設定。
    """

    is_convex = False

    def __init__(self, gamma: float = 2.0, alpha: float = 0.75,
                 clip_eps: float = 1e-6, hessian_floor: float = 1e-5,
                 hessian_mode: str = "focal_curvature") -> None:
        if hessian_mode not in ("floor", "focal_curvature", "abs"):
            raise ValueError(f"未知的 hessian_mode: {hessian_mode}")
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.clip_eps = float(clip_eps)
        self.hessian_floor = float(hessian_floor)
        self.hessian_mode = hessian_mode

    def grad_hess(self, y: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        from .objective import focal_grad_hess
        g, h_raw = focal_grad_hess(y, f, self.gamma, self.alpha, self.clip_eps)
        p = np.clip(1.0 / (1.0 + np.exp(-np.asarray(f, dtype=np.float64))),
                    self.clip_eps, 1.0 - self.clip_eps)
        yv = np.asarray(y, dtype=np.float64)
        if self.hessian_mode == "abs":
            h = np.abs(h_raw)
        elif self.hessian_mode == "focal_curvature":
            w = np.where(yv > 0.5, self.alpha * (1 - p) ** self.gamma,
                         (1 - self.alpha) * p ** self.gamma)
            h = np.maximum(h_raw, w * p * (1 - p))
        else:
            h = h_raw
        return g, np.maximum(h, self.hessian_floor)

    def loss(self, y: np.ndarray, f: np.ndarray) -> np.ndarray:
        from .objective import focal_loss
        return focal_loss(y, f, self.gamma, self.alpha, self.clip_eps)

    def name(self) -> str:
        return f"Focal(γ={self.gamma:g},α={self.alpha:g},h={self.hessian_mode})"

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.update({"gamma": self.gamma, "alpha": self.alpha,
                  "hessian_mode": self.hessian_mode,
                  "warning": ("hessian_mode='floor' 會在極不平衡資料上造成"
                              "ΣH = N·ε_h 的曲率塌陷，僅供重現失效模式。")})
        return d


# ==========================================================================
LOSS_REGISTRY = {"weighted_bce": WeightedBCE, "focal": FocalLoss}


def make_loss(name: str, prior: Optional[float] = None,
              **kwargs: Any) -> BaseLoss:
    if name == "weighted_bce":
        return WeightedBCE(pos_weight=kwargs.get("pos_weight"), prior=prior,
                           clip_eps=kwargs.get("clip_eps", 1e-6),
                           hessian_floor=kwargs.get("hessian_floor", 1e-6))
    if name == "focal":
        return FocalLoss(gamma=kwargs.get("gamma", 2.0),
                         alpha=kwargs.get("alpha", 0.75),
                         clip_eps=kwargs.get("clip_eps", 1e-6),
                         hessian_floor=kwargs.get("hessian_floor", 1e-5),
                         hessian_mode=kwargs.get("hessian_mode", "focal_curvature"))
    raise KeyError(f"未知的損失 '{name}'；可用：{list(LOSS_REGISTRY)}")


def curvature_at_prior(loss: BaseLoss, prior: float, n: int) -> Dict[str, Any]:
    """
    在初始點 `f = logit(prior)` 上預估 ΣH，用於**訓練開始前**就判斷
    會不會落進曲率塌陷。這是 Phase 4.5 的教訓變成一道事前閘門。
    """
    f = np.log(prior / (1 - prior))
    n_pos = int(round(n * prior))
    n_neg = n - n_pos
    y = np.concatenate([np.ones(1), np.zeros(1)])
    fv = np.full(2, f)
    _, h = loss.grad_hess(y, fv)
    total = n_pos * float(h[0]) + n_neg * float(h[1])
    return {"loss": loss.name(), "prior": prior, "n": n,
            "h_pos": float(h[0]), "h_neg": float(h[1]),
            "sum_H_at_init": total,
            "note": ("ΣH < 2·min_child_weight 時任何分裂都不合法，"
                     "樹退化為單一葉子、ROC-AUC 恆為 0.5。")}
