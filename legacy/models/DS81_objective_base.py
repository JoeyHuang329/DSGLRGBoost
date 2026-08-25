"""
DS81_objective_base.py — LightGBM DSL Objective 抽象基類
==========================================================
Template Method 模式：把每輪 fobj 的共用流程放在 base，
子類只要實作「拓樸梯度怎麼算」的差異部分。

共用流程（base 的 __call__）：
  1. base_loss.grad_hess(preds, labels) → (g_base, h_base)
  2. 更新全圖 EMA 預測快取（從 train 子集 → 全圖）
  3. 呼叫子類的 _topo_gradients(f_lagged, t) → (g_topo, h_topo) 全圖
  4. 抽取 train 子集 → 疊加 base + topo → 回傳
"""

from abc import ABC, abstractmethod
from typing import Tuple, Callable
import numpy as np

from models.DS60_engine_base import BaseLaplacianEngine
from models.DS80_losses import BaseLoss


class BaseDSLObjective(ABC):
    """
    LightGBM fobj 包裝器抽象基類。

    Parameters
    ----------
    engine             : Laplacian 引擎（決定拓樸梯度怎麼算）
    train_node_indices : 訓練節點在全圖中的全域索引
    base_loss          : 基礎損失（WeightedBCE / FocalLoss）
    ema_alpha_schedule : EMA α 排程，t -> α
    """

    def __init__(
        self,
        engine: BaseLaplacianEngine,
        train_node_indices: np.ndarray,
        base_loss: BaseLoss,
        ema_alpha_schedule: Callable[[int], float],
    ) -> None:
        self.engine             = engine
        self.train_idx          = np.asarray(train_node_indices, dtype=np.int64)
        self.base_loss          = base_loss
        self.ema_alpha_schedule = ema_alpha_schedule
        self._round             = 0
        self._full_preds_cache  = np.zeros(engine.num_nodes, dtype=np.float32)

    @abstractmethod
    def _topo_gradients(
        self,
        f_lagged: np.ndarray,
        t: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        子類負責呼叫 engine.compute_topological_gradients(...)
        並傳入正確的 λ schedule 值。回傳全圖 (g, h)。
        """
        ...

    def __call__(self, preds, train_data):
        """LightGBM 每輪呼叫一次（fobj 介面）。"""
        labels = train_data.get_label()
        t = self._round
        self._round += 1

        # 1) base loss
        g_base, h_base = self.base_loss.grad_hess(preds, labels)

        # 2) 更新全圖快取
        self._full_preds_cache[self.train_idx] = preds.astype(np.float32)
        alpha = self.ema_alpha_schedule(t)
        f_lagged = self.engine.update_ema_cache(self._full_preds_cache, alpha)

        # 3) 子類專屬：拓樸梯度
        g_topo_full, h_topo_full = self._topo_gradients(f_lagged, t)

        # 4) 抽 train 子集 → 疊加
        g_topo = g_topo_full[self.train_idx]
        h_topo = h_topo_full[self.train_idx]

        return (
            (g_base + g_topo).astype(np.float32),
            (h_base + h_topo).astype(np.float32),
        )

    def reset(self) -> None:
        """跨 fold / 重訓前清空狀態。"""
        self._round = 0
        self._full_preds_cache.fill(0)
        self.engine.reset_ema_cache()
