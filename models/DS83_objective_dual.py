"""
DS83_objective_dual.py — 雙通道 DSL Objective
==============================================
搭配 DualChannelEngine 使用，接 λ_pos / λ_neg 兩個 schedule。
"""

from typing import Tuple, Callable
import numpy as np

from models.DS62_engine_dual import DualChannelEngine
from models.DS80_losses import BaseLoss
from models.DS81_objective_base import BaseDSLObjective


class DualChannelDSLObjective(BaseDSLObjective):
    """
    雙通道 DSL Objective。
    每輪同時呼叫正通道 λ_pos(t) 與負通道 λ_neg(t)。
    """

    def __init__(
        self,
        engine: DualChannelEngine,
        train_node_indices: np.ndarray,
        base_loss: BaseLoss,
        lambda_pos_schedule: Callable[[int], float],
        lambda_neg_schedule: Callable[[int], float],
        ema_alpha_schedule: Callable[[int], float],
    ) -> None:
        if not isinstance(engine, DualChannelEngine):
            raise TypeError("DualChannelDSLObjective 需要 DualChannelEngine")
        super().__init__(engine, train_node_indices, base_loss, ema_alpha_schedule)
        self.lambda_pos_schedule = lambda_pos_schedule
        self.lambda_neg_schedule = lambda_neg_schedule

    def _topo_gradients(self, f_lagged: np.ndarray, t: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.engine.compute_topological_gradients(
            f_lagged,
            lambda_pos=self.lambda_pos_schedule(t),
            lambda_neg=self.lambda_neg_schedule(t),
        )
