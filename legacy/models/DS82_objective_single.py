"""
DS82_objective_single.py — 單通道 DSL Objective
================================================
搭配 SingleChannelEngine 使用，接單一 λ schedule。
"""

from typing import Tuple, Callable
import numpy as np

from models.DS61_engine_single import SingleChannelEngine
from models.DS80_losses import BaseLoss
from models.DS81_objective_base import BaseDSLObjective


class SingleChannelDSLObjective(BaseDSLObjective):
    """
    單通道 DSL Objective。
    每輪呼叫 engine.compute_topological_gradients(f, lambda_reg=λ(t))。
    """

    def __init__(
        self,
        engine: SingleChannelEngine,
        train_node_indices: np.ndarray,
        base_loss: BaseLoss,
        lambda_schedule: Callable[[int], float],
        ema_alpha_schedule: Callable[[int], float],
    ) -> None:
        if not isinstance(engine, SingleChannelEngine):
            raise TypeError("SingleChannelDSLObjective 需要 SingleChannelEngine")
        super().__init__(engine, train_node_indices, base_loss, ema_alpha_schedule)
        self.lambda_schedule = lambda_schedule

    def _topo_gradients(self, f_lagged: np.ndarray, t: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.engine.compute_topological_gradients(
            f_lagged, lambda_reg=self.lambda_schedule(t)
        )
