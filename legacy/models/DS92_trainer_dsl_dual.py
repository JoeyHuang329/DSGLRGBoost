"""
DS92_trainer_dsl_dual.py — Dual-Channel DSL Trainer (M3)
==========================================================
就是 DSLTrainer 的 thin wrapper，明確表示需要 DualChannelDSLObjective。
保留為獨立檔案是為了論文敘事清晰 + 將來可以加 dual-specific 行為。
"""

from typing import Optional, Dict, Any

from models.DS83_objective_dual import DualChannelDSLObjective
from models.DS91_trainer_dsl import DSLTrainer


class DSLDualTrainer(DSLTrainer):
    """
    Dual-Channel DSL Trainer。
    與 DSLTrainer 介面一致，但建構子強制要求 DualChannelDSLObjective。
    """

    def __init__(
        self,
        objective: DualChannelDSLObjective,
        params: Optional[Dict[str, Any]] = None,
        num_boost_round: int = 800,
        early_stopping_rounds: int = 50,
        log_period: int = 50,
        label: str = "DSL-Dual",
    ) -> None:
        if not isinstance(objective, DualChannelDSLObjective):
            raise TypeError("DSLDualTrainer 需要 DualChannelDSLObjective")
        super().__init__(
            objective=objective,
            params=params,
            num_boost_round=num_boost_round,
            early_stopping_rounds=early_stopping_rounds,
            log_period=log_period,
            label=label,
        )
