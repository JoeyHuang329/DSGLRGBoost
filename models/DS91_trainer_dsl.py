"""
DS91_trainer_dsl.py — Single-Channel DSL Trainer (M2)
=======================================================
搭配 SingleChannelDSLObjective，預期是 sparse signed graph 配置。
"""

from typing import Optional, Dict, Any
import numpy as np
import lightgbm as lgb

from models.DS81_objective_base import BaseDSLObjective
from utils.DS51_evaluation import pr_auc_eval, sigmoid


_DSL_PARAMS: Dict[str, Any] = {
    'metric':            'None',
    'verbose':           -1,
    'seed':              42,
    'num_leaves':        255,
    'max_depth':         -1,
    'min_child_samples': 100,
    'learning_rate':     0.05,
    'feature_fraction':  0.8,
    'bagging_fraction':  0.8,
    'bagging_freq':      5,
    'lambda_l1':         0.1,
    'lambda_l2':         1.0,
    'n_jobs':            -1,
}


class DSLTrainer:
    """
    通用 DSL Trainer：接收任何 BaseDSLObjective 子類。

    使用 fobj 路線，所以 predict() 輸出是 logit，需手動 sigmoid。
    """

    def __init__(
        self,
        objective: BaseDSLObjective,
        params: Optional[Dict[str, Any]] = None,
        num_boost_round: int = 800,
        early_stopping_rounds: int = 50,
        log_period: int = 50,
        label: str = "DSL",
    ) -> None:
        self.objective = objective
        self.params = dict(_DSL_PARAMS)
        if params:
            self.params.update(params)
        self.params['objective'] = objective  # 注入 fobj
        self.num_boost_round       = int(num_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.log_period            = int(log_period)
        self.label                 = label
        self.model: Optional[lgb.Booster] = None

    def train(self, X_train, y_train, X_val, y_val) -> lgb.Booster:
        print(f"\n─── LightGBM + DSL [{self.label}] ───")
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data   = lgb.Dataset(X_val,   label=y_val, reference=train_data)
        self.model = lgb.train(
            self.params, train_data,
            num_boost_round=self.num_boost_round,
            valid_sets=[val_data],
            feval=pr_auc_eval,
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(self.log_period),
            ],
        )
        return self.model

    def predict_proba(self, X) -> np.ndarray:
        """fobj 路線下 predict 是 logit，需 sigmoid。"""
        if self.model is None:
            raise RuntimeError("尚未呼叫 train()")
        return sigmoid(self.model.predict(X))

    @property
    def best_iteration(self) -> int:
        if self.model is None:
            raise RuntimeError("尚未呼叫 train()")
        return self.model.best_iteration
