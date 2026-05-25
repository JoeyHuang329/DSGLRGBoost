"""
DS90_trainer_baseline.py — Pure LightGBM Baseline Trainer (M0)
================================================================
無任何自定義 objective，使用 LightGBM 內建 binary + scale_pos_weight。
作為 DSL 方法的對照組。
"""

from typing import Optional, Dict, Any, Tuple
import numpy as np
import lightgbm as lgb


_DEFAULT_PARAMS: Dict[str, Any] = {
    'objective':         'binary',
    'metric':            'average_precision',
    'scale_pos_weight':  78,
    'num_leaves':        255,
    'max_depth':         -1,
    'min_child_samples': 100,
    'learning_rate':     0.05,
    'feature_fraction':  0.8,
    'bagging_fraction':  0.8,
    'bagging_freq':      5,
    'lambda_l1':         0.1,
    'lambda_l2':         1.0,
    'verbose':           -1,
    'seed':              42,
    'n_jobs':            -1,
}


class BaselineLightGBMTrainer:
    """
    Pure LightGBM baseline 訓練器（不接 fobj）。

    Parameters
    ----------
    params               : LightGBM 超參，若 None 用 _DEFAULT_PARAMS
    num_boost_round      : 最大訓練輪數
    early_stopping_rounds: 早停輪數
    log_period           : log_evaluation period
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        num_boost_round: int = 800,
        early_stopping_rounds: int = 50,
        log_period: int = 100,
    ) -> None:
        self.params = dict(_DEFAULT_PARAMS)
        if params:
            self.params.update(params)
        self.num_boost_round       = int(num_boost_round)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.log_period            = int(log_period)
        self.model: Optional[lgb.Booster] = None

    def train(
        self,
        X_train, y_train,
        X_val,   y_val,
    ) -> lgb.Booster:
        print(f"\n─── Pure LightGBM Baseline ───")
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data   = lgb.Dataset(X_val,   label=y_val, reference=train_data)
        self.model = lgb.train(
            self.params, train_data,
            num_boost_round=self.num_boost_round,
            valid_sets=[val_data],
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(self.log_period),
            ],
        )
        return self.model

    def predict_proba(self, X) -> np.ndarray:
        """直接回傳機率（baseline 走內建 binary objective，output 已是機率）。"""
        if self.model is None:
            raise RuntimeError("尚未呼叫 train()")
        return self.model.predict(X)

    @property
    def best_iteration(self) -> int:
        if self.model is None:
            raise RuntimeError("尚未呼叫 train()")
        return self.model.best_iteration
