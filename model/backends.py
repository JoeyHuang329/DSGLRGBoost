"""
model/backends.py
=================
Booster 後端的抽象層。

存在的理由有三個，每一個單獨都不足以，合起來足夠：

1. **XGBoost 不一定裝得起來。** 自我測試必須能在任何機器上跑完訓練迴圈的邏輯
   （EMA 快取、增量刷新、課程排程），而那些邏輯與樹的實作無關。
   `StumpBackend` 是一個純 numpy 的深度 1 樹，只用於測試。
2. **dual-channel 變體要用 LightGBM 骨幹**（方法文件 §V-D）。介面先留好，
   到時候只是多一個檔案，不是改訓練迴圈。
3. **未來的 GNN baseline 要走同一條評估路徑。** 它們不是 booster，
   但共用「產生 N 維 margin → 交給 metrics」這個介面，
   因此在 `baselines/` 留了註冊表。

介面契約
--------
    fit_one_round(X_train, grad, hess) -> None      長一棵樹
    predict_margin(X_all, last_only=False) -> ndarray(N,)
        last_only=True 時只回傳**最新一棵樹**的貢獻（不含 base_score）

`last_only` 就是增量刷新的介面：它把 Θ(N T² D / 2) 降為 Θ(N T D)。
後端若無法提供，必須誠實地回報 `supports_incremental = False`，
訓練器會退回全量推論並在報告中標記 —— 而不是靜靜地慢下來。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

import numpy as np

DTYPE = np.float32


class BoosterBackend(Protocol):
    supports_incremental: bool
    num_trees: int

    def fit_one_round(self, X: np.ndarray, grad: np.ndarray, hess: np.ndarray) -> None: ...
    def predict_margin(self, X: np.ndarray, last_only: bool = False) -> np.ndarray: ...


# ==========================================================================
class XGBoostBackend:
    """生產用後端。base_score 設為 μ，即 §IV-E 的初始 logit。"""

    supports_incremental = True

    def __init__(self, params: Dict[str, Any], base_score: float,
                 learning_rate: float) -> None:
        try:
            import xgboost as xgb
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "XGBoostBackend 需要 xgboost：pip install xgboost。"
                "若只是要跑自我測試，請改用 StumpBackend。") from e
        self._xgb = xgb
        self.base_score = float(base_score)
        self.learning_rate = float(learning_rate)
        self.params = dict(params)
        self.params.update({
            "base_score": self.base_score,
            "learning_rate": self.learning_rate,
            # 目標由外部提供；這裡不設 objective，交給 xgb.train 的 obj 參數
            "disable_default_eval_metric": 1,
        })
        self.booster = None
        self.num_trees = 0
        self._dtrain = None
        self._incremental_verified = False

    def _dmatrix(self, X: np.ndarray):
        return self._xgb.DMatrix(np.ascontiguousarray(X, dtype=DTYPE))

    def fit_one_round(self, X: np.ndarray, grad: np.ndarray, hess: np.ndarray) -> None:
        if self._dtrain is None:
            self._dtrain = self._dmatrix(X)
        g = np.ascontiguousarray(grad, dtype=DTYPE)
        h = np.ascontiguousarray(hess, dtype=DTYPE)

        def _obj(preds, dtrain):   # noqa: ANN001
            return g, h

        self.booster = self._xgb.train(
            self.params, self._dtrain, num_boost_round=1,
            xgb_model=self.booster, obj=_obj, verbose_eval=False)
        self.num_trees += 1

    def predict_margin(self, X: np.ndarray, last_only: bool = False) -> np.ndarray:
        if self.booster is None:
            return np.full(X.shape[0], self.base_score, dtype=np.float64)
        d = self._dmatrix(X)
        if not last_only:
            return np.asarray(self.booster.predict(d, output_margin=True),
                              dtype=np.float64)
        t = self.num_trees - 1
        part = np.asarray(
            self.booster.predict(d, output_margin=True, iteration_range=(t, t + 1)),
            dtype=np.float64)
        # iteration_range 的回傳含 base_score，必須扣除才是該樹的貢獻
        return part - self.base_score

    def verify_incremental(self, X: np.ndarray, cumulative: np.ndarray,
                           tol: float = 1e-4) -> Dict[str, Any]:
        """
        增量刷新的自我校準：累積的逐樹貢獻 + base_score 必須等於全量推論。

        XGBoost 各版本對 `iteration_range` 是否含 base_score 的處理曾經變動過，
        因此不假設，直接量測一次。不符就讓訓練器退回全量推論。
        """
        full = self.predict_margin(X, last_only=False)
        err = float(np.max(np.abs(full - cumulative))) if full.size else 0.0
        ok = err <= tol * max(1.0, float(np.max(np.abs(full))) if full.size else 1.0)
        self._incremental_verified = ok
        return {"max_abs_error": err, "passed": bool(ok),
                "note": ("增量刷新與全量推論的差異。不符時訓練器會退回全量推論，"
                         "並在報告中標記 incremental_refresh=False。")}


# ==========================================================================
@dataclass
class _Stump:
    feature: int
    threshold: float
    left: float
    right: float


class StumpBackend:
    """
    純 numpy 的深度 1 Newton 樹，只用於自我測試。

    它不是玩具替身：分裂準則用的就是 XGBoost 的增益公式
    `G²/(H+λ)`，葉值用的就是 Newton 步 `−G/(H+λ)`，
    因此訓練迴圈與目標函數的耦合行為與生產後端一致。
    """

    supports_incremental = True

    def __init__(self, base_score: float, learning_rate: float = 0.1,
                 reg_lambda: float = 1.0, n_thresholds: int = 8,
                 max_features: int = 32, seed: int = 0) -> None:
        self.base_score = float(base_score)
        self.learning_rate = float(learning_rate)
        self.reg_lambda = float(reg_lambda)
        self.n_thresholds = n_thresholds
        self.max_features = max_features
        self.trees: List[_Stump] = []
        self.num_trees = 0
        self.rng = np.random.default_rng(seed)

    def fit_one_round(self, X: np.ndarray, grad: np.ndarray, hess: np.ndarray) -> None:
        g = np.asarray(grad, dtype=np.float64)
        h = np.asarray(hess, dtype=np.float64)
        n, f = X.shape
        cols = (np.arange(f) if f <= self.max_features
                else self.rng.choice(f, size=self.max_features, replace=False))
        best = None
        G, H = g.sum(), h.sum()
        base_gain = G * G / (H + self.reg_lambda)
        for j in cols:
            xj = X[:, j]
            qs = np.quantile(xj, np.linspace(0.1, 0.9, self.n_thresholds))
            for t in np.unique(qs):
                left = xj <= t
                if not left.any() or left.all():
                    continue
                GL, HL = g[left].sum(), h[left].sum()
                GR, HR = G - GL, H - HL
                gain = (GL * GL / (HL + self.reg_lambda)
                        + GR * GR / (HR + self.reg_lambda) - base_gain)
                if best is None or gain > best[0]:
                    best = (gain, int(j), float(t),
                            -GL / (HL + self.reg_lambda),
                            -GR / (HR + self.reg_lambda))
        if best is None:
            leaf = -G / (H + self.reg_lambda)
            best = (0.0, 0, float(np.inf), leaf, leaf)
        _, j, t, wl, wr = best
        self.trees.append(_Stump(j, t, wl * self.learning_rate, wr * self.learning_rate))
        self.num_trees += 1

    def _tree_margin(self, tree: _Stump, X: np.ndarray) -> np.ndarray:
        return np.where(X[:, tree.feature] <= tree.threshold, tree.left, tree.right)

    def predict_margin(self, X: np.ndarray, last_only: bool = False) -> np.ndarray:
        if not self.trees:
            return np.full(X.shape[0], self.base_score, dtype=np.float64)
        if last_only:
            return self._tree_margin(self.trees[-1], X).astype(np.float64)
        out = np.full(X.shape[0], self.base_score, dtype=np.float64)
        for tr in self.trees:
            out += self._tree_margin(tr, X)
        return out

    def verify_incremental(self, X: np.ndarray, cumulative: np.ndarray,
                           tol: float = 1e-6) -> Dict[str, Any]:
        full = self.predict_margin(X, last_only=False)
        err = float(np.max(np.abs(full - cumulative))) if full.size else 0.0
        return {"max_abs_error": err, "passed": bool(err <= tol)}


# ==========================================================================
BACKEND_REGISTRY: Dict[str, Any] = {
    "xgboost": XGBoostBackend,
    "stump": StumpBackend,
    # "lightgbm": LightGBMBackend,   # 預留給 §V-D 的 dual-channel 變體
}


def make_backend(name: str, base_score: float, learning_rate: float,
                 params: Optional[Dict[str, Any]] = None, seed: int = 0):
    if name == "xgboost":
        # seed 必須進 params 才會生效（subsample/colsample 的抽樣由它控制）。
        # 歷史注意：2026-08-25 的 phase45/46 批次跑在本修正之前，--seed 從未
        # 傳入 xgboost，全部等效於 XGBoost 預設 seed=0。
        p = dict(params or {})
        p.setdefault("seed", int(seed))
        return XGBoostBackend(p, base_score, learning_rate)
    if name == "stump":
        return StumpBackend(base_score, learning_rate,
                            reg_lambda=(params or {}).get("reg_lambda", 1.0), seed=seed)
    raise KeyError(f"未知的 backend '{name}'；可用：{list(BACKEND_REGISTRY)}")
