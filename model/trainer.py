"""
model/trainer.py
================
Phase 4.2 —— 訓練動態（方法文件 §IV-E）。

每輪的執行順序，不可調換
------------------------
    1. 排程更新          λ_t、ρ_t
    2. 在 F_{t−1} 上評估目標    產生 (grad, hess)
    3. 長樹
    4. 全域推論          只推最新一棵樹（增量刷新）
    5. 快取刷新          EMA 就地更新

調換 2 與 5 會讓本輪的梯度用到本輪的樹，等於偷看自己即將產生的輸出；
調換 3 與 4 則會讓推論落後一棵樹，使 EMA 追蹤到錯誤的目標。

三個機制與它們防的事
--------------------
**EMA 快取**：`f^c_0 = μ1`，`ρ_t` 由 0.10 線性升到 0.85（20 輪）後固定。
三次就地操作對預配置緩衝區執行；快取管理器在初始化時記錄陣列身分（`id()`），
每次更新前後都斷言 —— 防的是日後重構把 in-place 換成 rebinding，
那會讓「延遲」變成「複製」，而所有數值仍然合理。

**增量刷新**：`f_t = f_{t−1} + h_t(X_aug)` 只推論最新一棵樹，
把 Θ(N T² D / 2) 降為 Θ(N T D)，約 T/2 倍加速。在 N = 3.7M 上這是主導成本。
後端若無法提供逐樹推論，訓練器退回全量推論並在報告中標記，而不是靜靜地慢下來。

**課程排程**：三段式 λ_t，乘上 NNZ 稀疏度閘門 g_NNZ。
已知反例：`λ ≡ 0.1` 自第一棵樹全力施加，第 9 輪早停，AUCPR 只從 0.0259 升到 0.0287。
排程與 EMA 有耦合：`(1−ρ)/ρ` 的追蹤偏差在早期高達 9.0，但那時 λ_t = 0，
等拓撲力場開啟時已降到 0.176。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .metrics import evaluate, select_threshold_by_f1
from .objective import CompositeObjective

DTYPE = np.float32


# ==========================================================================
@dataclass
class ScheduleConfig:
    base_lambda: float = 0.05
    cold_rounds: int = 30        # T_cold：完全不施加拓撲力場
    ramp_rounds: int = 30        # T_ramp：線性爬升
    nnz_gate: int = 5000         # θ_NNZ
    rho_init: float = 0.10
    rho_final: float = 0.85
    rho_ramp_rounds: int = 20    # T_ρ


class CurriculumSchedule:
    """三段式 λ_t 與線性 ρ_t。"""

    def __init__(self, cfg: ScheduleConfig, snapshot_nnz: int) -> None:
        self.cfg = cfg
        self.snapshot_nnz = int(snapshot_nnz)
        self.g_nnz = 1.0 if self.snapshot_nnz >= cfg.nnz_gate else 0.0
        self.history: List[Dict[str, float]] = []

    def lam(self, t: int) -> float:
        c = self.cfg
        if t < c.cold_rounds:
            base = 0.0
        elif t < c.cold_rounds + c.ramp_rounds:
            base = c.base_lambda * (t - c.cold_rounds + 1) / max(c.ramp_rounds, 1)
        else:
            base = c.base_lambda
        return base * self.g_nnz

    def rho(self, t: int) -> float:
        c = self.cfg
        if t >= c.rho_ramp_rounds:
            return c.rho_final
        frac = t / max(c.rho_ramp_rounds, 1)
        return c.rho_init + (c.rho_final - c.rho_init) * frac

    def record(self, t: int) -> Dict[str, float]:
        lam, rho = self.lam(t), self.rho(t)
        # (1−ρ)/ρ 是 EMA 的追蹤偏差量級；它與 λ 的耦合是排程設計的核心
        entry = {"round": t, "lambda": lam, "rho": rho,
                 "tracking_bias": (1.0 - rho) / max(rho, 1e-9)}
        self.history.append(entry)
        return entry

    def summary(self) -> Dict[str, Any]:
        return {
            "base_lambda": self.cfg.base_lambda,
            "cold_rounds": self.cfg.cold_rounds,
            "ramp_rounds": self.cfg.ramp_rounds,
            "nnz_gate": self.cfg.nnz_gate,
            "snapshot_nnz": self.snapshot_nnz,
            "g_nnz": self.g_nnz,
            "gate_note": ("g_NNZ = 0 代表訓練快照的邊數低於閾值，"
                          "拓撲統計全是雜訊，力場整輪關閉。"),
            "first_round_with_lambda": next(
                (h["round"] for h in self.history if h["lambda"] > 0), None),
            "tracking_bias_at_lambda_onset": next(
                (h["tracking_bias"] for h in self.history if h["lambda"] > 0), None),
        }


# ==========================================================================
class LaggedPredictionCache:
    """
    EMA 快取，全程就地更新於同一個預配置緩衝區。

    `assert_identity()` 在每次更新前後檢查陣列身分未變。這道斷言防的不是
    數值錯誤而是**重構**：若有人把 `self.f_cache *= (1-ρ)` 改成
    `self.f_cache = (1-ρ) * self.f_cache`，數值完全相同，但緩衝區被重新配置，
    在 N = 3.7M 上每輪多一次 30 MB 的配置與回收，而且外部持有的參考會失效。
    """

    def __init__(self, num_nodes: int, mu: float) -> None:
        self.f_cache = np.full(num_nodes, float(mu), dtype=np.float64)
        self._identity = id(self.f_cache)
        self._buf = np.empty(num_nodes, dtype=np.float64)
        self.updates = 0

    def assert_identity(self, where: str) -> None:
        if id(self.f_cache) != self._identity:
            raise AssertionError(
                f"[{where}] EMA 快取的陣列身分改變了：就地更新被換成了 rebinding。"
                f"數值可能仍然正確，但延遲語義與記憶體行為都已改變。")

    def update(self, f_now: np.ndarray, rho: float) -> None:
        """f^c ← ρ f_t + (1−ρ) f^c，三次就地操作。"""
        self.assert_identity("update:before")
        np.multiply(f_now, rho, out=self._buf)      # 1
        self.f_cache *= (1.0 - rho)                 # 2
        self.f_cache += self._buf                   # 3
        self.assert_identity("update:after")
        self.updates += 1


# ==========================================================================
@dataclass
class TrainConfig:
    num_rounds: int = 300
    early_stopping_rounds: int = 30
    #: 早停在此輪之前一律不生效。
    #: 理由：focal loss 在極度不平衡下有一段「校準高原」——
    #: 模型先把全域 logit 抬起來，這段期間 val AP 停在基準率、AUC = 0.5。
    #: DGraph-Fin OOT 上這段長達約 40 輪，而早停視窗也是 40，
    #: 於是 vanilla 與 w/o Laplacian 在還沒開始學之前就被早停殺掉
    #: （best_round = 0、AUC = 0.5000、警示數 = 全部測試節點）。
    #: 預設值由 run_train 設為 cold_rounds + ramp_rounds：
    #: 力場完全開啟之前不做任何早停判斷。
    min_rounds_before_early_stop: int = 0
    eval_every: int = 1
    learning_rate: float = 0.02
    backend: str = "xgboost"
    backend_params: Dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    verbose_every: int = 20


@dataclass
class TrainResult:
    best_round: int
    best_score: float
    history: List[Dict[str, Any]]
    val_metrics: Dict[str, Any]
    test_metrics: Dict[str, Any]
    threshold: float
    report: Dict[str, Any] = field(default_factory=dict)


class DSGLRGBoostTrainer:

    def __init__(self,
                 backend,
                 objective: CompositeObjective,
                 schedule: CurriculumSchedule,
                 X_aug: np.ndarray,
                 labels: np.ndarray,
                 idx: Dict[str, np.ndarray],
                 mu: float,
                 config: TrainConfig) -> None:
        self.backend = backend
        self.obj = objective
        self.sched = schedule
        self.X = np.ascontiguousarray(X_aug, dtype=DTYPE)
        self.y = labels
        self.idx = idx
        self.cfg = config
        self.mu = float(mu)
        self.n = int(self.X.shape[0])
        self.cache = LaggedPredictionCache(self.n, mu)
        self.f = np.full(self.n, float(mu), dtype=np.float64)   # 目前的全域 margin
        self.X_train = np.ascontiguousarray(self.X[idx["train"]], dtype=DTYPE)
        self.incremental = bool(getattr(backend, "supports_incremental", False))
        self.notes: List[str] = []

    # ------------------------------------------------------------------
    def _refresh_global(self) -> None:
        """步驟 4：全域推論。增量刷新只推最新一棵樹。"""
        if self.incremental:
            self.f += self.backend.predict_margin(self.X, last_only=True)
        else:
            self.f = self.backend.predict_margin(self.X, last_only=False)

    def _verify_incremental_once(self) -> None:
        if not self.incremental or not hasattr(self.backend, "verify_incremental"):
            return
        res = self.backend.verify_incremental(self.X, self.f)
        if not res.get("passed", False):
            self.incremental = False
            self.f = self.backend.predict_margin(self.X, last_only=False)
            self.notes.append(
                f"增量刷新校準失敗（最大誤差 {res.get('max_abs_error')}），"
                f"已退回全量推論。成本由 Θ(N T D) 升為 Θ(N T² D / 2)。")
        else:
            self.notes.append("增量刷新已校準：逐樹貢獻累積等同全量推論。")

    # ------------------------------------------------------------------
    @staticmethod
    def _detect_degeneracy(val_m: Dict[str, Any], test_m: Dict[str, Any]) -> Dict[str, Any]:
        """
        偵測「模型根本沒學到東西」的退化情形。

        指紋有三個，通常同時出現：
          * ROC-AUC 恰為 0.5（沒有任何鑑別力）
          * 警示數等於全部評估節點（門檻掉到分數下界，因為分數是常數）
          * AP 等於基準率

        這種 arm 不是一個合法的 baseline，它的數字不得進入比較表。
        最常見的成因是早停在 focal loss 的校準高原上觸發。
        """
        reasons = []
        if abs(val_m["ROC_AUC"] - 0.5) < 1e-6:
            reasons.append("驗證 ROC-AUC 恰為 0.5")
        if test_m["alerts"] >= test_m["n"]:
            reasons.append("警示數等於全部測試節點（分數為常數）")
        if abs(test_m["AP"] - test_m["positive_rate"]) < 1e-4:
            reasons.append("測試 AP 等於基準率")
        out = {"is_degenerate": len(reasons) >= 2, "reasons": reasons}
        if out["is_degenerate"]:
            out["message"] = (
                "此 arm 退化：" + "、".join(reasons) +
                "。模型未學到任何鑑別力，其數字不得進入比較表。"
                "最常見成因是早停在 focal loss 的校準高原上觸發 —— "
                "請確認 min_rounds_before_early_stop 已涵蓋該高原。")
        return out

    def fit(self) -> TrainResult:
        cfg = self.cfg
        history: List[Dict[str, Any]] = []
        best = {"round": -1, "score": -np.inf}
        y_val = self.y[self.idx["val"]]

        for t in range(cfg.num_rounds):
            # --- 1. 排程 ---
            sc = self.sched.record(t)
            lam, rho = sc["lambda"], sc["rho"]

            # --- 2. 在 F_{t-1} 上評估目標 ---
            grad, hess = self.obj.grad_hess(
                self.f[self.idx["train"]], self.cache.f_cache, lam)

            # --- 3. 長樹 ---
            self.backend.fit_one_round(self.X_train, grad, hess)

            # --- 4. 全域推論 ---
            self._refresh_global()
            if t == 0:
                self._verify_incremental_once()

            # --- 5. 快取刷新 ---
            self.cache.update(self.f, rho)

            # --- 評估 ---
            if (t + 1) % cfg.eval_every == 0 or t == cfg.num_rounds - 1:
                m = evaluate(y_val, self.f[self.idx["val"]], select_threshold=False)
                entry = {"round": t, "lambda": lam, "rho": rho,
                         "val_AP": m["AP"], "val_ROC_AUC": m["ROC_AUC"]}
                history.append(entry)
                if m["AP"] > best["score"]:
                    best = {"round": t, "score": m["AP"]}
                if cfg.verbose_every and (t + 1) % cfg.verbose_every == 0:
                    print(f"      round {t+1:>4}  λ={lam:.4f}  ρ={rho:.2f}  "
                          f"val AP={m['AP']:.5f}  AUC={m['ROC_AUC']:.4f}")
                if (t >= cfg.min_rounds_before_early_stop
                        and t - best["round"] >= cfg.early_stopping_rounds):
                    self.notes.append(
                        f"第 {t} 輪早停（最佳輪次 {best['round']}）。")
                    break

        # --- 門檻只在驗證集上選，再套用到測試集 ---
        pt = select_threshold_by_f1(y_val, self.f[self.idx["val"]])
        thr = float(pt["threshold"])
        val_m = evaluate(y_val, self.f[self.idx["val"]], threshold=thr)
        test_m = evaluate(self.y[self.idx["test"]], self.f[self.idx["test"]],
                          threshold=thr)
        degeneracy = self._detect_degeneracy(val_m, test_m)

        report = {
            "schedule": self.sched.summary(),
            "objective": self.obj.summary(),
            "ema_cache": {"updates": self.cache.updates,
                          "rho_init": self.sched.cfg.rho_init,
                          "rho_final": self.sched.cfg.rho_final,
                          "identity_assertions": "每次更新前後皆檢查"},
            "incremental_refresh": self.incremental,
            "trees": int(getattr(self.backend, "num_trees", 0)),
            "threshold": {"value": thr,
                          "selected_on": "validation",
                          "rule": "F1 最大化；測試集直接套用，不重新選"},
            "notes": self.notes,
            "min_rounds_before_early_stop": cfg.min_rounds_before_early_stop,
            "degeneracy": degeneracy,
        }
        if degeneracy["is_degenerate"]:
            print(f"      [警告] {degeneracy['message']}")
        return TrainResult(best_round=best["round"], best_score=best["score"],
                           history=history, val_metrics=val_m, test_metrics=test_m,
                           threshold=thr, report=report)
