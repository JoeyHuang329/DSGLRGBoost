"""
model/objective.py
==================
Phase 4.1 —— 複合目標與 Newton 介面（方法文件 §IV-D）。

    Obj(F) = Σ_{v ∈ V_train} FocalLoss(y_v, F_v) + (λ_t / 2)(f − μ1)ᵀ L̃ (f − μ1)

管線的形狀
----------
拓撲量在**全域空間**（N = 3.7M）計算 → 逐元素裁剪至 ±θ_grad →
以訓練索引 advanced indexing 降到 batch（|B| = 759,964）→ 與監督量相加。

順序不可調換：先降維再乘 L̃ 是錯的，因為 L̃ 的第 v 列會用到不在 batch 中的鄰居。

為什麼是 (f − μ1) 而不是 f
--------------------------
§IV-B 的列和恆等式證明了 1 **不在** L̄ 的核空間中，因此
「常數會被 Laplacian 消滅，所以中心點無關緊要」這個在無號圖上成立的論證，
在有號圖上嚴格無效。中心常數必須被明確決定，而 μ = logit(p̂_train) 是唯一
有資料依據的選擇。`w/o μ` 這個 arm 就是把中心設為 0 —— 單一因子，一行介入。

四個必須寫成斷言的東西（見 docs/執行指示.md 4.1）
-------------------------------------------------
1. 從 operator.npz 的報告讀 spectral_bound 並斷言它成立
2. μ 從 ingestion_report.json 的 prior.mu_from_train 讀取，不得自行重算
3. 交給編譯核心前轉為 contiguous 單精度
4. 訓練索引與設計矩陣的列序一致
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp

DTYPE = np.float32


# ==========================================================================
# Focal loss（§IV-D 的監督分支）
# ==========================================================================
def focal_grad_hess(y: np.ndarray, f: np.ndarray,
                    gamma: float = 2.0, alpha: float = 0.75,
                    eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """
    alpha 平衡的 focal loss 的一階與二階導數（對 logit f）。

        y=1 : L = −α (1−p)^γ log p
        y=0 : L = −(1−α) p^γ log(1−p)

    在 1.13% 的詐騙率下，普通交叉熵會讓 98.87% 的簡單負例以數量淹沒訊號；
    γ = 2 時，一個位在 p = 0.9 的簡單正例只貢獻位在 p = 0.5 的樣本
    (0.1/0.5)² = 4% 的梯度。
    """
    f = np.asarray(f, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-f))
    p = np.clip(p, eps, 1.0 - eps)
    q = 1.0 - p
    lp, lq = np.log(p), np.log(q)

    # ---- y = 1 ----
    # g = α (1−p)^γ (γ p log p − (1−p))
    g1 = alpha * q ** gamma * (gamma * p * lp - q)
    dg1_dp = alpha * (gamma * q ** gamma * lp
                      - gamma ** 2 * p * q ** (gamma - 1) * lp
                      + gamma * q ** gamma
                      + (gamma + 1) * q ** gamma)
    h1 = dg1_dp * p * q

    # ---- y = 0 ----
    # g = (1−α) p^γ (p − γ(1−p) log(1−p))
    g0 = (1.0 - alpha) * p ** gamma * (p - gamma * q * lq)
    dg0_dp = (1.0 - alpha) * ((gamma + 1) * p ** gamma
                              - gamma ** 2 * p ** (gamma - 1) * q * lq
                              + gamma * p ** gamma * lq
                              + gamma * p ** gamma)
    h0 = dg0_dp * p * q

    g = np.where(y > 0.5, g1, g0)
    h = np.where(y > 0.5, h1, h0)
    return g, h


def focal_loss(y: np.ndarray, f: np.ndarray, gamma: float = 2.0,
               alpha: float = 0.75, eps: float = 1e-6) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(1.0 / (1.0 + np.exp(-f)), eps, 1.0 - eps)
    return np.where(y > 0.5,
                    -alpha * (1 - p) ** gamma * np.log(p),
                    -(1 - alpha) * p ** gamma * np.log(1 - p))


# ==========================================================================
@dataclass
class ObjectiveConfig:
    focal_gamma: float = 2.0
    focal_alpha: float = 0.75
    probability_clip_eps: float = 1e-6
    hessian_floor: float = 1e-5
    gradient_clip: float = 5.0          # θ_grad
    prior_center_mu: float = 0.0        # μ'，由 ingestion 報告讀入
    use_topology: bool = True
    #: Theorem 2 的界；違反時裁剪就不再是保險絲而是常規計算的一部分
    require_spectral_bound: bool = True


class CompositeObjective:
    """
    可直接餵給 XGBoost 的 `obj(preds, dtrain) -> (grad, hess)`，
    也可由本專案的 StumpBackend 直接呼叫。
    """

    def __init__(self,
                 L_tilde: Optional[sp.csr_matrix],
                 diag_curvature: Optional[np.ndarray],
                 labels_train: np.ndarray,
                 train_idx: np.ndarray,
                 num_nodes: int,
                 config: ObjectiveConfig,
                 operator_report: Optional[Dict[str, Any]] = None) -> None:
        self.cfg = config
        self.L = L_tilde
        self.n = int(num_nodes)
        self.y = np.ascontiguousarray(labels_train, dtype=np.float64)
        self.train_idx = np.ascontiguousarray(train_idx, dtype=np.int64)
        self.diag = diag_curvature
        self.audit: Dict[str, Any] = {"rounds": 0, "clip_events": 0,
                                      "max_abs_topological_gradient": 0.0}
        # 力場強度稽核：拓撲梯度相對於監督梯度的量級，正負例分開統計。
        # 這是 λ_base 是否被正確校準的唯一直接證據。方法文件宣稱
        # 「λ_base = 0.05 使拓撲項相對監督項為一階小量」，但那是對**平均**而言；
        # 在 focal loss 下，簡單負例的監督梯度可以小到 1e-6，
        # 此時拓撲項不是小的修正項，它就是梯度本身。
        self.force_balance: Dict[str, Any] = {
            "samples": 0,
            "median_ratio_positive": [], "median_ratio_negative": [],
        }

        # --- 斷言 4：訓練索引與設計矩陣列序一致 ---
        if self.y.shape[0] != self.train_idx.shape[0]:
            raise AssertionError(
                f"標籤 {self.y.shape[0]} 與訓練索引 {self.train_idx.shape[0]} 長度不符。")
        if not np.all(np.diff(self.train_idx) > 0):
            raise AssertionError(
                "訓練索引必須嚴格遞增：設計矩陣的列序由同一個遞增陣列導出，"
                "這是一個隱式契約，錯位不會有任何症狀。")

        # --- 斷言 1：譜界 ---
        self.spectral = None
        if self.cfg.use_topology and self.L is not None:
            self._check_spectral_bound(operator_report)

    # ------------------------------------------------------------------
    def _check_spectral_bound(self, report: Optional[Dict[str, Any]]) -> None:
        sb = None
        if report:
            sb = (report.get("operator", {})
                        .get("diagnostics", {})
                        .get("spectral_bound"))
        if sb is None:
            raise AssertionError(
                "找不到 operator 的 spectral_bound 診斷。θ_grad 之所以是"
                "『異常保險絲』而非常規計算的一部分，論證依賴 ‖L̃x‖_∞ ≤ 2‖x‖_∞，"
                "而那依賴 Theorem 2。不要假設它成立，要讀出來檢查。")
        self.spectral = sb
        if self.cfg.require_spectral_bound and not sb.get("within_bound", False):
            raise AssertionError(
                f"譜界違反（λ_max = {sb.get('estimated_lambda_max_of_symmetric_part')}）："
                f"θ_grad = {self.cfg.gradient_clip} 將頻繁觸發，裁剪會變成常規計算的一部分，"
                f"而 λ_base 的一次性校準也失去理論根據。"
                f"請改用 degree_mode='symmetrize_w' 重建運算子。")

    # ------------------------------------------------------------------
    def topological_gradient(self, f_cache: np.ndarray, lam: float) -> np.ndarray:
        """
        λ_t 為 0 時整條分支短路 —— 連稀疏乘積都不算。

        回傳長度為 |B| 的陣列（已降到 batch）。
        """
        if lam == 0.0 or not self.cfg.use_topology or self.L is None:
            return np.zeros(self.train_idx.shape[0], dtype=np.float64)

        centred = f_cache - self.cfg.prior_center_mu     # (f − μ1)
        g_full = lam * (self.L @ centred)                # 全域空間，一次 SpMV
        peak = float(np.max(np.abs(g_full))) if g_full.size else 0.0
        self.audit["max_abs_topological_gradient"] = max(
            self.audit["max_abs_topological_gradient"], peak)
        clipped = int(np.sum(np.abs(g_full) > self.cfg.gradient_clip))
        if clipped:
            self.audit["clip_events"] += clipped
            np.clip(g_full, -self.cfg.gradient_clip, self.cfg.gradient_clip, out=g_full)
        return g_full[self.train_idx]                    # 再降到 batch

    def topological_curvature(self, lam: float) -> np.ndarray:
        """
        對角 Hessian 代理：λ_t · L̃_vv。

        無自環時 L̃_vv = min(d̄_v, 1)，因此這個代理在絕大多數節點上是**精確**的
        —— 平均絕對度數遠小於 1 的圖上，非對角項的貢獻本來就微不足道。
        """
        if lam == 0.0 or not self.cfg.use_topology or self.diag is None:
            return np.zeros(self.train_idx.shape[0], dtype=np.float64)
        return lam * self.diag[self.train_idx]

    # ------------------------------------------------------------------
    def grad_hess(self, margin_train: np.ndarray, f_cache: np.ndarray,
                  lam: float) -> Tuple[np.ndarray, np.ndarray]:
        """融合後的 (grad, hess)，長度 |B|，contiguous float32。"""
        g_sup, h_sup = focal_grad_hess(
            self.y, margin_train, self.cfg.focal_gamma, self.cfg.focal_alpha,
            self.cfg.probability_clip_eps)
        g_topo = self.topological_gradient(f_cache, lam)
        if lam > 0:
            self._record_force_balance(g_sup, g_topo)
        g = g_sup + g_topo
        h = h_sup + self.topological_curvature(lam)
        np.maximum(h, self.cfg.hessian_floor, out=h)     # Hessian 地板

        # --- 斷言 3：交給編譯核心前必須是 contiguous 單精度 ---
        # advanced indexing 可能回傳非連續視圖，編譯核心消費它是未定義行為。
        g = np.ascontiguousarray(g, dtype=DTYPE)
        h = np.ascontiguousarray(h, dtype=DTYPE)
        assert g.flags.c_contiguous and h.flags.c_contiguous
        self.audit["rounds"] += 1
        return g, h

    def _record_force_balance(self, g_sup: np.ndarray, g_topo: np.ndarray) -> None:
        pos = self.y > 0.5
        for key, sel in (("median_ratio_positive", pos), ("median_ratio_negative", ~pos)):
            if not sel.any():
                continue
            denom = np.abs(g_sup[sel])
            ratio = np.abs(g_topo[sel]) / np.maximum(denom, 1e-12)
            self.force_balance[key].append(float(np.median(ratio)))
        self.force_balance["samples"] += 1

    def loss(self, margin_train: np.ndarray, f_cache: np.ndarray,
             lam: float) -> Dict[str, float]:
        sup = float(focal_loss(self.y, margin_train, self.cfg.focal_gamma,
                               self.cfg.focal_alpha,
                               self.cfg.probability_clip_eps).sum())
        topo = 0.0
        if lam and self.cfg.use_topology and self.L is not None:
            c = f_cache - self.cfg.prior_center_mu
            topo = float(0.5 * lam * (c @ (self.L @ c)))
        return {"supervised": sup, "topological": topo, "total": sup + topo}

    def summary(self) -> Dict[str, Any]:
        out = dict(self.audit)
        out["clip_bound"] = self.cfg.gradient_clip
        out["prior_center_mu"] = self.cfg.prior_center_mu
        out["use_topology"] = self.cfg.use_topology
        out["spectral_bound"] = self.spectral
        fb = self.force_balance
        if fb["samples"]:
            out["force_balance"] = {
                "rounds_with_lambda": fb["samples"],
                "median_topo_over_supervised_positive":
                    float(np.median(fb["median_ratio_positive"])) if fb["median_ratio_positive"] else None,
                "median_topo_over_supervised_negative":
                    float(np.median(fb["median_ratio_negative"])) if fb["median_ratio_negative"] else None,
                "interpretation": (
                    "拓撲梯度 / 監督梯度的中位數比值，正負例分開。"
                    "負例的比值遠大於 1 代表：在絕大多數節點上，"
                    "拓撲項不是監督項的小修正，而是梯度的主導成分。"
                    "λ_base 的校準論證只有在這個比值 < 1 時才成立。"),
            }
        out["clip_interpretation"] = (
            "θ_grad 是異常保險絲而非常規計算的一部分：被裁剪的量已含 λ_t，"
            "而 Theorem 2 給出 ‖L̃x‖_∞ ≤ 2‖x‖_∞。clip_events > 0 本身就是診斷訊號，"
            "應追查而非放寬界限。")
        return out


# ==========================================================================
def verify_gradient(objective: CompositeObjective, margin: np.ndarray,
                    f_cache: np.ndarray, lam: float,
                    n_probe: int = 20, h: float = 1e-4) -> Dict[str, Any]:
    """
    以中央差分驗證解析梯度（只驗監督分支：拓撲分支的 f_cache 是延遲量，
    對當前 margin 而言是常數，不參與對 margin 的微分）。
    """
    rng = np.random.default_rng(0)
    idx = rng.choice(margin.shape[0], size=min(n_probe, margin.shape[0]), replace=False)
    g, _ = objective.grad_hess(margin, f_cache, lam)
    errs = []
    for i in idx:
        mp, mm = margin.copy(), margin.copy()
        mp[i] += h
        mm[i] -= h
        lp = focal_loss(objective.y[i:i + 1], mp[i:i + 1], objective.cfg.focal_gamma,
                        objective.cfg.focal_alpha, objective.cfg.probability_clip_eps)[0]
        lm = focal_loss(objective.y[i:i + 1], mm[i:i + 1], objective.cfg.focal_gamma,
                        objective.cfg.focal_alpha, objective.cfg.probability_clip_eps)[0]
        num = (lp - lm) / (2 * h)
        ana = float(g[i]) - float(objective.topological_gradient(f_cache, lam)[i])
        errs.append(abs(num - ana) / max(abs(num), 1e-6))
    return {"max_relative_error": float(max(errs)), "probes": len(errs),
            "passed": bool(max(errs) < 1e-3)}


def verify_hessian(objective: CompositeObjective, margin: np.ndarray,
                   f_cache: np.ndarray, lam: float,
                   n_probe: int = 20, h: float = 1e-3) -> Dict[str, Any]:
    rng = np.random.default_rng(1)
    idx = rng.choice(margin.shape[0], size=min(n_probe, margin.shape[0]), replace=False)
    errs = []
    for i in idx:
        mp, mm = margin.copy(), margin.copy()
        mp[i] += h
        mm[i] -= h
        gp, _ = focal_grad_hess(objective.y[i:i + 1], mp[i:i + 1],
                                objective.cfg.focal_gamma, objective.cfg.focal_alpha,
                                objective.cfg.probability_clip_eps)
        gm, _ = focal_grad_hess(objective.y[i:i + 1], mm[i:i + 1],
                                objective.cfg.focal_gamma, objective.cfg.focal_alpha,
                                objective.cfg.probability_clip_eps)
        num = (gp[0] - gm[0]) / (2 * h)
        _, ha = focal_grad_hess(objective.y[i:i + 1], margin[i:i + 1],
                                objective.cfg.focal_gamma, objective.cfg.focal_alpha,
                                objective.cfg.probability_clip_eps)
        errs.append(abs(num - ha[0]) / max(abs(num), 1e-6))
    return {"max_relative_error": float(max(errs)), "probes": len(errs),
            "passed": bool(max(errs) < 1e-2)}
