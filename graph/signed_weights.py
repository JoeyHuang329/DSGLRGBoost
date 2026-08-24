"""
graph/signed_weights.py
=======================
Phase 1 —— Signed Edge Weights（方法文件 §IV-A）。

    Psi = Scale_tau . Over^- . Over^+ . Cos . Phi
    (X, E) -> W in [-1, +1]^{|E|}

不同於 signed graph neural network 作用於信任或投票網路（邊的極性是**觀測到的**），
金融聯絡網路完全不提供極性，因此符號必須**由特徵證據推論**。

三個實作決定值得先說明，因為它們都偏離了直觀作法：

1. **權重直接生成在 CSR 位置順序上，不做 pointer substitution。**
   方法文件警告：把權重寫回既有稀疏結構的前置條件是邊陣列已按 (row, col) 字典序
   排序且無重複座標，否則權重與邊錯位，而所有 range / NaN / 對角檢查仍會通過 ——
   典型的靜默失敗。本實作從 snapshot CSR 的 indptr/indices 直接展開端點，
   在 CSR 位置順序上計算權重，錯位在結構上不可能發生。

2. **內積以 einsum 沿特徵軸收縮。** 寫成 X_src @ X_dst.T 需要 Theta(|E|^2)
   約 10^13 個元素，只為取對角線。

3. **邊分塊處理。** Phi 的端點特徵複本在 DGraph-Fin 上約 267 MB，是整條權重管線的
   記憶體尖峰。分塊後尖峰由 chunk_size 決定，結果與一次算完逐位元相同。

**擬合與套用分離**：判別維度 Delta_j 與（quantile 模式下的）門檻只能由
X[V_train] 與 y[V_train] 剖析，並凍結後套用於三個 phase 的快照。
這是第四道洩漏閘門在 graph layer 的延伸。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .config import SignedWeightConfig
from .constants import EXPERT_TOL


# ==========================================================================
@dataclass
class SignedWeights:
    """單一 phase 快照的符號化權重。"""
    phase: str
    csr: sp.csr_matrix               # 與輸入快照共享 indices / indptr，只換 data
    weights: np.ndarray              # 對齊 CSR 位置的 float32 權重
    expert_mask: np.ndarray          # 該位置是否由專家規則覆寫
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def nnz(self) -> int:
        return int(self.weights.shape[0])


# ==========================================================================
class SignedWeightBuilder:
    """§IV-A 的五算子組合。fit 只看訓練資訊，transform 套用於任一 phase。"""

    def __init__(self, config: SignedWeightConfig) -> None:
        config.validate()
        self.cfg = config
        self._fitted = False
        self.X: Optional[np.ndarray] = None
        self.node_norms: Optional[np.ndarray] = None
        self.selected_dims: Tuple[int, ...] = ()
        self.theta_high: Optional[np.ndarray] = None
        self.theta_low: Optional[np.ndarray] = None
        self.use_quantile_shift: bool = False
        self.quantile_shift_theta: Optional[float] = None
        self.fit_report: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # FIT：只吃 X[V_train] 與 y[V_train]
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, m_train: np.ndarray) -> Dict[str, Any]:
        cfg = self.cfg
        X = np.ascontiguousarray(X, dtype=np.float32)
        rep: Dict[str, Any] = {}

        # ---- NaN / Inf 處理（ingestion 可能以 --nan-policy keep 留下 NaN）----
        bad = ~np.isfinite(X)
        n_bad = int(bad.sum())
        rep["nonfinite_values"] = n_bad
        rep["nan_fill"] = cfg.nan_fill
        if n_bad:
            if cfg.nan_fill == "error":
                raise ValueError(
                    f"特徵矩陣含 {n_bad} 個非有限值；請在 ingestion 以 "
                    f"--nan-policy median 處理，或顯式設定 nan_fill。")
            if cfg.nan_fill == "train_median":
                med = np.nanmedian(np.where(np.isfinite(X), X, np.nan)[m_train], axis=0)
                med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
                X = np.where(bad, med[None, :], X)
                rep["fill_source"] = "train_median"
            else:
                X = np.where(bad, np.float32(0.0), X)
                rep["fill_source"] = "zero"
            rep["nonfinite_by_column"] = {
                int(j): int(c) for j, c in enumerate(bad.sum(axis=0)) if c}
        self.X = np.ascontiguousarray(X, dtype=np.float32)

        # ---- 節點範數只算一次，Theta(N F) ----
        self.node_norms = np.sqrt(
            np.einsum("ij,ij->i", self.X, self.X, dtype=np.float32)).astype(np.float32)
        rep["zero_norm_nodes"] = int(np.sum(self.node_norms <= 0))

        # ---- 邊界條件診斷 ----
        # 舊版以「特徵是否含負值」判斷符號機制會不會退化，那是錯的判準：
        # Amazon 的特徵含負值，實測負邊比例仍是 0.00%。真正決定符號分佈的是
        # **餘弦的分佈**，而餘弦是否能取負值取決於特徵是否已置中。
        # 因此這裡只記錄診斷，真正的退化判定移到 transform 之後（實測負邊比例）。
        has_negative = bool((self.X < 0).any())
        # float64 累加：float32 在數十萬列上的均值誤差可達 1e-2，
        # 曾使四個資料集在已經標準化的情況下全部誤報「未置中」。
        col_mean_abs = float(np.abs(
            self.X[m_train].mean(axis=0, dtype=np.float64)).max())
        col_std = float(np.nanmax(self.X[m_train].std(axis=0, dtype=np.float64)))
        rep["features_contain_negative_values"] = has_negative
        rep["min_feature_value"] = float(self.X.min())
        rep["max_abs_column_mean_on_train"] = col_mean_abs
        # 判準改為「相對於特徵尺度」而非絕對值：置中的意義是均值遠小於標準差。
        rep["max_train_column_std"] = col_std
        rep["centering_ratio"] = col_mean_abs / max(col_std, 1e-12)
        rep["centered"] = bool(rep["centering_ratio"] < 0.05)
        if not rep["centered"]:
            rep["centering_warning"] = (
                f"訓練集上的特徵均值相對於尺度仍偏離 0"
                f"（max|mean| = {col_mean_abs:.4g}，max std = {col_std:.4g}，"
                f"比值 {rep['centering_ratio']:.3f} ≥ 0.05）。"
                "未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量"
                "而非資料的異質性決定。建議在 ingestion 以 "
                "features.normalize=standard 置中。")
        self.use_quantile_shift = bool(cfg.cos_shift_enabled)
        if self.use_quantile_shift:
            rep["cos_shift"] = {"enabled": True, "quantile_p": cfg.cos_shift_quantile_p,
                                "kappa": cfg.cos_shift_kappa,
                                "note": ("啟用位移時 quantile_p 直接等於目標正邊比例，"
                                         "是一個很強的先驗；負邊比例將由設定而非資料決定。")}

        # ---- 判別維度剖析：只吃訓練節點 ----
        if cfg.enable_heterophilic_override:
            dims, prof = self._profile_discriminative_dims(y, m_train)
            self.selected_dims = dims
            rep["discriminative_profiling"] = prof
            self.theta_high, self.theta_low = self._resolve_thresholds(m_train, dims)
            rep["hetero_thresholds"] = {
                "mode": cfg.hetero_threshold_mode,
                "dims": list(dims),
                "theta_high": self.theta_high.tolist() if self.theta_high is not None else None,
                "theta_low": self.theta_low.tolist() if self.theta_low is not None else None,
                "bidirectional": cfg.bidirectional,
            }
        else:
            rep["heterophilic_override"] = "disabled"

        # ---- 同質覆寫的關鍵維度合法性 ----
        if cfg.enable_homophilic_override:
            C = cfg.critical_features
            if C is None or len(C) == 0:
                raise ValueError("啟用同質覆寫但未指定 critical_features "
                                 "(<<REVIEW:GRAPH_CRITICAL_FEATURES>>)。")
            if max(C) >= self.X.shape[1]:
                raise ValueError(f"critical_features {C} 超出特徵維度 {self.X.shape[1]}。")
            rep["critical_features"] = list(C)
            rep["critical_features_note"] = (
                "特徵匿名化，C 的選擇是 domain assumption，論文中必須標記為假設。")

        self._fitted = True
        self.fit_report = rep
        return rep

    # ------------------------------------------------------------------
    def _profile_discriminative_dims(self, y: np.ndarray,
                                     m_train: np.ndarray) -> Tuple[Tuple[int, ...], Dict[str, Any]]:
        """
        Delta_j = |E[X_j | y=1] - E[X_j | y=0]|，僅限 V_train，取前 K 大。

        方法文件自陳這是一個 simplification：嚴格來說應該用效應量
        Delta_j / sqrt((s1^2 + s0^2)/2)，以免高變異維度被高估。
        兩者都實作，由 <<REVIEW:GRAPH_PROFILING_METRIC>> 決定。
        """
        cfg = self.cfg
        assert self.X is not None
        pos = m_train & (y == 1)
        neg = m_train & (y == 0)
        n_pos, n_neg = int(pos.sum()), int(neg.sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"訓練集中正例 {n_pos} / 負例 {n_neg}，無法剖析判別維度。")

        mu1 = self.X[pos].mean(axis=0, dtype=np.float64)
        mu0 = self.X[neg].mean(axis=0, dtype=np.float64)
        delta = np.abs(mu1 - mu0)

        if cfg.profiling_metric == "cohen_d":
            s1 = self.X[pos].var(axis=0, dtype=np.float64)
            s0 = self.X[neg].var(axis=0, dtype=np.float64)
            pooled = np.sqrt((s1 + s0) / 2.0)
            score = np.where(pooled > 0, delta / np.where(pooled > 0, pooled, 1.0), 0.0)
        else:
            score = delta

        k = min(cfg.top_k, score.shape[0])
        # argsort 遞減；同分時取索引較小者，確保可重現
        order = np.lexsort((np.arange(score.shape[0]), -score))
        dims = tuple(int(j) for j in order[:k])

        return dims, {
            "metric": cfg.profiling_metric,
            "fitted_on": "V_train only",
            "n_train_positive": n_pos,
            "n_train_negative": n_neg,
            "selected_dims_K": list(dims),
            "scores_of_selected": [float(score[j]) for j in dims],
            "top10_scores": [[int(j), float(score[j])] for j in order[:10]],
            "unstandardized_mean_diff_of_selected": [float(delta[j]) for j in dims],
        }

    def _resolve_thresholds(self, m_train: np.ndarray,
                            dims: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        """固定門檻或由訓練分位數導出，形狀均為 (K,)。"""
        cfg = self.cfg
        assert self.X is not None
        k = len(dims)
        if cfg.hetero_threshold_mode == "fixed":
            th, tl = cfg.hetero_thresholds
            return (np.full(k, float(th), dtype=np.float32),
                    np.full(k, float(tl), dtype=np.float32))

        p = float(cfg.hetero_quantile_p)
        sub = self.X[np.ix_(m_train, np.asarray(dims, dtype=np.int64))]
        if cfg.hetero_quantile_pooled:
            hi = float(np.quantile(sub, 1.0 - p))
            lo = float(np.quantile(sub, p))
            return (np.full(k, hi, dtype=np.float32), np.full(k, lo, dtype=np.float32))
        hi = np.quantile(sub, 1.0 - p, axis=0).astype(np.float32)
        lo = np.quantile(sub, p, axis=0).astype(np.float32)
        return hi, lo

    # ------------------------------------------------------------------
    # TRANSFORM：套用於任一 phase 的快照
    # ------------------------------------------------------------------
    def transform(self, csr: sp.csr_matrix, phase: str) -> SignedWeights:
        if not self._fitted:
            raise RuntimeError("必須先 fit（判別維度只能由訓練標籤剖析）。")
        assert self.X is not None and self.node_norms is not None
        cfg = self.cfg
        nnz = int(csr.nnz)
        n = csr.shape[0]

        if nnz == 0:
            return SignedWeights(phase=phase, csr=csr.copy(),
                                 weights=np.zeros(0, dtype=np.float32),
                                 expert_mask=np.zeros(0, dtype=bool),
                                 stats={"nnz": 0, "reason": "空快照"})

        counts = np.diff(csr.indptr)
        rows_all = np.repeat(np.arange(n, dtype=np.int32), counts)
        cols_all = csr.indices

        w = np.empty(nnz, dtype=np.float32)
        raw_cos = np.empty(nnz, dtype=np.float32)
        expert = np.zeros(nnz, dtype=np.int8)   # 0=none, +1=homophilic, -1=heterophilic

        C = (np.asarray(cfg.critical_features, dtype=np.int64)
             if (cfg.enable_homophilic_override and cfg.critical_features) else None)
        K = (np.asarray(self.selected_dims, dtype=np.int64)
             if (cfg.enable_heterophilic_override and self.selected_dims) else None)

        for s in range(0, nnz, cfg.chunk_size):
            e = min(s + cfg.chunk_size, nnz)
            r = rows_all[s:e]
            c = cols_all[s:e]

            # ---- Phi：端點特徵對齊（此處是記憶體尖峰） ----
            Xr = self.X[r]
            Xc = self.X[c]

            # ---- Cos：沿特徵軸收縮，不materialize任何中間張量 ----
            dot = np.einsum("ij,ij->i", Xr, Xc, dtype=np.float32)
            denom = self.node_norms[r] * self.node_norms[c] + np.float32(cfg.cosine_eps)
            cos = np.clip(dot / denom, -1.0, 1.0).astype(np.float32)
            raw_cos[s:e] = cos
            wk = cos.copy()

            # ---- Over^+：同質覆寫（所有 j in C 都幾乎相等 -> +1） ----
            if C is not None:
                same = np.all(np.abs(Xr[:, C] - Xc[:, C]) < cfg.homophily_delta, axis=1)
                wk[same] = 1.0
                expert[s:e][same] = 1

            # ---- Over^-：異質覆寫（某個 j in K 跨邊呈現極值落差 -> -1） ----
            if K is not None:
                a = Xr[:, K]
                b = Xc[:, K]
                hi = self.theta_high[None, :]
                lo = self.theta_low[None, :]
                cond = (a > hi) & (b < lo)
                if cfg.bidirectional:
                    # 圖有向，但異質性是對稱的關係屬性；
                    # 只測一個方向會純粹因為邊的方向而漏掉一半的偽裝關係。
                    cond |= (a < lo) & (b > hi)
                hit = np.any(cond, axis=1)
                wk[hit] = -1.0
                expert[s:e][hit] = -1

            w[s:e] = wk
            del Xr, Xc

        # ---- 非負特徵的替代式（在 Scale 之前取代原始餘弦） ----
        shift_applied = False
        if self.use_quantile_shift:
            if self.quantile_shift_theta is None or not cfg.freeze_quantile_on_train:
                self.quantile_shift_theta = float(np.quantile(raw_cos, cfg.cos_shift_quantile_p))
            theta_p = np.float32(self.quantile_shift_theta)
            kappa = np.float32(cfg.cos_shift_kappa)
            analytic = expert == 0
            w[analytic] = np.tanh(kappa * (raw_cos[analytic] - theta_p)).astype(np.float32)
            shift_applied = True

        # ---- Scale_tau：雙分支 ----
        # expert 邊取值 {-1,+1} 原樣通過；其餘映射 tanh(w / tau)。
        # 統一套一個非線性會抹平專家訊號的絕對性。
        expert_mask = expert != 0
        analytic_mask = ~expert_mask
        if not shift_applied:
            w[analytic_mask] = np.tanh(
                w[analytic_mask] / np.float32(cfg.temperature_tau)).astype(np.float32)

        # ---- 範圍封閉性：每個數值保證都在 [-1, +1] ----
        self._assert_range_closure(w)

        signed_csr = sp.csr_matrix((w, csr.indices.copy(), csr.indptr.copy()),
                                   shape=csr.shape)
        stats = self._audit(w, raw_cos, expert, rows_all, cols_all, shift_applied)
        stats["phase"] = phase
        stats["degeneracy"] = self._check_degeneracy(stats, phase)
        return SignedWeights(phase=phase, csr=signed_csr, weights=w,
                             expert_mask=expert_mask, stats=stats)

    # ------------------------------------------------------------------
    def _check_degeneracy(self, stats: Dict[str, Any], phase: str) -> Dict[str, Any]:
        """
        符號機制是否真的存在於這組權重中。

        這是本層最重要的一道閘門，理由是它守的東西無法由其他任何檢查代替：
        若負邊比例趨近於零，建構就退化為無號情形，而**所有其他稽核都會照常通過**
        —— 範圍封閉、對角恆等、譜界、跡恆等式全部成立，只是 signed 與 unsigned
        的 ablation 會給出相同的數字，於是整篇論文的核心主張失去可證偽性。
        """
        cfg = self.cfg
        neg = stats["sign_distribution"]["negative_ratio"]
        raw_neg = stats["raw_cosine"]["negative_fraction"]
        ok = neg >= cfg.min_negative_ratio
        out = {
            "negative_ratio": neg,
            "raw_cosine_negative_fraction": raw_neg,
            "min_negative_ratio_required": cfg.min_negative_ratio,
            "passed": bool(ok),
            "phase": phase,
        }
        if ok:
            return out
        msg = (f"[{phase}] 負邊比例 {neg:.4%} 低於門檻 {cfg.min_negative_ratio:.2%}："
               f"符號機制形同不存在，signed / unsigned 的 ablation 將毫無資訊量。"
               f"原始餘弦的負值比例為 {raw_neg:.4%}。"
               f"可能的原因依可能性排序："
               f"(1) 特徵未置中 —— 請在 ingestion 開啟 features.normalize=standard；"
               f"(2) 該資料集的特徵確實同質 —— 需啟用 signed_graph.cos_shift 並在論文中"
               f"說明位移的依據；(3) 異質覆寫的門檻過嚴 —— 調整 quantile_p。")
        out["message"] = msg
        if cfg.degeneracy_action == "error":
            raise ValueError(msg)
        print(f"      [警告] {msg}")
        return out

    @staticmethod
    def _assert_range_closure(w: np.ndarray) -> None:
        """
        §IV-A 的基石：expert 分支取值於 {-1,+1}，解析分支的值域是 tanh(R) = (-1,+1)，
        因此每一個最終權重都落在 [-1,+1]。所有 §IV-B 的數值保證都建立在這一行上，
        故以機械檢查確認 range violation、NaN 與 infinity。
        """
        if not np.all(np.isfinite(w)):
            raise AssertionError(f"符號權重含 {int(np.sum(~np.isfinite(w)))} 個非有限值。")
        lo, hi = float(w.min()), float(w.max())
        if lo < -1.0 - 1e-6 or hi > 1.0 + 1e-6:
            raise AssertionError(f"範圍封閉性違反：權重落在 [{lo}, {hi}]，超出 [-1, +1]。")

    def _audit(self, w: np.ndarray, raw_cos: np.ndarray, expert: np.ndarray,
               rows: np.ndarray, cols: np.ndarray, shift_applied: bool) -> Dict[str, Any]:
        """三個 Theta(|E|) 的稽核統計 + 規範 §16 要求的跨資料集比較量。"""
        nnz = w.shape[0]
        n_pos = int(np.sum(w > 0))
        n_neg = int(np.sum(w < 0))
        n_zero = int(np.sum(w == 0))
        n_homo = int(np.sum(expert == 1))
        n_hetero = int(np.sum(expert == -1))
        e_tot = float(np.abs(w).sum(dtype=np.float64))

        raw_pos = int(np.sum(raw_cos > 0))
        raw_neg = int(np.sum(raw_cos < 0))

        return {
            "nnz": nnz,
            # --- 原始餘弦（覆寫前）：不依賴任何專家規則的第一手異質性證據 ---
            "raw_cosine": {
                "positive": raw_pos,
                "negative": raw_neg,
                "zero": nnz - raw_pos - raw_neg,
                "positive_fraction": raw_pos / nnz,
                "negative_fraction": raw_neg / nnz,
                "mean": float(raw_cos.mean(dtype=np.float64)),
                "std": float(raw_cos.std(dtype=np.float64)),
            },
            # --- 專家覆寫 ---
            "overrides": {
                "homophilic_edges": n_homo,
                "homophilic_fraction": n_homo / nnz,
                "heterophilic_edges": n_hetero,
                "heterophilic_fraction": n_hetero / nnz,
                "expert_intervention_rate": (n_homo + n_hetero) / nnz,
                "note": ("Over^- 在 Over^+ 之後套用，因此異質覆寫可以推翻同質覆寫；"
                         "此處計數為最終歸屬。"),
            },
            # --- 規範 §16 的五項跨資料集稽核量 ---
            "sign_distribution": {
                "positive_edges": n_pos,
                "negative_edges": n_neg,
                "zero_edges": n_zero,
                "positive_ratio": n_pos / nnz,
                "negative_ratio": n_neg / nnz,
                "zero_ratio": n_zero / nnz,
            },
            "absolute_energy_E_tot": e_tot,
            "mean_absolute_weight": float(np.abs(w).mean(dtype=np.float64)),
            # --- 結構 ---
            "self_loops": int(np.sum(rows == cols)),
            "quantile_shift_applied": shift_applied,
            "quantile_shift_theta": self.quantile_shift_theta,
            "weight_range": [float(w.min()), float(w.max())],
            "range_closure_verified": True,
        }


# ==========================================================================
def compare_with_reference(stats: Dict[str, Any], reference: Dict[str, Any],
                           rtol: float = 0.02) -> Dict[str, Any]:
    """把稽核統計與方法文件報告的數值逐項比對，供重現性檢查。"""
    got = {
        "train_snapshot_edges": stats["nnz"],
        "raw_cosine_positive_fraction": stats["raw_cosine"]["positive_fraction"],
        "raw_cosine_negative_fraction": stats["raw_cosine"]["negative_fraction"],
        "raw_cosine_mean": stats["raw_cosine"]["mean"],
        "homophilic_override_edges": stats["overrides"]["homophilic_edges"],
        "heterophilic_override_edges": stats["overrides"]["heterophilic_edges"],
        "final_positive_edges": stats["sign_distribution"]["positive_edges"],
        "final_negative_edges": stats["sign_distribution"]["negative_edges"],
        "final_zero_edges": stats["sign_distribution"]["zero_edges"],
        "expert_intervention_rate": stats["overrides"]["expert_intervention_rate"],
        "absolute_energy_E_tot": stats["absolute_energy_E_tot"],
    }
    out: Dict[str, Any] = {"rtol": rtol, "items": {}}
    for key, val in got.items():
        if key not in reference:
            continue
        ref = reference[key]
        denom = abs(ref) if ref else 1.0
        rel = abs(val - ref) / denom
        out["items"][key] = {
            "reference": ref, "observed": val,
            "relative_error": rel, "match": bool(rel <= rtol),
        }
    matched = [k for k, v in out["items"].items() if v["match"]]
    out["matched"] = len(matched)
    out["total"] = len(out["items"])
    out["verdict"] = "MATCH" if out["matched"] == out["total"] else "DIVERGES"
    return out
