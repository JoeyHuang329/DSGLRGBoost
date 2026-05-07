"""
動態符號圖拉普拉斯正則化引擎 (Dynamic Signed Graph Laplacian Regularization)
============================================================================
應用場景：極端異質性金融詐騙網路 (Highly Heterophilic Financial Fraud Networks)

理論依據：
  損失函數：L_total = L_focal + (λ/2) * f^T * L̃ * f
  一階梯度：g_topo = λ * L̃ * f
  二階導數：h_topo ≈ λ * diag(L̃) ≈ λ * d̄  (絕對度數對角近似，凸性防護)

核心設計決策：
  1. 符號邊權重 [-1, 1]：正邊=同質共犯拉力，負邊=異質偽裝推斥力
  2. 絕對度數矩陣：避免 +1/-1 邊互相抵銷而誤判為孤立節點
  3. 對稱正規化：特徵值邊界化，防止梯度爆炸
  4. 時間凍結近似 (Lagged Approximation)：切斷 GBDT 序列生長的梯度耦合死結
  5. EMA 快取：防止訓練初期預測震盪引發錯誤拓樸推斥力
  6. SpMV 引擎：O(|E|) 複雜度，百萬節點梯度計算壓縮至毫秒級別
"""

import numpy as np
import scipy.sparse as sp
import warnings
from typing import Optional, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# 輔助函式
# ──────────────────────────────────────────────────────────────────────────────

def _validate_graph_inputs(
    row_indices: np.ndarray,
    col_indices: np.ndarray,
    weights: np.ndarray,
    num_nodes: int,
) -> None:
    """驗證圖輸入的基本合法性。"""
    if len(row_indices) != len(col_indices) or len(row_indices) != len(weights):
        raise ValueError(
            f"row_indices ({len(row_indices)}), col_indices ({len(col_indices)}), "
            f"weights ({len(weights)}) 長度必須一致。"
        )
    if num_nodes <= 0:
        raise ValueError(f"num_nodes 必須為正整數，得到 {num_nodes}。")
    if len(row_indices) > 0:
        max_idx = max(row_indices.max(), col_indices.max())
        if max_idx >= num_nodes:
            raise ValueError(
                f"邊索引最大值 {max_idx} 超出 num_nodes={num_nodes} 範圍。"
            )
        if np.any(np.abs(weights) > 1.0 + 1e-6):
            warnings.warn(
                "部分邊權重絕對值超過 1.0，理論上符號邊應限制在 [-1, 1] 範圍。",
                UserWarning,
                stacklevel=3,
            )


# ──────────────────────────────────────────────────────────────────────────────
# 主引擎
# ──────────────────────────────────────────────────────────────────────────────

class LaplacianGradientEngine:
    """
    動態符號圖拉普拉斯梯度運算引擎 (DSL-Gradient Engine)
    ======================================================
    負責將圖結構的拓樸推斥力/拉力，轉化為 GBDT 可用的 Gradient 與 Hessian。

    數學流程（對應 JSON 規格 mathematical_formulation）：

      Stage 1 — 建構符號權重矩陣 W (shape: N×N, 值域 [-1, 1])
               正邊 (+1) = 同質共犯：拉力，鼓勵預測值靠近
               負邊 (-1) = 異質偽裝：推斥力，迫使預測值分離

      Stage 2 — 計算絕對度數 d̄_i = Σ_j |W_ij|
               避免同一節點的正負邊互相抵銷，保留真實結構張力

      Stage 3 — 建構符號拉普拉斯 L̄ = D̄ - W

      Stage 4 — 對稱正規化 L̃ = D̄^{-1/2} L̄ D̄^{-1/2}
               展開：L̃ = I - D̄^{-1/2} W D̄^{-1/2}
               特徵值壓縮至穩定區間，防止梯度爆炸

      Stage 5 — Hessian 對角近似：h = λ * diag(L̃) ≈ λ * 1  (無自環時)
               凸性防護：強制 h > 0，確保樹節點可分裂

      Stage 6 — SpMV 梯度推演：
               g_topo = λ * L̃ * f^(t-1)
                      = λ * (f^(t-1) - D̄^{-1/2} W D̄^{-1/2} f^(t-1))

    Parameters
    ----------
    row_indices : np.ndarray
        邊的起始節點索引 (int32/int64)。
    col_indices : np.ndarray
        邊的終止節點索引 (int32/int64)。
    weights : np.ndarray
        邊的符號權重，範圍 [-1, 1]，float32。
        正值 = 同質吸引邊，負值 = 異質排斥邊。
    num_nodes : int
        圖中節點總數 N。
    epsilon : float
        孤立節點度數下限，防止 D̄^{-1/2} 除以零。預設 1e-8。
    symmetrize : bool
        是否強制對稱化 W（無向圖應設 True）。預設 True。
    """

    def __init__(
        self,
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        weights: np.ndarray,
        num_nodes: int,
        epsilon: float = 1e-8,
        symmetrize: bool = True,
    ) -> None:
        row_indices = np.asarray(row_indices, dtype=np.int32)
        col_indices = np.asarray(col_indices, dtype=np.int32)
        weights     = np.asarray(weights,     dtype=np.float32)

        _validate_graph_inputs(row_indices, col_indices, weights, num_nodes)

        self.num_nodes  = num_nodes
        self.epsilon    = epsilon

        # ── Stage 1：建構符號權重 CSR 矩陣 W ──────────────────────────────
        W_raw = sp.csr_matrix(
            (weights, (row_indices, col_indices)),
            shape=(num_nodes, num_nodes),
            dtype=np.float32,
        )

        # 無向圖：強制對稱化，消除浮點非對稱雜訊
        # W_sym = (W + W^T) / 2，自環保持不變
        if symmetrize:
            W_raw = (W_raw + W_raw.T).multiply(0.5)

        self.W_csr: sp.csr_matrix = W_raw.tocsr()

        # ── Stage 2：計算絕對度數向量 d̄_i = Σ_j |W_ij| ───────────────────
        # 直接對 .data 取絕對值，避免重建矩陣
        W_abs = sp.csr_matrix(
            (np.abs(self.W_csr.data), self.W_csr.indices, self.W_csr.indptr),
            shape=(num_nodes, num_nodes),
            dtype=np.float32,
        )
        self.d_bar: np.ndarray = np.array(W_abs.sum(axis=1), dtype=np.float64).flatten()

        # ── Epsilon Padding：孤立節點防護 ─────────────────────────────────
        isolated_mask = self.d_bar < epsilon
        n_isolated    = isolated_mask.sum()
        if n_isolated > 0:
            warnings.warn(
                f"發現 {n_isolated} 個孤立節點（度數 < {epsilon}），"
                f"已注入 epsilon={epsilon} 防止除以零。",
                UserWarning,
                stacklevel=2,
            )
        self.d_bar[isolated_mask] = epsilon

        # ── Stage 4：對稱正規化拉普拉斯 L̃ = I - D̄^{-1/2} W D̄^{-1/2} ───
        # 拆成兩步以節省記憶體：先左乘 D̄^{-1/2}，再右乘 D̄^{-1/2}
        d_inv_sqrt          = np.power(self.d_bar, -0.5, dtype=np.float64)
        D_inv_sqrt          = sp.diags(d_inv_sqrt.astype(np.float32), format="csr")
        self.L_norm_part: sp.csr_matrix = (
            D_inv_sqrt.dot(self.W_csr).dot(D_inv_sqrt)
        )  # = D̄^{-1/2} W D̄^{-1/2}，存為 float32 CSR

        # ── Stage 5：Hessian 對角線 diag(L̃) = 1 - diag(D̄^{-1/2} W D̄^{-1/2}) ──
        # 無自環圖理論值為全 1；有自環時需明確計算
        diag_Lnorm_part: np.ndarray = self.L_norm_part.diagonal().astype(np.float32)
        raw_hessian_diag = 1.0 - diag_Lnorm_part  # = diag(L̃)

        # 凸性防護：若自環造成對角線 ≤ 0，強制下限為 epsilon
        # 確保任何 λ > 0 時 h_topo > 0，樹節點不會拒絕分裂
        clipped = np.where(raw_hessian_diag < epsilon, epsilon, raw_hessian_diag)
        if not np.allclose(raw_hessian_diag, clipped):
            warnings.warn(
                "Hessian 對角線含有 ≤ 0 的元素（可能由自環引起），"
                "已強制截斷至 epsilon 以維護凸性。",
                UserWarning,
                stacklevel=2,
            )
        self.hessian_diagonal: np.ndarray = clipped.astype(np.float32)

        # ── EMA 快取初始化 ─────────────────────────────────────────────────
        # 用於 update_ema_cache()，防止訓練初期預測震盪
        self._ema_cache: Optional[np.ndarray] = None

    # ──────────────────────────────────────────────────────────────────────────
    # 核心計算介面
    # ──────────────────────────────────────────────────────────────────────────

    def compute_topological_gradients(
        self,
        preds_lagged: np.ndarray,
        lambda_reg: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        極速 SpMV 拓樸梯度推演。

        公式推導（對應 JSON objective_function_derivation）：
          L_reg = (λ/2) * f^T * L̃ * f
          ∂L_reg/∂f = λ * L̃ * f
                    = λ * (I - D̄^{-1/2} W D̄^{-1/2}) * f
                    = λ * (f - L_norm_part * f)    ← 此處實作

        注意符號：GBDT 採用負梯度更新，推斥邊 (W_ij < 0) 會使
        L_norm_part * f 小於 f，導致 g_topo > 0，
        迫使樹將詐騙節點推往更高預測值，符合設計預期。

        Parameters
        ----------
        preds_lagged : np.ndarray, shape (N,)
            上一輪時間凍結的預測快取 f^(t-1)。
            建議使用 update_ema_cache() 取得穩定的 EMA 版本。
        lambda_reg : float
            當前動態正則化強度 λ（應 > 0）。

        Returns
        -------
        g_topo : np.ndarray, shape (N,), dtype float32
            拓樸一階梯度，直接疊加到 GBDT 基礎損失梯度。
        h_topo : np.ndarray, shape (N,), dtype float32
            拓樸二階導數（Hessian 對角近似），與基礎 Hessian 相加。
        """
        if lambda_reg <= 0:
            raise ValueError(f"lambda_reg 必須 > 0，得到 {lambda_reg}。")

        # 強制 float32，確保 SpMV 型別一致性
        f = np.ascontiguousarray(preds_lagged, dtype=np.float32)

        if f.shape[0] != self.num_nodes:
            raise ValueError(
                f"preds_lagged 長度 {f.shape[0]} 與 num_nodes {self.num_nodes} 不符。"
            )

        # ── SpMV：O(|E|) 稀疏矩陣向量乘法 ────────────────────────────────
        # L_norm_part * f = D̄^{-1/2} W D̄^{-1/2} * f
        spmv_result: np.ndarray = self.L_norm_part.dot(f)

        # g_topo = λ * L̃ * f = λ * (f - L_norm_part * f)
        g_topo = lambda_reg * (f - spmv_result)

        # h_topo = λ * diag(L̃)（已在 __init__ 完成凸性防護）
        h_topo = lambda_reg * self.hessian_diagonal

        # 強制 C-Contiguous float32（防止底層 C++ GBDT 引擎報錯）
        g_topo = np.ascontiguousarray(g_topo, dtype=np.float32)
        h_topo = np.ascontiguousarray(h_topo, dtype=np.float32)

        return g_topo, h_topo

    # ──────────────────────────────────────────────────────────────────────────
    # EMA 快取管理（對應 JSON engineering_decoupling_mechanisms.exponential_moving_average）
    # ──────────────────────────────────────────────────────────────────────────

    def update_ema_cache(
        self,
        current_preds: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        """
        以指數移動平均 (EMA) 更新時間凍結預測快取。

        公式：f_cache^(t) = α * f_current^(t) + (1-α) * f_cache^(t-1)

        設計目的：
          - 訓練初期 α 偏低（例如 0.3），舊快取主導，防止早期震盪誤導推斥方向。
          - 模型收斂後 α 拉高（例如 0.9），加重當前拓樸結構話語權。

        Parameters
        ----------
        current_preds : np.ndarray, shape (N,)
            當輪樹完成後的最新預測值 f^(t)。
        alpha : float
            EMA 係數，範圍 (0, 1]。

        Returns
        -------
        np.ndarray, shape (N,)
            更新後的 EMA 快取，可直接作為下一輪的 preds_lagged 傳入。
        """
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha 必須在 (0, 1] 範圍，得到 {alpha}。")

        f_curr = np.asarray(current_preds, dtype=np.float32)

        if self._ema_cache is None:
            # 第一輪：直接以當前預測初始化快取
            self._ema_cache = f_curr.copy()
        else:
            self._ema_cache = alpha * f_curr + (1.0 - alpha) * self._ema_cache

        return self._ema_cache.copy()

    def get_ema_cache(self) -> Optional[np.ndarray]:
        """回傳目前的 EMA 快取（若尚未初始化則回傳 None）。"""
        return None if self._ema_cache is None else self._ema_cache.copy()

    def reset_ema_cache(self) -> None:
        """清除 EMA 快取（跨 Fold 或重新訓練時呼叫）。"""
        self._ema_cache = None

    # ──────────────────────────────────────────────────────────────────────────
    # 診斷工具
    # ──────────────────────────────────────────────────────────────────────────

    def diagnostics(self) -> dict:
        """
        回傳引擎的內部統計資訊，用於監控圖結構健康狀態。

        Returns
        -------
        dict
            包含以下欄位：
            - num_nodes         : 節點數
            - num_edges         : 邊數（有向，含重複）
            - num_positive_edges: 吸引邊數（W > 0）
            - num_negative_edges: 排斥邊數（W < 0）
            - isolated_nodes    : 孤立節點數（d̄ = epsilon）
            - d_bar_stats       : 絕對度數統計 (min/mean/max)
            - hessian_stats     : Hessian 對角線統計 (min/mean/max)
            - is_symmetric      : L_norm_part 是否對稱（數值檢驗）
            - ema_initialized   : EMA 快取是否已初始化
        """
        data = self.W_csr.data
        n_pos = int((data > 0).sum())
        n_neg = int((data < 0).sum())
        n_iso = int((self.d_bar <= self.epsilon).sum())

        # 數值對稱性檢驗（取最大非對稱偏差）
        diff = self.L_norm_part - self.L_norm_part.T
        max_asymmetry = np.abs(diff.data).max() if diff.nnz > 0 else 0.0

        return {
            "num_nodes":          self.num_nodes,
            "num_edges":          self.W_csr.nnz,
            "num_positive_edges": n_pos,
            "num_negative_edges": n_neg,
            "isolated_nodes":     n_iso,
            "d_bar_stats": {
                "min":  float(self.d_bar.min()),
                "mean": float(self.d_bar.mean()),
                "max":  float(self.d_bar.max()),
            },
            "hessian_stats": {
                "min":  float(self.hessian_diagonal.min()),
                "mean": float(self.hessian_diagonal.mean()),
                "max":  float(self.hessian_diagonal.max()),
            },
            "max_asymmetry":  float(max_asymmetry),
            "is_symmetric":   max_asymmetry < 1e-5,
            "ema_initialized": self._ema_cache is not None,
        }


# ──────────────────────────────────────────────────────────────────────────────
# GBDT 自定義目標函數整合範例（LightGBM 介面）
# ──────────────────────────────────────────────────────────────────────────────

class DSLObjective:
    """
    DSL-Gradient Engine 與 LightGBM 自定義目標函數的整合包裝器。

    使用方式：
        engine = LaplacianGradientEngine(rows, cols, w, N)
        dsl_obj = DSLObjective(engine, lambda_schedule=lambda t: 0.1 * t / 100)

        model = lgb.train(
            params,
            train_data,
            fobj=dsl_obj.objective,
            num_boost_round=100,
        )

    Parameters
    ----------
    engine : LaplacianGradientEngine
        已初始化的梯度引擎。
    lambda_schedule : callable
        接受當前輪次 t（int），回傳 λ 值的函式。
        例如線性預熱：lambda t: min(0.1 * t / 50, 0.5)
    ema_alpha_schedule : callable
        接受當前輪次 t，回傳 EMA α 值。
        例如隨收斂加速：lambda t: min(0.3 + 0.007 * t, 0.9)
    focal_gamma : float
        Focal Loss 的 γ 參數（處理極端類別不平衡）。預設 2.0。
    """

    def __init__(
        self,
        engine: LaplacianGradientEngine,
        lambda_schedule=None,
        ema_alpha_schedule=None,
        focal_gamma: float = 2.0,
    ) -> None:
        self.engine           = engine
        self.lambda_schedule  = lambda_schedule  or (lambda t: 0.1)
        self.ema_alpha_schedule = ema_alpha_schedule or (lambda t: 0.5)
        self.focal_gamma      = focal_gamma
        self._round           = 0

    def _focal_loss_grad_hess(
        self,
        preds: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        二元 Focal Loss 的一階梯度與二階導數。
        公式：FL(p) = -α(1-p)^γ * log(p)（此處省略 α，交由 is_unbalance 處理）
        """
        # sigmoid
        p = 1.0 / (1.0 + np.exp(-preds.astype(np.float64)))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)

        gamma = self.focal_gamma
        # dFL/d(logit) = (1-p)^γ * (γ*p*log(p) + p - 1) ... 展開後：
        focal_weight = (1.0 - p) ** gamma
        g_focal = focal_weight * (gamma * p * np.log(p) + p - labels * (1.0 + gamma * np.log(1.0 - p + 1e-10) * p))
        # Hessian 近似（二階泰勒展開）
        h_focal = np.maximum(
            focal_weight * p * (1.0 - p) * (1.0 + gamma * (1.0 - 2.0 * p)),
            1e-6,
        )
        return g_focal.astype(np.float32), h_focal.astype(np.float32)

    def objective(
        self,
        preds: np.ndarray,
        train_data,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        LightGBM fobj 介面。

        流程：
          1. 計算 Focal Loss 基礎梯度/Hessian
          2. 以 EMA 更新預測快取
          3. 計算拓樸梯度/Hessian
          4. 疊加回傳
        """
        labels = train_data.get_label()
        t = self._round
        self._round += 1

        # 基礎損失
        g_focal, h_focal = self._focal_loss_grad_hess(preds, labels)

        # EMA 更新與拓樸梯度
        alpha     = self.ema_alpha_schedule(t)
        lambda_t  = self.lambda_schedule(t)
        f_lagged  = self.engine.update_ema_cache(preds, alpha)
        g_topo, h_topo = self.engine.compute_topological_gradients(f_lagged, lambda_t)

        # 疊加：總梯度 = 基礎 + 拓樸
        g_total = g_focal + g_topo
        h_total = h_focal + h_topo

        return g_total, h_total


# ──────────────────────────────────────────────────────────────────────────────
# 快速驗證 (Smoke Test)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=" * 65)
    print("DSL-Gradient Engine — Smoke Test")
    print("=" * 65)

    rng = np.random.default_rng(42)
    N   = 2_000        # 節點數
    E   = 12_000       # 邊數

    # 隨機邊（模擬詐騙網路：70% 異質負邊，30% 同質正邊）
    rows_raw = rng.integers(0, N, E)
    cols_raw = rng.integers(0, N, E)
    mask     = rows_raw != cols_raw          # 移除自環
    rows_raw, cols_raw = rows_raw[mask], cols_raw[mask]
    sign     = rng.choice([-1.0, 1.0], size=len(rows_raw), p=[0.7, 0.3])
    w_raw    = sign.astype(np.float32)

    print(f"\n圖規模：{N:,} 節點，{len(rows_raw):,} 邊")
    print(f"正邊（同質吸引）：{(sign > 0).sum():,}，負邊（異質排斥）：{(sign < 0).sum():,}\n")

    # 建構引擎
    engine = LaplacianGradientEngine(rows_raw, cols_raw, w_raw, N)

    # 診斷
    diag = engine.diagnostics()
    for k, v in diag.items():
        print(f"  {k:25s}: {v}")

    # 模擬 3 輪 GBDT 訓練
    print("\n─── 模擬 3 輪 GBDT 訓練 ───")
    preds = rng.standard_normal(N).astype(np.float32) * 0.1

    for t in range(3):
        alpha    = min(0.3 + 0.1 * t, 0.9)
        lambda_t = 0.05 * (t + 1)

        f_lagged       = engine.update_ema_cache(preds, alpha)
        g_topo, h_topo = engine.compute_topological_gradients(f_lagged, lambda_t)

        # 模擬 preds 更新
        preds = preds - 0.1 * g_topo / (h_topo + 1e-6)

        print(
            f"  Round {t+1:2d} | λ={lambda_t:.3f} | α={alpha:.2f} | "
            f"g_topo [min={g_topo.min():.4f}, max={g_topo.max():.4f}] | "
            f"h_topo [min={h_topo.min():.4f}, max={h_topo.max():.4f}]"
        )

    print("\n✓ Smoke Test 通過\n")
    sys.exit(0)