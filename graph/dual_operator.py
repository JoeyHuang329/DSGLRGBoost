"""
graph/dual_operator.py
======================
雙通道有號 Laplacian（方法文件 §V-D 的 dual-channel 變體）。

**動機**

單通道把正負邊放在同一個絕對度數 `d̄ = Σ|W|` 下歸一化，於是每一條排斥邊
都被它所觸及節點的「人氣」衰減：固定遠端點，一個有三十條正邊的節點
會把它唯一的負邊衰減 `√31 ≈ 5.6` 倍，而一個沒有正邊的節點不會。
**衰減是節點相依的，沒有任何全域係數能把它拉平。**

雙通道把有號圖拆成兩個子圖，各自用自己的度數歸一化：

    W⁺ = max(W, 0)                 W⁻ = max(−W, 0)
    L̃± = I − (D±)^{−1/2} W± (D±)^{−1/2}
    R(f) = (λ_pos/2)·fᵀL̃₊f  −  (λ_neg/2)·fᵀL̃₋f

吸引項相加、排斥項**相減**。梯度 `λ_pos L̃₊f − λ_neg L̃₋f`，
每個通道一次稀疏矩陣向量積。

**兩個必須寫進論文的性質**

1. 減去負通道的 Dirichlet 能量使懲罰項**平移不變**：一條邊要求分離，
   但不規定分離的中心在哪裡。因此該通道不需要顯式的先驗中心。
2. 同一個選擇使懲罰項**非凸且下方無界**（任何 `λ_neg > 0`）。
   訓練的有限性靠常數曲率形成的隱式信賴域、係數暖啟動、延遲快取與早停共同維持。

**給 booster 的曲率必須用正的代理 `λ_pos + λ_neg`。**
無自環時正規化對角為 1，真實對角曲率是常數 `λ_pos − λ_neg`，
在 `λ_neg > λ_pos` 時為負，Newton 步進學習器無法接受。

**與參考實作的三處差異**（見 `docs/雙通道整併規劃.md` 第 2 節）

- 度數保護用**偽逆 + 度數地板**，不是 `d[d < ε] = ε`。
  後者在 `ε = 1e-8` 時使孤立節點的 `d^{-1/2}` 放大 10⁴ 倍。
- 對稱化採 `W ← ½(W + Wᵀ)`（`symmetrize_w`），與單通道運算子一致，
  使 Theorem 1、Theorem 2、Eq.(14) 與 unsigned 對照四項同時成立。
- 孤立於某通道的節點取嚴格 Moore–Penrose 語義：該通道對它不施力。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from .config import LaplacianConfig
from .constants import DEGREE_FLOOR, TRUE_ZERO_EPS


@dataclass
class DualChannelLaplacian:
    L_pos: sp.csr_matrix
    L_neg: sp.csr_matrix
    d_pos: np.ndarray
    d_neg: np.ndarray
    s_pos: np.ndarray
    s_neg: np.ndarray
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def gradient(self, f: np.ndarray, lam_pos: float, lam_neg: float) -> np.ndarray:
        """λ_pos L̃₊f − λ_neg L̃₋f，每通道一次 SpMV。"""
        out = np.zeros(f.shape[0], dtype=np.float64)
        if lam_pos:
            out += lam_pos * (self.L_pos @ f)
        if lam_neg:
            out -= lam_neg * (self.L_neg @ f)
        return out

    def curvature(self, lam_pos: float, lam_neg: float) -> np.ndarray:
        """
        正的曲率代理 `λ_pos·diag(L̃₊) + λ_neg·diag(L̃₋)`。

        注意這**不是**真實的對角曲率（那是 `λ_pos − λ_neg`，可為負），
        而是刻意取的正代理，作用相當於葉輸出上的常數 ℓ2 阻尼。
        所有結構訊號都從梯度進入。
        """
        return (lam_pos * self.L_pos.diagonal()
                + lam_neg * self.L_neg.diagonal()).astype(np.float64)


class DualChannelOperator:
    """由有號 CSR 建立雙通道運算子。"""

    def __init__(self, config: Optional[LaplacianConfig] = None,
                 true_zero_eps: float = TRUE_ZERO_EPS,
                 degree_floor: float = DEGREE_FLOOR,
                 symmetrize: bool = True) -> None:
        self.cfg = config
        self.true_zero_eps = float(config.true_zero_eps if config else true_zero_eps)
        self.degree_floor = float(config.degree_floor if config else degree_floor)
        self.symmetrize = symmetrize

    # ------------------------------------------------------------------
    def _channel(self, W: sp.csr_matrix, name: str) -> Tuple[sp.csr_matrix, np.ndarray,
                                                             np.ndarray, Dict[str, Any]]:
        """單一（非負權重）通道的度數歸一化與 L̃ = I − D^{-1/2} W D^{-1/2}。"""
        n = W.shape[0]
        d = np.asarray(W.sum(axis=1), dtype=np.float64).ravel()

        # 偽逆 + 度數地板：與單通道運算子完全一致的兩分支
        s = np.zeros(n, dtype=np.float64)
        valid = d > self.true_zero_eps
        s[valid] = np.power(np.maximum(d[valid], self.degree_floor), -0.5)
        if s.size and (s.max() > 1.0 + 1e-6 or s.min() < 0.0):
            raise AssertionError(
                f"[{name}] Eq.(10) 違反：s 落在 [{s.min()}, {s.max()}]，不在 [0,1]。")

        # L̃ = I − S W S，以顯式 COO 組裝以保留結構（同單通道的作法）
        rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(W.indptr))
        cols = W.indices
        vals = -(W.data.astype(np.float64) * s[rows] * s[cols])
        r = np.concatenate([np.arange(n, dtype=np.int32), rows])
        c = np.concatenate([np.arange(n, dtype=np.int32), cols])
        # 孤立節點的對角取 0（Moore–Penrose：該通道不施力）
        diag = np.where(valid, 1.0, 0.0)
        v = np.concatenate([diag, vals])
        L = sp.coo_matrix((v.astype(np.float32), (r, c)), shape=(n, n)).tocsr()
        L.sort_indices()

        info = {
            "edges": int(np.count_nonzero(W.data)),
            "nodes_with_degree": int(valid.sum()),
            "isolated_in_channel": int(n - valid.sum()),
            "degree_mean": float(d.mean()),
            "degree_mean_over_valid": float(d[valid].mean()) if valid.any() else 0.0,
            "nodes_below_degree_floor": int(np.sum(valid & (d < self.degree_floor))),
            "diag_mean_over_valid": (float(L.diagonal()[valid].mean())
                                     if valid.any() else 0.0),
        }
        return L, d, s, info

    # ------------------------------------------------------------------
    def build(self, W_signed: sp.csr_matrix) -> DualChannelLaplacian:
        n = W_signed.shape[0]
        W = W_signed.copy()
        W.sort_indices()
        if self.symmetrize:
            W = ((W + W.T) * 0.5).tocsr()
            W.sort_indices()

        idx, ptr, shape = W.indices, W.indptr, W.shape
        # 共用 indices / indptr、只換 data 的兩個視圖。
        # **不呼叫 eliminate_zeros**：那會改寫結構，使兩個通道的 CSR 佈局分歧，
        # 而 _channel 內以 np.repeat(indptr) 展開列索引時依賴結構與 data 對齊。
        # 顯式零不影響度數與 SpMV，只多佔一點記憶體。
        W_pos = sp.csr_matrix((np.maximum(W.data, 0.0).astype(np.float32),
                               idx.copy(), ptr.copy()), shape=shape)
        W_neg = sp.csr_matrix((np.maximum(-W.data, 0.0).astype(np.float32),
                               idx.copy(), ptr.copy()), shape=shape)

        L_pos, d_pos, s_pos, info_pos = self._channel(W_pos, "pos")
        L_neg, d_neg, s_neg, info_neg = self._channel(W_neg, "neg")

        n_pos = int(np.count_nonzero(W_pos.data))
        n_neg = int(np.count_nonzero(W_neg.data))
        diag: Dict[str, Any] = {
            "operator": "dual_channel",
            "symmetrized": self.symmetrize,
            "degree_floor": self.degree_floor,
            "true_zero_eps": self.true_zero_eps,
            "positive_channel": info_pos,
            "negative_channel": info_neg,
            "negative_edge_ratio": n_neg / max(n_pos + n_neg, 1),
            "E_tot": float(np.abs(W.data).sum(dtype=np.float64)),
            "nodes_in_neither_channel": int(np.sum((d_pos <= self.true_zero_eps)
                                                   & (d_neg <= self.true_zero_eps))),
            "nodes_in_both_channels": int(np.sum((d_pos > self.true_zero_eps)
                                                 & (d_neg > self.true_zero_eps))),
        }

        # 單通道下被稀釋、雙通道下被還原的節點：這是本變體存在的理由
        diluted = (d_neg > self.true_zero_eps) & (d_pos > 5 * d_neg)
        diag["nodes_whose_repulsion_was_diluted"] = int(diluted.sum())
        diag["dilution_note"] = (
            "在單通道下，這些節點的排斥邊被自身的正邊人氣以 √(d̄/d⁻) 衰減；"
            "雙通道使每個通道以自己的度數歸一化，衰減因此消失。")

        return DualChannelLaplacian(L_pos=L_pos, L_neg=L_neg, d_pos=d_pos, d_neg=d_neg,
                                    s_pos=s_pos, s_neg=s_neg, diagnostics=diag)


# ==========================================================================
def verify_translation_invariance(op: DualChannelLaplacian, n: int,
                                  lam_pos: float, lam_neg: float,
                                  seed: int = 0) -> Dict[str, Any]:
    """
    減法式排斥的核心性質：負通道對常數平移不變。

    對稱且無孤立節點時 `L̃₋ 1 = 0`，因此 `f → f + c1` 不改變負通道的能量。
    正通道同理。兩者合起來使**整個雙通道懲罰對常數平移不變** ——
    這正是它不需要顯式先驗中心 μ 的原因，也是它與單通道
    （其 `1 ∉ ker(L̄)`，必須顯式決定 μ）的關鍵分野。
    """
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(n)
    c = 3.7
    g0 = op.gradient(f, lam_pos, lam_neg)
    g1 = op.gradient(f + c, lam_pos, lam_neg)
    drift = float(np.max(np.abs(g1 - g0)))
    ones = np.ones(n)
    return {
        "max_gradient_drift_under_shift": drift,
        "L_pos_times_one_max": float(np.max(np.abs(op.L_pos @ ones))),
        "L_neg_times_one_max": float(np.max(np.abs(op.L_neg @ ones))),
        "note": ("孤立於某通道的節點其對角被設為 0，該列的行和自然為 0；"
                 "有度數的節點則因 I − D^{-1/2}WD^{-1/2} 的列和為 "
                 "1 − Σ_u √(d_u/d_v)·w/d_v 而不必然為零，"
                 "因此平移不變性在有向或非正則圖上只是近似。"),
    }
