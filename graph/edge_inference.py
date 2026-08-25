"""
graph/edge_inference.py
=======================
邊符號的**來源**作為一個 ablation 軸。

Phase 1 的 `SignedWeightBuilder` 只提供一種來源：特徵餘弦 + 專家覆寫。
但「符號從哪裡來」本身是一個值得比較的維度，而且三種來源的性質完全不同：

| 來源 | 訊號強度 | 覆蓋率 | 洩漏風險 |
|---|---|---|---|
| `label` | 強（直接用標籤） | 低（兩端都須有訓練標籤） | 需時間防護 |
| `cosine_percentile` | 弱 | 全部邊 | 無 |
| `hybrid` | 強處強、弱處弱 | 全部邊 | 需時間防護 |

**label 來源的洩漏防護必須寫死在這裡**：一條邊只有在**兩個端點都屬於訓練集**
時才能用標籤定符號。這與 φ₇ 是同一道閘門（`m_train` 是唯一合法來源），
差別只在 φ₇ 作用於節點、這裡作用於邊。

參考實作用「節點出生時間 ≤ train_end」作為防護。本實作改用 `m_train` 遮罩，
因為那才是專案裡唯一被稽核過的訓練集定義 —— 出生時間早於 `train_end`
的節點仍可能因為標籤不可監督（DGraph-Fin 的類別 2/3）而不在訓練集中。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp


class BaseEdgeSignSource(ABC):
    """由端點資訊產生對齊 CSR 位置的邊權重，值域 [-1, +1]。"""

    @abstractmethod
    def infer(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def report(self, w: np.ndarray) -> Dict[str, Any]:
        ...

    def name(self) -> str:
        return self.__class__.__name__


# ==========================================================================
class LabelSignSource(BaseEdgeSignSource):
    """
    跨類別邊 → −1，同類別邊 → +1，其餘 → `default_value`。

    **只有兩端都在訓練集中的邊才適用。** 這一條不是可設定的選項。

    注意 `default_value` 的選擇會決定整張圖的性質：設為 +1 時，
    絕大多數邊變成吸引邊而負邊極少（參考實作的 M2 即為此設定，
    其負邊比例通常 < 1%），此時符號機制近乎惰性；
    設為 0 則使無標籤邊完全不施力，是更保守也更誠實的預設。
    """

    def __init__(self, labels: np.ndarray, m_train: np.ndarray,
                 pos_value: float = 1.0, neg_value: float = -1.0,
                 default_value: float = 0.0) -> None:
        self.labels = np.asarray(labels)
        self.m_train = np.asarray(m_train, dtype=bool)
        self.pos_value = float(pos_value)
        self.neg_value = float(neg_value)
        self.default_value = float(default_value)
        self._audit: Dict[str, Any] = {}

    def infer(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        w = np.full(rows.shape[0], self.default_value, dtype=np.float32)
        eligible = (self.m_train[rows] & self.m_train[cols]
                    & np.isin(self.labels[rows], (0, 1))
                    & np.isin(self.labels[cols], (0, 1)))
        cross = eligible & (self.labels[rows] != self.labels[cols])
        same = eligible & (self.labels[rows] == self.labels[cols])
        w[cross] = self.neg_value
        w[same] = self.pos_value
        self._audit = {"eligible": int(eligible.sum()),
                       "cross": int(cross.sum()), "same": int(same.sum()),
                       "default": int((~eligible).sum())}
        return w

    def report(self, w: np.ndarray) -> Dict[str, Any]:
        n = w.shape[0]
        return {"source": self.name(), **self._audit,
                "coverage": self._audit.get("eligible", 0) / max(n, 1),
                "negative_ratio": float(np.mean(w < 0)),
                "default_value": self.default_value,
                "leakage_gate": "兩端點都必須落在 splits.npz 的 m_train 中"}


# ==========================================================================
class CosinePercentileSignSource(BaseEdgeSignSource):
    """
    `w = tanh(κ (cos − τ_p))`，`τ_p` 為訓練快照上餘弦分佈的第 p 百分位。

    這是 Phase 1 的 `cos_shift` 的完整版本。要講清楚的一點：
    **啟用位移時 `p` 直接等於目標負邊比例**，這是一個很強的先驗，
    等於宣告「我知道大約有多少比例的邊是異質的」。
    論文中若採用，必須說明 `p` 的依據；否則應維持 `enabled = false`，
    讓符號完全由置中後的餘弦幾何決定。

    `τ_p` 在訓練快照上估計後**凍結**，套用於三個 phase。
    """

    def __init__(self, X: np.ndarray, percentile: float = 25.0,
                 kappa: float = 2.0, eps: float = 1e-8,
                 frozen_tau: Optional[float] = None) -> None:
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.norms = np.sqrt(np.einsum("ij,ij->i", self.X, self.X,
                                       dtype=np.float32)).astype(np.float32)
        self.percentile = float(percentile)
        self.kappa = float(kappa)
        self.eps = float(eps)
        self.tau: Optional[float] = frozen_tau
        self._cos: Optional[np.ndarray] = None

    def _cosine(self, rows: np.ndarray, cols: np.ndarray,
                chunk: int = 1_000_000) -> np.ndarray:
        out = np.empty(rows.shape[0], dtype=np.float32)
        for s in range(0, rows.shape[0], chunk):
            e = min(s + chunk, rows.shape[0])
            r, c = rows[s:e], cols[s:e]
            dot = np.einsum("ij,ij->i", self.X[r], self.X[c], dtype=np.float32)
            out[s:e] = np.clip(dot / (self.norms[r] * self.norms[c] + self.eps),
                               -1.0, 1.0)
        return out

    def infer(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        cos = self._cosine(rows, cols)
        self._cos = cos
        if self.tau is None:                       # 只在訓練快照上估一次
            self.tau = float(np.percentile(cos, self.percentile))
        return np.tanh(self.kappa * (cos - np.float32(self.tau))).astype(np.float32)

    def report(self, w: np.ndarray) -> Dict[str, Any]:
        c = self._cos
        return {"source": self.name(), "percentile": self.percentile,
                "tau": self.tau, "kappa": self.kappa,
                "cosine_quantiles": {q: float(np.percentile(c, q))
                                     for q in (1, 25, 50, 75, 99)} if c is not None else None,
                "negative_ratio": float(np.mean(w < 0)),
                "caveat": "啟用位移時 percentile 直接等於目標負邊比例，是很強的先驗。"}


# ==========================================================================
class HybridSignSource(BaseEdgeSignSource):
    """
    以餘弦為底、以標籤覆寫：`w = label_sign` 若該邊合格，否則 `w = tanh(κ(cos − τ))`。

    這是三者中訊號最強的，也是最需要小心的：標籤覆寫的邊會攜帶
    訓練標籤的資訊進入圖結構，因此**它產生的圖只能用於訓練期的正則化，
    不能用來抽取推論時的描述子**。本專案的分層剛好使這件事自動成立：
    `L̃` 只由訓練快照建立且 read-only，而 `Φ` 依 phase 各自抽取。
    若要把 hybrid 用於 `Φ`，必須另外論證。
    """

    def __init__(self, cosine: CosinePercentileSignSource,
                 label: LabelSignSource) -> None:
        self.cosine = cosine
        self.label = label
        self._n_override = 0

    def infer(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        w = self.cosine.infer(rows, cols)
        lab = self.label.infer(rows, cols)
        override = lab != self.label.default_value
        w[override] = lab[override]
        self._n_override = int(override.sum())
        return w

    def report(self, w: np.ndarray) -> Dict[str, Any]:
        return {"source": self.name(),
                "label_overridden_edges": self._n_override,
                "override_ratio": self._n_override / max(w.shape[0], 1),
                "cosine": self.cosine.report(w),
                "label": self.label.report(w),
                "negative_ratio": float(np.mean(w < 0)),
                "restriction": ("含標籤覆寫的圖只可用於訓練期正則化，"
                                "不得用於抽取推論時的描述子。")}


# ==========================================================================
SIGN_SOURCE_REGISTRY = {
    "cosine_percentile": CosinePercentileSignSource,
    "label": LabelSignSource,
    "hybrid": HybridSignSource,
}


def expand_csr_endpoints(csr: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray]:
    """由 CSR 展開端點對，順序即 CSR 非零元的順序（不依賴任何排序假設）。"""
    n = csr.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(csr.indptr))
    return rows, csr.indices


def apply_sign_source(csr: sp.csr_matrix, source: BaseEdgeSignSource
                      ) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
    """在快照 CSR 的位置順序上生成權重，結構不變、只換 data。"""
    rows, cols = expand_csr_endpoints(csr)
    w = source.infer(rows, cols)
    if not np.all(np.isfinite(w)):
        raise AssertionError(f"{source.name()} 產生了非有限的權重。")
    if w.size and (w.min() < -1 - 1e-6 or w.max() > 1 + 1e-6):
        raise AssertionError(f"{source.name()} 的權重超出 [-1,+1]："
                             f"[{w.min()}, {w.max()}]")
    out = sp.csr_matrix((w.astype(np.float32), csr.indices.copy(), csr.indptr.copy()),
                        shape=csr.shape)
    return out, source.report(w)
