"""
DS60_engine_base.py — Laplacian 引擎抽象基類
=============================================
所有 DSL 拓樸梯度引擎的共同介面。

設計動機：
  Single channel 與 Dual channel 引擎在 SpMV 結構上完全不同
  （Single 用一個 W、Dual 拆 W_pos / W_neg），但兩者的：
    - EMA 預測快取邏輯
    - 全圖 caching 機制
    - 診斷介面
  完全一致 — 提取到 base 避免重複。
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any

import numpy as np
import warnings


def _validate_graph_inputs(
    row_indices: np.ndarray,
    col_indices: np.ndarray,
    weights: np.ndarray,
    num_nodes: int,
) -> None:
    """所有引擎共用的輸入驗證。"""
    if len(row_indices) != len(col_indices) or len(row_indices) != len(weights):
        raise ValueError(
            f"row/col/weights 長度必須一致："
            f"{len(row_indices)} / {len(col_indices)} / {len(weights)}"
        )
    if num_nodes <= 0:
        raise ValueError(f"num_nodes 必須為正整數，得到 {num_nodes}")
    if len(row_indices) > 0:
        max_idx = max(row_indices.max(), col_indices.max())
        if max_idx >= num_nodes:
            raise ValueError(
                f"邊索引最大值 {max_idx} 超出 num_nodes={num_nodes} 範圍"
            )
        if np.any(np.abs(weights) > 1.0 + 1e-6):
            warnings.warn(
                "部分邊權重絕對值超過 1.0，符號邊應限制在 [-1, 1]",
                UserWarning, stacklevel=3,
            )


class BaseLaplacianEngine(ABC):
    """
    Laplacian 拓樸梯度引擎抽象基類。

    子類需實作：
        - compute_topological_gradients(preds_lagged, **lambdas) -> (g, h)
        - diagnostics() -> dict

    Base 提供：
        - update_ema_cache / reset_ema_cache / get_ema_cache（共用快取邏輯）

    所有子類建構子應接受：
        row_indices, col_indices, weights, num_nodes, epsilon, symmetrize
    並負責輸入驗證（呼叫 _validate_graph_inputs）。
    """

    num_nodes: int
    epsilon:   float

    def __init__(self, num_nodes: int, epsilon: float = 1e-8) -> None:
        self.num_nodes = int(num_nodes)
        self.epsilon   = float(epsilon)
        self._ema_cache: Optional[np.ndarray] = None

    # ── 子類必須實作 ─────────────────────────────────────────────────
    @abstractmethod
    def compute_topological_gradients(
        self,
        preds_lagged: np.ndarray,
        **lambdas: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        回傳 (g_topo, h_topo)，皆為 shape (num_nodes,) float32。
        各子類自行決定 **lambdas 接受的 key：
            SingleChannelEngine: lambda_reg
            DualChannelEngine:   lambda_pos, lambda_neg
        """
        ...

    @abstractmethod
    def diagnostics(self) -> Dict[str, Any]:
        """回傳引擎內部狀態的可序列化字典。"""
        ...

    # ── 共用的 EMA 快取邏輯 ──────────────────────────────────────────
    def update_ema_cache(self, current_preds: np.ndarray, alpha: float) -> np.ndarray:
        """
        f_cache^(t) = α * f_current^(t) + (1-α) * f_cache^(t-1)
        """
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha 必須在 (0, 1]，得到 {alpha}")
        f = np.asarray(current_preds, dtype=np.float32)
        if f.shape[0] != self.num_nodes:
            raise ValueError(
                f"current_preds 長度 {f.shape[0]} 與 num_nodes {self.num_nodes} 不符"
            )
        if self._ema_cache is None:
            self._ema_cache = f.copy()
        else:
            self._ema_cache = alpha * f + (1.0 - alpha) * self._ema_cache
        return self._ema_cache.copy()

    def get_ema_cache(self) -> Optional[np.ndarray]:
        return None if self._ema_cache is None else self._ema_cache.copy()

    def reset_ema_cache(self) -> None:
        """跨 fold 或重新訓練前呼叫。"""
        self._ema_cache = None
