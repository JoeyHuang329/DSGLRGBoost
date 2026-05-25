"""
laplacian_engine_v1.py (LEGACY)
================================
原本位於 utils/laplacian_engine.py 的孤兒實作（系統中無人 import）。
新架構請改用：
    models.DS60_engine_base.BaseLaplacianEngine
    models.DS61_engine_single.SingleChannelEngine
    models.DS62_engine_dual.DualChannelEngine

保留此檔僅為歷史對照與必要時的回退測試。
"""

import numpy as np
import scipy.sparse as sp
import warnings
from typing import Optional, Tuple


def _validate_graph_inputs(row_indices, col_indices, weights, num_nodes):
    if len(row_indices) != len(col_indices) or len(row_indices) != len(weights):
        raise ValueError("row/col/weights 長度必須一致")
    if num_nodes <= 0:
        raise ValueError(f"num_nodes 必須為正整數，得到 {num_nodes}")
    if len(row_indices) > 0:
        max_idx = max(row_indices.max(), col_indices.max())
        if max_idx >= num_nodes:
            raise ValueError(f"邊索引最大值 {max_idx} 超出 num_nodes={num_nodes} 範圍")
        if np.any(np.abs(weights) > 1.0 + 1e-6):
            warnings.warn("部分邊權重絕對值超過 1.0", UserWarning, stacklevel=3)


class LaplacianGradientEngine:
    """單通道符號 Laplacian 引擎（legacy）。"""

    def __init__(self, row_indices, col_indices, weights, num_nodes,
                 epsilon=1e-8, symmetrize=True):
        row_indices = np.asarray(row_indices, dtype=np.int32)
        col_indices = np.asarray(col_indices, dtype=np.int32)
        weights     = np.asarray(weights,     dtype=np.float32)
        _validate_graph_inputs(row_indices, col_indices, weights, num_nodes)

        self.num_nodes = num_nodes
        self.epsilon   = epsilon

        W_raw = sp.csr_matrix(
            (weights, (row_indices, col_indices)),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        if symmetrize:
            W_raw = (W_raw + W_raw.T).multiply(0.5)
        self.W_csr = W_raw.tocsr()

        W_abs = sp.csr_matrix(
            (np.abs(self.W_csr.data), self.W_csr.indices, self.W_csr.indptr),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        self.d_bar = np.array(W_abs.sum(axis=1), dtype=np.float64).flatten()
        self.d_bar[self.d_bar < epsilon] = epsilon

        d_inv_sqrt = np.power(self.d_bar, -0.5, dtype=np.float64)
        D_inv_sqrt = sp.diags(d_inv_sqrt.astype(np.float32), format="csr")
        self.L_norm_part = D_inv_sqrt.dot(self.W_csr).dot(D_inv_sqrt)

        diag_part = self.L_norm_part.diagonal().astype(np.float32)
        raw_h = 1.0 - diag_part
        self.hessian_diagonal = np.where(raw_h < epsilon, epsilon, raw_h).astype(np.float32)
        self._ema_cache: Optional[np.ndarray] = None

    def compute_topological_gradients(self, preds_lagged, lambda_reg):
        if lambda_reg <= 0:
            raise ValueError(f"lambda_reg 必須 > 0，得到 {lambda_reg}")
        f = np.ascontiguousarray(preds_lagged, dtype=np.float32)
        spmv = self.L_norm_part.dot(f)
        g_topo = lambda_reg * (f - spmv)
        h_topo = lambda_reg * self.hessian_diagonal
        return (np.ascontiguousarray(g_topo, dtype=np.float32),
                np.ascontiguousarray(h_topo, dtype=np.float32))

    def update_ema_cache(self, current_preds, alpha):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha 必須在 (0, 1]，得到 {alpha}")
        f = np.asarray(current_preds, dtype=np.float32)
        if self._ema_cache is None:
            self._ema_cache = f.copy()
        else:
            self._ema_cache = alpha * f + (1.0 - alpha) * self._ema_cache
        return self._ema_cache.copy()

    def reset_ema_cache(self):
        self._ema_cache = None
