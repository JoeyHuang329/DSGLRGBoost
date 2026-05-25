"""
DS61_engine_single.py — 單通道符號 Laplacian 引擎
==================================================
數學形式：
    W         : 符號權重矩陣，值域 [-1, 1]
    d̄_i       : 絕對度數 = Σ_j |W_ij|（避免正負邊互相抵銷）
    L̃         : 對稱正規化拉普拉斯 = I - D̄^{-1/2} W D̄^{-1/2}

    g_topo = λ · L̃ · f = λ · (f - L_norm_part · f)
    h_topo = λ · diag(L̃)
"""

import numpy as np
import scipy.sparse as sp
from typing import Tuple, Dict, Any

from models.DS60_engine_base import BaseLaplacianEngine, _validate_graph_inputs


class SingleChannelEngine(BaseLaplacianEngine):
    """
    單通道符號 Laplacian 引擎。
    所有正負邊在「絕對度數」下共同歸一化。
    若你的負邊比例極小（< 5%），實作上會被正邊稀釋——這時改用 DualChannelEngine。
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
        super().__init__(num_nodes=num_nodes, epsilon=epsilon)

        row_indices = np.asarray(row_indices, dtype=np.int32)
        col_indices = np.asarray(col_indices, dtype=np.int32)
        weights     = np.asarray(weights,     dtype=np.float32)
        _validate_graph_inputs(row_indices, col_indices, weights, num_nodes)

        # 建符號權重 CSR
        W_raw = sp.csr_matrix(
            (weights, (row_indices, col_indices)),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        if symmetrize:
            W_raw = (W_raw + W_raw.T).multiply(0.5)
        self.W_csr = W_raw.tocsr()

        # 絕對度數
        W_abs = sp.csr_matrix(
            (np.abs(self.W_csr.data), self.W_csr.indices, self.W_csr.indptr),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        self.d_bar = np.array(W_abs.sum(axis=1), dtype=np.float64).flatten()
        self.d_bar[self.d_bar < epsilon] = epsilon

        # L_norm_part = D̄^{-1/2} W D̄^{-1/2}
        d_inv_sqrt = np.power(self.d_bar, -0.5, dtype=np.float64)
        D_inv_sqrt = sp.diags(d_inv_sqrt.astype(np.float32), format="csr")
        self.L_norm_part = D_inv_sqrt.dot(self.W_csr).dot(D_inv_sqrt).tocsr()

        # Hessian 對角線
        diag_part = self.L_norm_part.diagonal().astype(np.float32)
        raw_h = 1.0 - diag_part
        self.hessian_diagonal = np.where(raw_h < epsilon, epsilon, raw_h).astype(np.float32)

    def compute_topological_gradients(
        self,
        preds_lagged: np.ndarray,
        lambda_reg: float = 0.0,
        **_,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        g_topo = λ · (f - L_norm_part · f)
        h_topo = λ · diag(L̃)
        """
        if lambda_reg <= 0:
            raise ValueError(f"lambda_reg 必須 > 0，得到 {lambda_reg}")
        f = np.ascontiguousarray(preds_lagged, dtype=np.float32)
        if f.shape[0] != self.num_nodes:
            raise ValueError(
                f"preds 長度 {f.shape[0]} 與 num_nodes {self.num_nodes} 不符"
            )
        spmv   = self.L_norm_part.dot(f)
        g_topo = lambda_reg * (f - spmv)
        h_topo = lambda_reg * self.hessian_diagonal
        return (
            np.ascontiguousarray(g_topo, dtype=np.float32),
            np.ascontiguousarray(h_topo, dtype=np.float32),
        )

    def diagnostics(self) -> Dict[str, Any]:
        data = self.W_csr.data
        return {
            "engine_type":     "SingleChannel",
            "num_nodes":       self.num_nodes,
            "num_edges":       int(self.W_csr.nnz),
            "n_positive":      int((data > 0).sum()),
            "n_negative":      int((data < 0).sum()),
            "isolated_nodes":  int((self.d_bar <= self.epsilon).sum()),
            "d_bar_mean":      float(self.d_bar.mean()),
            "hess_diag_mean":  float(self.hessian_diagonal.mean()),
            "ema_initialized": self._ema_cache is not None,
        }
