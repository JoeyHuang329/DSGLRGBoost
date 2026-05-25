"""
DS62_engine_dual.py — 雙通道符號 Laplacian 引擎
=================================================
正負邊拆成兩個獨立子圖，各自做標準正規化，獨立 λ 控制強度。

數學形式：
    W_pos[i,j] = max(W[i,j], 0)
    W_neg[i,j] = max(-W[i,j], 0)
    L̃_pos = I - D_pos^{-1/2} W_pos D_pos^{-1/2}
    L̃_neg = I - D_neg^{-1/2} W_neg D_neg^{-1/2}

    L_reg  = (λ_pos/2) · f^T L̃_pos f  -  (λ_neg/2) · f^T L̃_neg f
    g_topo = λ_pos · L̃_pos · f  -  λ_neg · L̃_neg · f
    h_topo = λ_pos · diag(L̃_pos) + λ_neg · diag(L̃_neg)
"""

import numpy as np
import scipy.sparse as sp
from typing import Tuple, Dict, Any

from models.DS60_engine_base import BaseLaplacianEngine, _validate_graph_inputs


class DualChannelEngine(BaseLaplacianEngine):
    """
    雙通道符號 Laplacian 引擎。
    優點：負邊不被正邊度數稀釋；λ_pos / λ_neg 獨立可調。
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

        # 拆兩個子圖
        pos_mask = weights > 0
        neg_mask = weights < 0

        W_pos_raw = sp.csr_matrix(
            (weights[pos_mask], (row_indices[pos_mask], col_indices[pos_mask])),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        W_neg_raw = sp.csr_matrix(
            (-weights[neg_mask], (row_indices[neg_mask], col_indices[neg_mask])),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        if symmetrize:
            W_pos_raw = (W_pos_raw + W_pos_raw.T).multiply(0.5)
            W_neg_raw = (W_neg_raw + W_neg_raw.T).multiply(0.5)

        self.W_pos_csr = W_pos_raw.tocsr()
        self.W_neg_csr = W_neg_raw.tocsr()

        # 各自度數 + 歸一化
        self.L_norm_pos, self.d_pos, self.hess_diag_pos = \
            self._build_channel(self.W_pos_csr, epsilon)
        self.L_norm_neg, self.d_neg, self.hess_diag_neg = \
            self._build_channel(self.W_neg_csr, epsilon)

    @staticmethod
    def _build_channel(W_csr: sp.csr_matrix, epsilon: float):
        """單通道（純正或純負絕對值）的度數歸一化 + Hessian 對角。"""
        d = np.array(W_csr.sum(axis=1), dtype=np.float64).flatten()
        d[d < epsilon] = epsilon

        d_inv_sqrt  = np.power(d, -0.5, dtype=np.float64)
        D_inv_sqrt  = sp.diags(d_inv_sqrt.astype(np.float32), format="csr")
        L_norm_part = D_inv_sqrt.dot(W_csr).dot(D_inv_sqrt).tocsr()

        diag_part = L_norm_part.diagonal().astype(np.float32)
        raw_h = 1.0 - diag_part
        hess_diag = np.where(raw_h < epsilon, epsilon, raw_h).astype(np.float32)
        return L_norm_part, d, hess_diag

    def compute_topological_gradients(
        self,
        preds_lagged: np.ndarray,
        lambda_pos: float = 0.0,
        lambda_neg: float = 0.0,
        **_,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        g_topo = λ_pos · (f - L_norm_pos · f)  -  λ_neg · (f - L_norm_neg · f)
        h_topo = λ_pos · hess_diag_pos  +  λ_neg · hess_diag_neg
        """
        if lambda_pos < 0 or lambda_neg < 0:
            raise ValueError(f"λ 必須 ≥ 0，得到 λ_pos={lambda_pos}, λ_neg={lambda_neg}")
        f = np.ascontiguousarray(preds_lagged, dtype=np.float32)
        if f.shape[0] != self.num_nodes:
            raise ValueError(
                f"preds 長度 {f.shape[0]} 與 num_nodes {self.num_nodes} 不符"
            )

        # 正通道：吸引
        spmv_pos = self.L_norm_pos.dot(f)
        g_pos    = lambda_pos * (f - spmv_pos)

        # 負通道：推斥（注意是 minus）
        spmv_neg = self.L_norm_neg.dot(f)
        g_neg    = lambda_neg * (f - spmv_neg)

        g_topo = g_pos - g_neg
        h_topo = lambda_pos * self.hess_diag_pos + lambda_neg * self.hess_diag_neg

        return (
            np.ascontiguousarray(g_topo, dtype=np.float32),
            np.ascontiguousarray(h_topo, dtype=np.float32),
        )

    def diagnostics(self) -> Dict[str, Any]:
        n_pos = int(self.W_pos_csr.nnz)
        n_neg = int(self.W_neg_csr.nnz)
        return {
            "engine_type":      "DualChannel",
            "num_nodes":        self.num_nodes,
            "n_pos_edges":      n_pos,
            "n_neg_edges":      n_neg,
            "neg_ratio":        float(n_neg / max(n_pos + n_neg, 1)),
            "d_pos_mean":       float(self.d_pos.mean()),
            "d_neg_mean":       float(self.d_neg.mean()),
            "isolated_pos":     int((self.d_pos <= self.epsilon).sum()),
            "isolated_neg":     int((self.d_neg <= self.epsilon).sum()),
            "hess_pos_mean":    float(self.hess_diag_pos.mean()),
            "hess_neg_mean":    float(self.hess_diag_neg.mean()),
            "ema_initialized":  self._ema_cache is not None,
        }
