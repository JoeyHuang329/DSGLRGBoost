# utils/DS65_symmetric_normalizer.py
import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, Tuple

class SymmetricNormalizer:
    """
    階段 6.5：對稱正規化 (Symmetric Normalization) 引擎。
    執行 \tilde{L} = \bar{D}^{-1/2} \bar{L} \bar{D}^{-1/2}，確保梯度穩定性。
    具備 Moore-Penrose 偽反矩陣防護，徹底解決 Epsilon 導致的數值爆炸問題。
    """
    def __init__(self, config: Dict[str, Any]):
        self.dtype = getattr(np, config.get('matrix_construction', {}).get('dtype_weight', 'float32'))
        norm_config = config.get('degree_normalization', {})
        self.use_pseudoinverse = norm_config.get('use_pseudoinverse', True)
        
        # 設定一個極小閾值，過濾掉 6.2 階段注入的 epsilon (通常為 1e-8)
        self.zero_threshold = 1e-7

    def normalize(self, L_bar_mat: sp.csr_matrix, d_bar: np.ndarray) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """
        執行對稱正規化矩陣乘法，並使用偽反矩陣防爆破。
        """
        start_time = time.perf_counter()
        
        # 1. 實作 Moore-Penrose 偽反矩陣 (Pseudoinverse)
        d_inv_sqrt = np.zeros_like(d_bar, dtype=self.dtype)
        
        if self.use_pseudoinverse:
            # 只針對絕對度數大於閾值的節點計算 (排除孤立點與 epsilon)
            valid_mask = d_bar > self.zero_threshold
            d_inv_sqrt[valid_mask] = np.power(d_bar[valid_mask], -0.5).astype(self.dtype)
        else:
            # 若退回傳統作法，將會導致數值爆炸
            d_inv_sqrt = np.power(d_bar, -0.5).astype(self.dtype)
        
        # 2. 建構對角矩陣 \bar{D}^{-1/2}
        D_inv_sqrt_mat = sp.diags(d_inv_sqrt, offsets=0, format='csr', dtype=self.dtype)
        
        # 3. 執行兩次極速的稀疏矩陣相乘 (SpGEMM)
        L_tilde_mat = D_inv_sqrt_mat.dot(L_bar_mat).dot(D_inv_sqrt_mat)
        
        # 強制剔除運算過程中因浮點數精度產生的「結構零值」
        L_tilde_mat.eliminate_zeros()
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 4. 數值安全性體檢
        diag_elements = L_tilde_mat.diagonal()
        
        # 因為孤立節點的對角線會是 0.0，我們只提取有效節點的均值來進行斷言
        valid_nodes_mask = d_bar > self.zero_threshold
        valid_diag_elements = diag_elements[valid_nodes_mask]
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'shape': L_tilde_mat.shape,
            'nnz': L_tilde_mat.nnz,
            'valid_nodes': int(np.sum(valid_nodes_mask)),
            'diag_mean_valid': float(np.mean(valid_diag_elements)) if len(valid_diag_elements) > 0 else 0.0,
            'diag_min': float(np.min(diag_elements)),
            'diag_max': float(np.max(diag_elements)),
            'mat_min': float(L_tilde_mat.data.min()),
            'mat_max': float(L_tilde_mat.data.max())
        }
        
        # 物理防護線斷言
        assert np.isclose(metrics['diag_mean_valid'], 1.0, atol=1e-4), "致命錯誤：有效節點的正規化對角線均值偏離 1.0！"
        assert not np.any(np.isnan(L_tilde_mat.data)), "致命錯誤：正規化過程中產生 NaN！"

        return L_tilde_mat, metrics