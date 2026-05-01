# utils/DS66_spmv_optimizer.py
import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, Tuple

class SpMVLayoutOptimizer:
    """
    階段 6.6：極致稀疏化壓縮與 SpMV 佈局優化器。
    執行物理邊界裁剪、結構零值剔除與記憶體索引排序，確保 XGBoost/LightGBM 底層運算效能與安全。
    """
    def __init__(self, config: Dict[str, Any]):
        opt_config = config.get('laplacian_generation', {}).get('spmv_optimization', {})
        self.enable_clipping = opt_config.get('enable_clipping', True)
        self.clip_bounds = opt_config.get('clip_bounds', [-1.0, 1.0])
        self.do_eliminate = opt_config.get('eliminate_zeros', True)
        self.do_sort = opt_config.get('sort_indices', True)

    def optimize(self, L_tilde_mat: sp.csr_matrix) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """
        對正規化後的拉普拉斯矩陣執行終極優化。
        """
        start_time = time.perf_counter()
        metrics = {}

        # 1. 物理邊界裁剪 (Physical Bounds Clipping)
        # 直接對底層 data 陣列操作 (O(|E|))，強制將過度放大的推拉力鎖死在 [-1.0, 1.0]
        if self.enable_clipping:
            L_tilde_mat.data = np.clip(L_tilde_mat.data, self.clip_bounds[0], self.clip_bounds[1])
            metrics['clipping_applied'] = True

        # 2. 剔除結構零值 (Eliminate Zeros)
        # 移除運算過程中可能產生的 0.0 (例如偽反矩陣導致的零化)，釋放記憶體
        before_nnz = L_tilde_mat.nnz
        if self.do_eliminate:
            L_tilde_mat.eliminate_zeros()
        metrics['zeros_eliminated'] = before_nnz - L_tilde_mat.nnz

        # 3. 強制索引排序 (Sort Indices)
        # 保證 Row 指標在記憶體中單調遞增，避免 CPU SpMV 運算時發生 Cache Miss
        if self.do_sort:
            L_tilde_mat.sort_indices()
            metrics['indices_sorted'] = True

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 精算最終記憶體佔用 (MB)
        data_mb = L_tilde_mat.data.nbytes / (1024**2)
        indices_mb = L_tilde_mat.indices.nbytes / (1024**2)
        indptr_mb = L_tilde_mat.indptr.nbytes / (1024**2)
        total_mem_mb = data_mb + indices_mb + indptr_mb

        metrics.update({
            'elapsed_ms': elapsed_ms,
            'final_nnz': L_tilde_mat.nnz,
            'final_memory_mb': float(total_mem_mb),
            'val_min': float(L_tilde_mat.data.min()) if L_tilde_mat.nnz > 0 else 0.0,
            'val_max': float(L_tilde_mat.data.max()) if L_tilde_mat.nnz > 0 else 0.0
        })

        return L_tilde_mat, metrics