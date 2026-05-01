# utils/DS64_laplacian_generator.py
import numpy as np
import scipy.sparse as sp
import time
import tracemalloc
from typing import Dict, Any, Tuple

class SignedLaplacianGenerator:
    """
    階段 6.4：動態符號拉普拉斯矩陣 (\bar{L}) 核心衍生引擎。
    執行 \bar{L} = \bar{D} - W_{final} 的極速代數運算，並嚴密監控記憶體峰值 (Memory Spike)。
    """
    def __init__(self, config: Dict[str, Any]):
        # 未來若有進階的 Laplacian 設定可擴充於此
        self.config = config

    def compute_laplacian(self, D_bar_mat: sp.csr_matrix, W_final_mat: sp.csr_matrix) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """
        執行 CSR 矩陣相減。
        
        參數:
            D_bar_mat: 符號絕對度數矩陣 (CSR 格式)
            W_final_mat: 符號權重矩陣 (CSR 格式)
            
        回傳:
            L_bar_mat: 未正規化的符號拉普拉斯矩陣 (\bar{L})
            metrics: 效能與記憶體峰值稽核指標
        """
        # 啟動記憶體峰值追蹤
        tracemalloc.start()
        start_time = time.perf_counter()
        
        # 1. 核心數學運算：\bar{L} = \bar{D} - W_{final}
        # 由於兩者皆為 CSR 格式，Scipy 會呼叫底層 C 語言執行極速的稀疏矩陣減法
        L_bar_mat = D_bar_mat - W_final_mat
        
        # 停止計時與記憶體追蹤
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        # 2. 記憶體足跡盤點 (Memory Footprint)
        data_bytes = L_bar_mat.data.nbytes
        indices_bytes = L_bar_mat.indices.nbytes
        indptr_bytes = L_bar_mat.indptr.nbytes
        final_memory_mb = (data_bytes + indices_bytes + indptr_bytes) / (1024 ** 2)
        peak_memory_mb = peak_mem / (1024 ** 2)
        
        # 3. 物理防護線斷言
        assert L_bar_mat.shape == W_final_mat.shape, "致命錯誤：拉普拉斯矩陣維度異常！"
        assert L_bar_mat.format == 'csr', "致命錯誤：運算後矩陣丟失了 CSR 格式！"

        metrics = {
            'elapsed_ms': elapsed_ms,
            'shape': L_bar_mat.shape,
            'nnz': L_bar_mat.nnz,
            'final_memory_mb': float(final_memory_mb),
            'peak_memory_mb': float(peak_memory_mb)
        }
        
        return L_bar_mat, metrics