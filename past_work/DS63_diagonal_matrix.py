# utils/DS63_diagonal_matrix.py
import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, Tuple

class DiagonalMatrixBuilder:
    """
    階段 6.3：符號對角矩陣 (\bar{D}) 之稀疏建構器。
    將一維絕對度數向量映射為高維對角矩陣，並執行極致的記憶體壓縮。
    """
    def __init__(self, config: Dict[str, Any]):
        # 讀取系統設定的權重資料型態，確保與 W_final 一致 (通常為 float32)
        self.dtype = getattr(np, config.get('matrix_construction', {}).get('dtype_weight', 'float32'))

    def build_sparse_diagonal(self, d_bar: np.ndarray) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """
        將一維陣列轉換為 CSR 格式的稀疏對角矩陣。
        
        參數:
            d_bar: 長度為 N 的 1D 絕對度數陣列
            
        回傳:
            D_bar_mat: N x N 的 CSR 稀疏對角矩陣
            metrics: 記憶體與效能稽核指標
        """
        start_time = time.perf_counter()
        
        total_nodes = len(d_bar)
        
        # 1. 極速稀疏建構：利用 scipy.sparse.diags
        # offsets=0 代表放置於主對角線
        # format='csr' 強制直接生成 Compressed Sparse Row 格式，避免後續轉換開銷
        D_bar_mat = sp.diags(d_bar, offsets=0, format='csr', dtype=self.dtype)
        
        # 2. 記憶體足跡盤點 (Memory Footprint Profiling)
        # CSR 矩陣由三個一維 Numpy 陣列組成，我們精算其真實物理佔用
        data_bytes = D_bar_mat.data.nbytes
        indices_bytes = D_bar_mat.indices.nbytes
        indptr_bytes = D_bar_mat.indptr.nbytes
        total_memory_mb = (data_bytes + indices_bytes + indptr_bytes) / (1024 ** 2)
        
        # 計算理論稠密矩陣的記憶體大小 (僅供報告對比使用)
        dense_memory_tb = (total_nodes ** 2 * np.dtype(self.dtype).itemsize) / (1024 ** 4)
        
        # 3. 物理防護線斷言
        assert D_bar_mat.shape == (total_nodes, total_nodes), "致命錯誤：對角矩陣維度與節點數不匹配！"
        assert D_bar_mat.format == 'csr', "致命錯誤：矩陣未成功壓縮為 CSR 格式！"
        assert D_bar_mat.nnz == total_nodes, "致命錯誤：對角線非零元素數量異常！"

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metrics = {
            'elapsed_ms': elapsed_ms,
            'shape': D_bar_mat.shape,
            'nnz': D_bar_mat.nnz,
            'memory_mb': float(total_memory_mb),
            'dense_memory_tb': float(dense_memory_tb)
        }
        
        return D_bar_mat, metrics