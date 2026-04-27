# utils/DS58_csr_updater.py
import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, Tuple

class DynamicCSRUpdater:
    """
    動態 CSR 權重陣列原地熱更新引擎 (Dynamic CSR In-Place Updater)。
    利用 O(1) 的指標替換，將計算完畢的 Signed Weights 無縫縫合回 CSR 矩陣，
    避免重新建圖帶來的龐大記憶體開銷。
    """
    def __init__(self, config: Dict[str, Any]):
        # 讀取我們在 YAML 設定的底層型別 (通常為 float32 以節省記憶體)
        self.wt_dtype = getattr(np, config.get('matrix_construction', {}).get('dtype_weight', 'float32'))

    def update_inplace(self, csr_mat: sp.csr_matrix, W_final: np.ndarray) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """
        執行 O(1) 權重陣列原地替換。
        """
        start_time = time.perf_counter()
        
        # 1. 終極防呆斷言：確保權重長度與矩陣的非零元素數量 (NNZ) 絕對一致
        assert csr_mat.nnz == len(W_final), \
            f"嚴重對齊錯誤！矩陣 NNZ ({csr_mat.nnz}) 與 W_final 長度 ({len(W_final)}) 不符！"
            
        # 2. 強制型別轉換 (確保與底層 C 結構相容，並降低記憶體)
        W_ready = np.asarray(W_final, dtype=self.wt_dtype)
        
        # 3. The Magic of O(1): 指標原地替換
        # 這裡直接覆寫 SciPy Sparse 的底層 numpy array
        csr_mat.data = W_ready
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 4. 驗證是否成功注入負權重
        has_negative = bool(np.any(csr_mat.data < 0))
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'updated_nnz': csr_mat.nnz,
            'is_signed_graph': has_negative,
            'final_memory_mb': csr_mat.data.nbytes / (1024 ** 2)
        }
        
        return csr_mat, metrics