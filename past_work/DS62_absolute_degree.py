# utils/DS62_absolute_degree.py
import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, Tuple

class AbsoluteDegreeExtractor:
    """
    階段 6.2：絕對度數向量 (\bar{d}) 的極速萃取與防溢位處理器。
    解決符號圖正負權重抵銷的數學盲點，並針對孤立節點注入 epsilon 防止除以零。
    """
    def __init__(self, config: Dict[str, Any]):
        # 從 6.1 階段設定檔中讀取 epsilon，預設為 1e-8
        self.epsilon = float(config.get('laplacian_generation', {}).get('epsilon', 1e-8))

    def compute_absolute_degree(self, csr_mat: sp.csr_matrix) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        計算節點的絕對度數向量 \bar{d}。
        
        參數:
            csr_mat: 經過校驗的符號權重 CSR 矩陣
            
        回傳:
            d_bar: 長度為 N 的 1D 絕對度數陣列 (float32)
            metrics: 效能與稽核指標
        """
        start_time = time.perf_counter()
        
        # 1. 萃取絕對權重 (O(|E|) 複雜度)
        abs_weights = np.abs(csr_mat.data)
        
        # 2. 極速聚合：利用 SciPy 建立輕量級絕對值 CSR 視圖，並呼叫底層 C 引擎執行 Row-sum
        # 這樣可以完美避開 np.add.reduceat 在處理空行 (Empty Rows) 時的邊界問題
        abs_csr = sp.csr_matrix(
            (abs_weights, csr_mat.indices, csr_mat.indptr), 
            shape=csr_mat.shape
        )
        
        # 取得一維度數向量 (N,)
        d_bar = abs_csr.sum(axis=1).A1.astype(np.float32)
        
        # 3. 找出傳統度數與絕對度數發生「數學抵銷」的節點 (供稽核使用)
        # 傳統度數 (直接加總)
        traditional_degree = csr_mat.sum(axis=1).A1
        # 計算抵銷差距
        cancellation_diff = d_bar - np.abs(traditional_degree)
        severe_cancellation_nodes = int(np.sum(cancellation_diff > 0.5))
        
        # 4. 實作防溢位處理 (Anti-overflow)
        # 針對絕對度數為 0 的孤立節點，強制注入極小值 epsilon，避免後續 D^{-1/2} 發生除以零災難
        isolated_mask = (d_bar == 0)
        isolated_count = int(np.sum(isolated_mask))
        d_bar[isolated_mask] = self.epsilon
        
        # 終極防線斷言
        assert not np.any(d_bar == 0), "致命錯誤 (Stage 6.2)：防溢位處理失敗，仍存在度數為 0 的節點！"
        assert not np.any(np.isnan(d_bar)), "致命錯誤 (Stage 6.2)：絕對度數向量產生 NaN！"

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metrics = {
            'elapsed_ms': elapsed_ms,
            'total_nodes': len(d_bar),
            'isolated_nodes_fixed': isolated_count,
            'severe_cancellation_nodes': severe_cancellation_nodes,
            'max_absolute_degree': float(np.max(d_bar)),
            'mean_absolute_degree': float(np.mean(d_bar))
        }
        
        return d_bar, metrics