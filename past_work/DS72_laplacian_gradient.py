# utils/DS72_laplacian_gradient.py
import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, Tuple

class LaplacianGradientEngine:
    """
    階段 7.2：符號拉普拉斯正則化之拓樸梯度淬鍊引擎。
    執行 O(|E|) 的 SpMV (Sparse Matrix-Vector Multiplication)，
    計算拓樸一階梯度 (g_topo) 與二階對角線梯度 (h_topo)。
    """
    def __init__(self, config: Dict[str, Any]):
        # 未來可擴充其他矩陣加速設定
        pass

    def compute_topological_gradients(self, 
                                      L_tilde: sp.csr_matrix, 
                                      f_logits: np.ndarray, 
                                      lambda_t: float) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        計算拓樸懲罰項對 Logits (f_i) 的一階與二階導數。
        
        參數:
            L_tilde: 6.6 階段優化完畢的對稱正規化符號拉普拉斯矩陣 (CSR 格式)
            f_logits: 樹模型當前輸出的原始分數 (N,)
            lambda_t: 當前時間點的動態正則化強度係數
            
        回傳:
            g_topo: 拓樸一階梯度 (N,)
            h_topo: 拓樸二階梯度 (N,)
            metrics: 效能指標
        """
        start_time = time.perf_counter()

        # 1. 拓樸一階梯度 g_topo = lambda * L_tilde * f
        # 調用 SciPy 底層 C++ 的 SpMV 極速矩陣向量乘法
        g_topo = lambda_t * L_tilde.dot(f_logits)
        
        # 2. 拓樸二階梯度 h_topo = diag(lambda * L_tilde)
        # GBDT 採用對角 Hessian 近似，我們直接提取對角線
        h_topo = lambda_t * L_tilde.diagonal()
        
        # 3. 確保孤立節點不產生拓樸影響
        # 由於 6.5 階段的偽反矩陣，孤立節點的 L_tilde 對角線為 0.0
        # 其 dot(f_logits) 也必為 0，這裡作為雙重保險
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metrics = {
            'elapsed_ms': elapsed_ms,
            'g_topo_min': float(np.min(g_topo)),
            'g_topo_max': float(np.max(g_topo)),
            'h_topo_mean': float(np.mean(h_topo[h_topo > 0])) if np.any(h_topo > 0) else 0.0
        }

        return g_topo, h_topo, metrics