# utils/DS52_sign_initializer.py
import numpy as np
import time
from typing import Dict, Any, Tuple

class UnsupervisedSignInitializer:
    """
    無監督連續符號基準初始化器。
    基於特徵空間的幾何餘弦相似度，為每一條邊賦予 [-1, 1] 的連續權重。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config.get('sign_initialization', {})
        self.epsilon = float(self.config.get('epsilon', 1e-8))
        bounds = self.config.get('clip_bounds', [-1.0, 1.0])
        self.lower_bound = float(bounds[0])
        self.upper_bound = float(bounds[1])

    def compute_base_weights(self, X_src: np.ndarray, X_dst: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        運用愛因斯坦求和約定 (einsum) 執行極速、零暫存記憶體的餘弦相似度計算。
        
        參數:
            X_src: 來源節點特徵矩陣，形狀為 (|E|, F)
            X_dst: 目標節點特徵矩陣，形狀為 (|E|, F)
            
        回傳:
            W_base: 連續符號基準權重陣列，形狀為 (|E|,)
            metrics: 效能與統計指標
        """
        start_time = time.perf_counter()
        
        # 1. 計算分子：內積 (Dot Product)
        # 'ij,ij->i' 代表將第 i 條邊的兩個 j 維特徵向量相乘並加總
        dot_product = np.einsum('ij,ij->i', X_src, X_dst)
        
        # 2. 計算分母：向量長度 (L2 Norm)
        norm_src = np.sqrt(np.einsum('ij,ij->i', X_src, X_src))
        norm_dst = np.sqrt(np.einsum('ij,ij->i', X_dst, X_dst))
        
        # 3. 餘弦相似度計算與安全防護
        denominator = (norm_src * norm_dst) + self.epsilon
        W_base = dot_product / denominator
        
        # 4. 數值穩定性裁切 (Clipping)
        # 避免浮點數誤差產生 1.0000001 的不合法權重
        W_base = np.clip(W_base, self.lower_bound, self.upper_bound)
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 5. 統計指標盤點
        # 計算正向、負向與中性邊的比例，驗證異質性網路特徵
        positive_edges = np.sum(W_base > 0)
        negative_edges = np.sum(W_base < 0)
        zero_edges = np.sum(W_base == 0)
        total_edges = len(W_base)
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'pos_ratio': positive_edges / total_edges if total_edges > 0 else 0,
            'neg_ratio': negative_edges / total_edges if total_edges > 0 else 0,
            'mean_weight': float(np.mean(W_base)),
            'std_weight': float(np.std(W_base))
        }
        
        return W_base.astype(np.float32), metrics