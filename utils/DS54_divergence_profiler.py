# utils/DS54_divergence_profiler.py
import numpy as np
import time
from typing import Dict, Any, Tuple, List

class FeatureDivergenceProfiler:
    """
    多維度特徵發散度盤點引擎 (Data-Driven Feature Divergence Profiler)。
    利用向量化運算，自動找出在 Class 0 (正常) 與 Class 1 (詐騙) 之間差異最大的 Top K 特徵。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('divergence_profiling', {})
        self.enabled = rules.get('enable_auto_profiling', True)
        self.top_k = int(rules.get('top_k_features', 3))
        
    def profile_features(self, X_global: np.ndarray, y_global: np.ndarray) -> Tuple[List[int], Dict[str, Any]]:
        """
        計算特徵發散度，回傳最具鑑別度的特徵索引列表與統計數據。
        
        參數:
            X_global: 全局節點特徵矩陣 (N, F)
            y_global: 全局標籤陣列 (N,)
            
        回傳:
            top_k_indices: 發散度最高的 Top K 特徵索引列表
            metrics: 統計與效能指標
        """
        start_time = time.perf_counter()
        
        if not self.enabled:
            return [], {'elapsed_ms': 0.0}

        # 1. 建立類別布林遮罩 (只考慮已知標籤的節點)
        mask_normal = (y_global == 0)
        mask_fraud = (y_global == 1)
        
        # 2. 向量化計算兩類的特徵均值 (Shape: (F,))
        mean_normal = X_global[mask_normal].mean(axis=0)
        mean_fraud = X_global[mask_fraud].mean(axis=0)
        
        # 3. 計算發散度 (絕對均值差 Absolute Mean Difference)
        divergence_scores = np.abs(mean_fraud - mean_normal)
        
        # 4. 取得 Top K 的特徵索引 (由大到小排序)
        # np.argsort 預設是從小到大，[::-1] 將其反轉
        sorted_indices = np.argsort(divergence_scores)[::-1]
        top_k_indices = sorted_indices[:self.top_k].tolist()
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 封裝統計報告
        feature_stats = {}
        for rank, idx in enumerate(top_k_indices):
            feature_stats[f"Rank_{rank+1}_feat_{idx}"] = {
                "divergence": float(divergence_scores[idx]),
                "mean_normal": float(mean_normal[idx]),
                "mean_fraud": float(mean_fraud[idx])
            }
            
        metrics = {
            'elapsed_ms': elapsed_ms,
            'top_k_indices': top_k_indices,
            'feature_stats': feature_stats
        }
        
        return top_k_indices, metrics