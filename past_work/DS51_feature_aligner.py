# utils/DS51_feature_aligner.py
import numpy as np
import time
from typing import Dict, Any, Tuple

class PITFeatureAligner:
    """
    PIT 拓樸與特徵空間對齊引擎 (Topology & Feature Space Aligner)。
    利用 NumPy 進階索引 (Advanced Indexing) 在 O(|E|) 時間內完成來源與目標節點特徵的批量提取。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
    def align_edge_features(self, 
                            X_global: np.ndarray, 
                            v_rows: np.ndarray, 
                            v_cols: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        根據當下 PIT 快照的邊界索引，提取兩端節點的特徵矩陣。
        
        參數:
            X_global: 全局節點特徵矩陣，形狀為 (N, F)
            v_rows: 當前快照的來源節點索引 1D 陣列，長度為 |E|
            v_cols: 當前快照的目標節點索引 1D 陣列，長度為 |E|
            
        回傳:
            X_src: 來源節點特徵矩陣，形狀為 (|E|, F)
            X_dst: 目標節點特徵矩陣，形狀為 (|E|, F)
            metrics: 效能與記憶體監控指標
        """
        start_time = time.perf_counter()
        
        # 1. 向量化特徵提取 (觸發 Advanced Indexing)
        # 注意：此處會產生 Memory Copy，無法為 Zero-Copy View
        X_src = X_global[v_rows]
        X_dst = X_global[v_cols]
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 2. 計算記憶體足跡 (MB)
        # 由於是拷貝，我們必須嚴格監控記憶體佔用，避免 OOM (Out of Memory)
        mem_mb_src = X_src.nbytes / (1024 ** 2)
        mem_mb_dst = X_dst.nbytes / (1024 ** 2)
        total_mem_mb = mem_mb_src + mem_mb_dst
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'mem_mb_src': mem_mb_src,
            'mem_mb_dst': mem_mb_dst,
            'total_mem_mb': total_mem_mb,
            'edge_count': len(v_rows)
        }
        
        return X_src, X_dst, metrics