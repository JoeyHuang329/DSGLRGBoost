# utils/coo_builder.py
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple

class TemporalCOOBuilder:
    """
    時序座標矩陣建構器 (Temporal COO Array Builder)。
    將笨重的 Pandas DataFrame 轉換為四個平行、輕量且記憶體連續的 Numpy 1D 陣列。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config.get('matrix_construction', {})
        self.default_weight = self.config.get('default_edge_weight', 1.0)
        
        # 解析資料型態以優化記憶體
        self.idx_dtype = getattr(np, self.config.get('dtype_index', 'int32'))
        self.wt_dtype = getattr(np, self.config.get('dtype_weight', 'float32'))

    def build_from_dataframe(self, edges_df: pd.DataFrame, phase: str = "train") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        從截斷後的歷史邊界 DataFrame 萃取平行一維陣列。
        回傳: (row_indices, col_indices, edge_weights, edge_times)
        """
        print(f"\n[COO Builder] 啟動平行 1D 陣列預配置 | 目標階段: {phase.upper()}")
        
        # 1. 萃取基礎拓樸座標
        row_indices = edges_df['source'].values.astype(self.idx_dtype)
        col_indices = edges_df['target'].values.astype(self.idx_dtype)
        
        # 2. 萃取時間戳 (直接沿用 idx_dtype 即可，因為時間步 821 遠小於 int32 上限)
        edge_times = edges_df['timestamp'].values.astype(self.idx_dtype)
        
        # 3. 預配置權重陣列 (全為 1.0，等待 4.2 階段賦予 Signed 符號)
        edge_weights = np.full(len(row_indices), self.default_weight, dtype=self.wt_dtype)
        
        # 4. 記憶體稽核報告
        original_mem = edges_df.memory_usage(deep=True).sum() / (1024 ** 2)
        
        # 計算 Numpy arrays 的記憶體佔用
        arr_mem = (row_indices.nbytes + col_indices.nbytes + edge_times.nbytes + edge_weights.nbytes) / (1024 ** 2)
        
        print(f"  * 邊界總數 |E|: {len(row_indices):,}")
        print(f"  * 記憶體佈局: Structure of Arrays (SoA) - 4 Parallel 1D Arrays")
        print(f"  * 記憶體佔用比較 (DataFrame vs Numpy): {original_mem:.2f} MB -> {arr_mem:.2f} MB")
        print(f"  * 壓縮率達 {((original_mem - arr_mem) / original_mem):.2%}，準備進入極速運算模式。")
        
        return row_indices, col_indices, edge_weights, edge_times