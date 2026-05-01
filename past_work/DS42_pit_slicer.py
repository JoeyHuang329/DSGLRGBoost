# utils/pit_slicer.py
import numpy as np
import time
from typing import Dict, Any, Tuple

# utils/pit_slicer.py
class ZeroCopyPITSlicer:
    """
    PIT 零拷貝切片引擎。
    利用時間單調性與二元搜尋，在 $O(\log E)$ 複雜度內產生無記憶體拷貝的圖快照視圖。
    """
    def __init__(self, config: Dict[str, Any], rows: np.ndarray, cols: np.ndarray, weights: np.ndarray, times: np.ndarray):
        self.config = config
        self.rows = rows
        self.cols = cols
        self.weights = weights
        self.times = times
        
        # 嚴謹的系統斷言：保證時序陣列連續且單調遞增，這是 searchsorted 成功的先決條件
        assert self.times.flags.c_contiguous, "效能警告：Times 陣列在記憶體中不連續！"
        assert np.all(np.diff(self.times) >= 0), "致命錯誤：Times 陣列未呈現嚴格單調遞增，無法使用 O(log N) 切片！"

    def get_snapshot_at_T(self, current_t: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        獲取時間點 T 的圖拓樸視圖 (View)。
        """
        # 1. 核心加速：使用二元搜尋找到第一個大於 current_t 的索引位置 (side='right')
        # 複雜度從 O(E) 降至 O(log E)
        cutoff_idx = np.searchsorted(self.times, current_t, side='right')
        
        # 2. 基礎切片 (Basic Slicing)：回傳的只是原陣列的記憶體指標 (Pointer)，不發生複製
        v_rows = self.rows[:cutoff_idx]
        v_cols = self.cols[:cutoff_idx]
        v_weights = self.weights[:cutoff_idx]
        v_times = self.times[:cutoff_idx]
        
        return v_rows, v_cols, v_weights, v_times