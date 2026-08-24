# utils/degree_tracker.py
import scipy.sparse as sp
import numpy as np
import time
from typing import Dict, Any, Tuple

class DynamicDegreeTracker:
    """
    動態時序度數追蹤器 (Dynamic Temporal Degree Tracker)。
    高效計算當下時間點 T 的度數陣列，並生成防溢位的 D^{-1/2} 正規化乘子。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        norm_config = config.get('degree_normalization', {})
        self.epsilon = float(norm_config.get('epsilon', 1e-8))
        self.total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)

    def compute_degree_multipliers(self, csr_mat: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        利用 CSR 矩陣特性，計算 out-degree 與 in-degree 的 D^{-1/2} 正規化乘子。
        回傳: (row_inv_sqrt, col_inv_sqrt, 運算耗時_毫秒)
        """
        start_time = time.perf_counter()

        # 1. 極速提取度數：CSR 的 sum 操作在底層由 C 語言執行
        # axis=1 代表 Row-sum (Out-degree)，axis=0 代表 Col-sum (In-degree)
        # .A1 將回傳的矩陣扁平化為 1D Numpy Array
        out_degrees = csr_mat.sum(axis=1).A1
        in_degrees = csr_mat.sum(axis=0).A1

        # 2. 物理防護線：加上極小值 epsilon，防止除以零的致命錯誤
        safe_out_degrees = out_degrees + self.epsilon
        safe_in_degrees = in_degrees + self.epsilon

        # 3. 向量化計算負二次方根 D^{-1/2}
        row_inv_sqrt = np.power(safe_out_degrees, -0.5).astype(np.float32)
        col_inv_sqrt = np.power(safe_in_degrees, -0.5).astype(np.float32)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return row_inv_sqrt, col_inv_sqrt, elapsed_ms