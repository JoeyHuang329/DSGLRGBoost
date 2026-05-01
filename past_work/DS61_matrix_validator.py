# utils/DS61_matrix_validator.py
import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, Tuple

class SignedMatrixValidator:
    """
    階段 6.1：符號權重矩陣 (W_final) 完整性校驗與提取器。
    作為進入拉普拉斯代數運算前的最後一道物理安全防線。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config.get('laplacian_generation', {})
        self.bounds = self.config.get('weight_bounds', [-1.0, 1.0])
        self.enable_strict_validation = self.config.get('enable_strict_validation', True)

    def validate_and_extract(self, csr_mat: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        提取 CSR 矩陣底層屬性，並執行強制斷言 (Assertion)。
        
        Returns:
            data, indices, indptr, metrics (效能量測與稽核結果)
        """
        start_time = time.perf_counter()

        # 1. 提取 CSR 的底層屬性 (Zero-copy view)
        data = csr_mat.data
        indices = csr_mat.indices
        indptr = csr_mat.indptr

        metrics = {
            'nnz': len(data),
            'min_val': float(data.min()) if len(data) > 0 else 0.0,
            'max_val': float(data.max()) if len(data) > 0 else 0.0,
            'has_nan': False,
            'has_inf': False,
            'passed_bounds': True
        }

        # 2. 執行物理安全斷言
        if self.enable_strict_validation and len(data) > 0:
            # (A) NaN / Inf 乾淨度檢驗
            has_nan = np.isnan(data).any()
            has_inf = np.isinf(data).any()
            metrics['has_nan'] = bool(has_nan)
            metrics['has_inf'] = bool(has_inf)
            
            assert not has_nan, "致命錯誤 (Stage 6.1)：權重矩陣中偵測到 NaN (Not a Number) 數值，代數運算將崩潰！"
            assert not has_inf, "致命錯誤 (Stage 6.1)：權重矩陣中偵測到 Inf (Infinity) 數值，代數運算將崩潰！"

            # (B) 絕對物理邊界檢驗 [-1.0, 1.0]
            out_of_bounds_max = data.max() > self.bounds[1]
            out_of_bounds_min = data.min() < self.bounds[0]
            
            if out_of_bounds_max or out_of_bounds_min:
                metrics['passed_bounds'] = False
                
            assert not out_of_bounds_max, f"致命錯誤 (Stage 6.1)：最大權重 ({data.max():.4f}) 超出合法上限 ({self.bounds[1]})！"
            assert not out_of_bounds_min, f"致命錯誤 (Stage 6.1)：最小權重 ({data.min():.4f}) 低於合法下限 ({self.bounds[0]})！"

        metrics['elapsed_ms'] = (time.perf_counter() - start_time) * 1000

        return data, indices, indptr, metrics