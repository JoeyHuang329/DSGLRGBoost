# utils/DS56_temperature_scaler.py
import numpy as np
import time
from typing import Dict, Any, Tuple

class WeightTemperatureScaler:
    """
    動態符號圖權重溫度縮放與防爆破校準器。
    引入溫度係數 (Temperature) 平滑或銳化連續權重，並具備保護專家絕對權重的機制。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('temperature_scaling', {})
        self.enabled = rules.get('enable_scaling', True)
        self.tau = float(rules.get('tau', 1.0))
        # 容差值：用來判定哪些權重是「專家強制覆寫」的絕對值
        self.absolute_tol = 1e-6 

    def calibrate_weights(self, W_current: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        執行向量化 Tanh 溫度縮放，並嚴格斷言數值邊界。
        """
        start_time = time.perf_counter()
        
        if not self.enabled:
            return W_current, {'elapsed_ms': 0.0, 'tau': self.tau}

        # 1. 建立隔離遮罩 (Isolation Masking)
        # 鎖定專家規則覆寫的邊界 (權重極度接近 1.0 或 -1.0)
        is_absolute_pos = np.abs(W_current - 1.0) < self.absolute_tol
        is_absolute_neg = np.abs(W_current - (-1.0)) < self.absolute_tol
        expert_mask = is_absolute_pos | is_absolute_neg
        
        # 鎖定需要被縮放的純數學連續權重
        math_mask = ~expert_mask
        
        # 2. 執行非線性溫度縮放 (僅針對數學權重)
        W_calibrated = W_current.copy()
        
        # 核心公式： W_final = tanh(W_base / tau)
        safe_tau = max(self.tau, 1e-8) # 防止除以零
        W_calibrated[math_mask] = np.tanh(W_current[math_mask] / safe_tau)
        
        # 3. 終極防爆破斷言 (Assertion Guardrail)
        # 這是保護後續 Laplacian 矩陣不出現 Inf/NaN 的最後一道物理防線
        assert np.all(W_calibrated >= -1.0) and np.all(W_calibrated <= 1.0), \
            "致命錯誤：溫度縮放後發現越界權重，Laplacian 矩陣面臨崩潰風險！"
        assert not np.any(np.isnan(W_calibrated)), "致命錯誤：權重中出現 NaN 雜訊！"
        assert not np.any(np.isinf(W_calibrated)), "致命錯誤：權重中出現 Inf 溢位！"
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'tau': self.tau,
            'expert_edges_preserved': int(np.sum(expert_mask)),
            'math_edges_scaled': int(np.sum(math_mask)),
            'calibrated_mean': float(np.mean(W_calibrated))
        }
        
        return W_calibrated.astype(np.float32), metrics