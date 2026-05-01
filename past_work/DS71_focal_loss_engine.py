# utils/DS71_focal_loss_engine.py
import numpy as np
import time
from typing import Dict, Any, Tuple

class FocalLossEngine:
    """
    階段 7.1：Focal Loss 數學展開與表格梯度淬鍊引擎。
    精確計算一階導數 (g_focal) 與二階導數 (h_focal)，作為圖正則化前的基底梯度。
    """
    def __init__(self, config: Dict[str, Any]):
        fl_config = config.get('objective_function', {}).get('focal_loss', {})
        self.gamma = float(fl_config.get('gamma', 2.0))
        self.alpha = float(fl_config.get('alpha', 0.75)) # 針對詐騙類別的權重
        self.epsilon = float(fl_config.get('epsilon', 1e-6))

    def compute_focal_derivatives(self, preds_logits: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        計算 Focal Loss 對 Logits (f_i) 的一階與二階導數。
        
        參數:
            preds_logits: 樹模型當前輸出的原始分數 f_i (非機率)
            labels: 真實標籤 y_i (0 或 1)
        回傳:
            grad (一階導數 g), hess (二階導數 h), metrics (效能指標)
        """
        start_time = time.perf_counter()

        # 1. Sigmoid 轉換：將 logits 轉為機率 p_i，並進行數值安全裁切
        p = 1.0 / (1.0 + np.exp(-preds_logits))
        p = np.clip(p, self.epsilon, 1.0 - self.epsilon)

        # 預先配置陣列以提升記憶體效率
        g = np.zeros_like(p)
        h = np.zeros_like(p)

        # 2. 向量化遮罩
        mask_pos = (labels == 1)
        mask_neg = (labels == 0)

        p_pos = p[mask_pos]
        p_neg = p[mask_neg]

        # ---------------------------------------------------------
        # 3. 正樣本 (y=1) 導數推導
        # L_1 = -alpha * (1-p)^gamma * log(p)
        # ---------------------------------------------------------
        if np.any(mask_pos):
            term1_pos = self.gamma * p_pos * np.log(p_pos) - (1.0 - p_pos)
            
            # 一階導數 g_1
            g[mask_pos] = self.alpha * np.power(1.0 - p_pos, self.gamma) * term1_pos
            
            # 二階導數 h_1
            # 確保 Hessian 大於 0 是樹模型葉節點權重收斂的鐵律
            h_raw_pos = self.alpha * p_pos * (1.0 - p_pos) * np.power(1.0 - p_pos, self.gamma - 1.0) * \
                        (-self.gamma * term1_pos + (1.0 - p_pos) * (self.gamma * np.log(p_pos) + self.gamma + 1.0))
            h[mask_pos] = h_raw_pos

        # ---------------------------------------------------------
        # 4. 負樣本 (y=0) 導數推導
        # L_0 = -(1-alpha) * p^gamma * log(1-p)
        # ---------------------------------------------------------
        if np.any(mask_neg):
            term1_neg = -self.gamma * (1.0 - p_neg) * np.log(1.0 - p_neg) + p_neg
            
            # 一階導數 g_0
            g[mask_neg] = (1.0 - self.alpha) * np.power(p_neg, self.gamma) * term1_neg
            
            # 二階導數 h_0
            h_raw_neg = (1.0 - self.alpha) * p_neg * (1.0 - p_neg) * np.power(p_neg, self.gamma - 1.0) * \
                        (self.gamma * term1_neg + p_neg * (self.gamma * np.log(1.0 - p_neg) + self.gamma + 1.0))
            h[mask_neg] = h_raw_neg

        # 5. 終極防線：Hessian 嚴格正值化 (Strict Positivity)
        # 在 XGBoost/LightGBM 中，葉子權重近似為 -sum(g) / sum(h)。若 h 為負或趨近於零，樹會崩潰！
        h = np.maximum(h, 1e-4)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metrics = {
            'elapsed_ms': elapsed_ms,
            'g_min': float(np.min(g)),
            'g_max': float(np.max(g)),
            'h_min': float(np.min(h)),
            'h_max': float(np.max(h))
        }

        return g, h, metrics