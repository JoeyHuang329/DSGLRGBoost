# utils/DS55_multi_hetero_overwriter.py
import numpy as np
import time
from typing import Dict, Any, Tuple

class MultiDimensionalHeteroOverwriter:
    """
    多維度異質偽裝強制覆寫器。
    基於 5.4 階段找出的 Top K 鑑別特徵，掃描極端特徵落差的雙向連線，
    並強制賦予絕對負權重 (-1.0) 以啟動拉普拉斯推斥力。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('domain_rules', {})
        self.enabled = rules.get('enable_heterophilic_overwrite', True)
        self.weight = float(rules.get('hetero_overwrite_weight', -1.0))
        self.target_features = rules.get('hetero_anomaly_features', [])
        self.high_thresh = float(rules.get('hetero_src_high_threshold', 2.7))
        self.low_thresh = float(rules.get('hetero_dst_low_threshold', -0.8))

    def apply_heterophilic_rules(self, 
                                 W_current: np.ndarray, 
                                 X_src: np.ndarray, 
                                 X_dst: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        利用多維度聯集布林遮罩，找出任何維度發生極端落差的異質連線。
        """
        start_time = time.perf_counter()
        
        if not self.enabled or len(self.target_features) == 0:
            return W_current, {'elapsed_ms': 0.0, 'overwritten_edges': 0, 'overwrite_ratio': 0.0}

        # 預配置一個全為 False 的全域遮罩
        mask_hetero_total = np.zeros(len(W_current), dtype=bool)
        
        # 針對被選中的 Top K 特徵，逐一建立雙向異常遮罩並取聯集
        for feat_idx in self.target_features:
            src_feat = X_src[:, feat_idx]
            dst_feat = X_dst[:, feat_idx]
            
            # 雙向極端落差判定
            cond_A = (src_feat > self.high_thresh) & (dst_feat < self.low_thresh)
            cond_B = (src_feat < self.low_thresh) & (dst_feat > self.high_thresh)
            
            # 將當前特徵的異常邊界，聯集 (OR) 到全域遮罩中
            mask_hetero_total |= (cond_A | cond_B)
        
        # 執行 In-place 強制覆寫 (-1.0)
        W_updated = W_current.copy()
        W_updated[mask_hetero_total] = self.weight
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        overwritten_count = int(np.sum(mask_hetero_total))
        total_edges = len(W_current)
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'overwritten_edges': overwritten_count,
            'overwrite_ratio': overwritten_count / total_edges if total_edges > 0 else 0.0,
            'features_scanned': self.target_features
        }
        
        return W_updated, metrics