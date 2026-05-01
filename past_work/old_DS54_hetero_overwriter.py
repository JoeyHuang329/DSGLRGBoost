# utils/DS54_hetero_overwriter.py
import numpy as np
import time
from typing import Dict, Any, Tuple

class HeterophilicDomainOverwriter:
    """
    業務領域驅動之異質偽裝強制覆寫器 (Heterophilic Overwriter)。
    針對特徵落差極大且違反常理的連線 (如高活躍帳戶連結休眠帳戶)，強制賦予絕對負權重 (-1.0)。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('domain_rules', {})
        self.enabled = rules.get('enable_heterophilic_overwrite', True)
        self.weight = float(rules.get('hetero_overwrite_weight', -1.0))
        self.feat_idx = int(rules.get('hetero_anomaly_feature_idx', 3))
        self.high_thresh = float(rules.get('hetero_src_high_threshold', 2.0))
        self.low_thresh = float(rules.get('hetero_dst_low_threshold', -1.0))

    def apply_heterophilic_rules(self, 
                                 W_current: np.ndarray, 
                                 X_src: np.ndarray, 
                                 X_dst: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        利用雙向布林遮罩，找出極端異質連線並強制轉為排斥力。
        """
        start_time = time.perf_counter()
        
        if not self.enabled:
            return W_current, {'elapsed_ms': 0.0, 'overwritten_edges': 0, 'overwrite_ratio': 0.0}

        # 1. 抽取用於判斷異常落差的單一維度特徵
        src_feat = X_src[:, self.feat_idx]
        dst_feat = X_dst[:, self.feat_idx]
        
        # 2. 定義雙向異常遮罩 (Bidirectional Anomaly Masking)
        # 情境 A: 來源為高活躍/高風險，目標為小白/休眠
        cond_A = (src_feat > self.high_thresh) & (dst_feat < self.low_thresh)
        # 情境 B: 來源為小白/休眠，目標為高活躍/高風險
        cond_B = (src_feat < self.low_thresh) & (dst_feat > self.high_thresh)
        
        # 取聯集 (Bitwise OR) 構成最終異質遮罩
        mask_hetero = cond_A | cond_B
        
        # 3. 執行 In-place 強制覆寫 (-1.0)
        W_updated = W_current.copy()
        W_updated[mask_hetero] = self.weight
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        overwritten_count = int(np.sum(mask_hetero))
        total_edges = len(W_current)
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'overwritten_edges': overwritten_count,
            'overwrite_ratio': overwritten_count / total_edges if total_edges > 0 else 0.0
        }
        
        return W_updated, metrics