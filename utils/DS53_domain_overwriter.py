# utils/DS53_domain_overwriter.py
import numpy as np
import time
from typing import Dict, Any, Tuple

class DomainKnowledgeOverwriter:
    """
    業務領域驅動之符號強制覆寫器 (Domain-Driven Sign Overwriter)。
    基於專家規則 (如相同設備、相同 IP 等)，強制修正純數學計算的基礎權重。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('domain_rules', {})
        self.enabled = rules.get('enable_homophilic_overwrite', True)
        self.overwrite_weight = float(rules.get('overwrite_weight', 1.0))
        self.critical_indices = rules.get('critical_feature_indices', [])
        self.tol = float(rules.get('match_tolerance', 1e-5))

    def apply_homophilic_rules(self, 
                               W_base: np.ndarray, 
                               X_src: np.ndarray, 
                               X_dst: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        利用向量化布林遮罩，找出關鍵特徵完全一致的連線，並強制覆寫為強正向權重。
        """
        start_time = time.perf_counter()
        
        # 若未啟用或未設定關鍵特徵，直接回傳原權重
        if not self.enabled or len(self.critical_indices) == 0:
            return W_base, {'elapsed_ms': 0.0, 'overwritten_edges': 0, 'overwrite_ratio': 0.0}

        # 1. 萃取關鍵特徵子矩陣 (Shape: |E| x len(critical_indices))
        X_src_crit = X_src[:, self.critical_indices]
        X_dst_crit = X_dst[:, self.critical_indices]
        
        # 2. 向量化差異計算與布林遮罩生成
        # 使用絕對誤差小於容差 (tol) 來判斷浮點數是否「相等」
        # np.all(..., axis=1) 代表「指定的所有關鍵特徵都必須同時匹配」
        diff = np.abs(X_src_crit - X_dst_crit)
        mask_homo = np.all(diff < self.tol, axis=1)
        
        # 3. 執行 O(1) 記憶體複雜度的 In-place 強制覆寫
        # 將遮罩命中的邊界權重強制設為 1.0
        W_updated = W_base.copy() # 避免直接修改原始傳入的陣列
        W_updated[mask_homo] = self.overwrite_weight
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        overwritten_count = int(np.sum(mask_homo))
        total_edges = len(W_base)
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'overwritten_edges': overwritten_count,
            'overwrite_ratio': overwritten_count / total_edges if total_edges > 0 else 0
        }
        
        return W_updated, metrics