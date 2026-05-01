# utils/DS57_global_auditor.py
# 以 $\mathcal{O}(|E|)$ 的時間複雜度，精算整個 $W_{final}$ 的物理特徵
import numpy as np
import time
from typing import Dict, Any, Tuple

class SignedGraphAuditor:
    """
    全域符號圖體檢與分佈特徵萃取器 (Global Signed Graph Auditor)。
    負責在權重陣列寫入圖引擎前，執行最後的統計驗證與論文級別的數據產出。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('global_audit', {})
        self.enabled = rules.get('enable_audit', True)
        self.tol = float(rules.get('expert_tolerance', 1e-6))

    def audit_final_weights(self, W_final: np.ndarray) -> Dict[str, Any]:
        """
        精算 W_final 的分佈特徵、動差與專家干預比例。
        """
        start_time = time.perf_counter()
        
        if not self.enabled:
            return {'elapsed_ms': 0.0}

        total_edges = len(W_final)
        if total_edges == 0:
            raise ValueError("嚴重錯誤：傳入的權重陣列為空！")

        # 1. 基礎符號分佈盤點 (Sign Distribution)
        pos_edges = int(np.sum(W_final > 0))
        neg_edges = int(np.sum(W_final < 0))
        zero_edges = int(np.sum(W_final == 0))

        # 2. 專家干預比例盤點 (Domain Expert Intervention)
        # 尋找極度接近 1.0 (同質共犯) 與 -1.0 (異質偽裝) 的邊界
        expert_pos = int(np.sum(np.abs(W_final - 1.0) < self.tol))
        expert_neg = int(np.sum(np.abs(W_final - (-1.0)) < self.tol))
        total_expert = expert_pos + expert_neg

        # 3. 統計動差與能量 (Statistical Moments & Energy)
        mean_val = float(np.mean(W_final))
        variance_val = float(np.var(W_final))
        
        # 絕對能量 (Absolute Energy)：衡量整個網路的「連繫強度」總和
        # 這對後續拉普拉斯矩陣的特徵值分佈有決定性影響
        total_energy = float(np.sum(np.abs(W_final)))

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metrics = {
            'elapsed_ms': elapsed_ms,
            'total_edges': total_edges,
            'distribution': {
                'positive': pos_edges,
                'negative': neg_edges,
                'zero': zero_edges
            },
            'expert_intervention': {
                'expert_positive': expert_pos,
                'expert_negative': expert_neg,
                'total_expert': total_expert,
                'intervention_ratio': total_expert / total_edges
            },
            'statistics': {
                'mean': mean_val,
                'variance': variance_val,
                'total_energy': total_energy,
                'avg_energy': total_energy / total_edges
            }
        }
        
        return metrics