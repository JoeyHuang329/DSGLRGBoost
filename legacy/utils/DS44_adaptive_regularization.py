# utils/adaptive_regularization.py
import scipy.sparse as sp
from typing import Dict, Any, Tuple

class TopologicalGatingFunction:
    """
    拓樸預熱期閘門函數 (Topological Burn-in Gating Function)。
    監測動態圖的發展成熟度，自適應地開啟或關閉拉普拉斯正則化。
    """
    def __init__(self, config: Dict[str, Any]):
        gating_config = config.get('regularization_gating', {})
        self.is_enabled = gating_config.get('enable_adaptive_lambda', True)
        self.base_lambda = gating_config.get('base_lambda', 0.1)
        self.burn_in_min_edges = gating_config.get('burn_in_min_edges', 500000)
        self.total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)

    def evaluate_lambda(self, csr_mat: sp.csr_matrix, current_t: int) -> Tuple[float, dict]:
        """
        評估當下時間點 T 的拓樸狀態，核發動態正則化係數。
        """
        current_edges = csr_mat.nnz
        avg_degree = current_edges / self.total_nodes if self.total_nodes > 0 else 0

        # 若未啟用自適應，直接回傳常數
        if not self.is_enabled:
            return self.base_lambda, {"status": "STATIC", "edges": current_edges, "avg_degree": avg_degree}

        # 閘門邏輯：物理邊數檢驗
        if current_edges < self.burn_in_min_edges:
            dynamic_lambda = 0.0
            status = "OFF (雜訊預熱期 - 網路過於稀疏)"
        else:
            dynamic_lambda = self.base_lambda
            status = "ON (穩態拓樸期 - 達到臨界質量)"

        metrics = {
            "status": status,
            "edges": current_edges,
            "avg_degree": avg_degree,
            "threshold": self.burn_in_min_edges
        }

        return dynamic_lambda, metrics