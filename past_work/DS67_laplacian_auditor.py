# utils/DS67_laplacian_auditor.py
import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, Tuple

class LaplacianInterpretabilityAuditor:
    """
    階段 6.7：拉普拉斯矩陣微觀實證與頻譜邊界檢驗器。
    剖析特定節點的拉普拉斯 Row，驗證「影響力壓縮」與「反平滑 (Anti-smoothing) 張力」。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def find_hub_node(self, L_tilde: sp.csr_matrix) -> int:
        """
        利用 CSR 矩陣的 indptr 陣列，動態找出當下時間快照中，
        擁有最多活躍連線 (非零元素最多) 的超級節點 ID。
        """
        # indptr 的差值即為每一 Row 的非零元素數量 (NNZ per row)
        nnz_per_row = np.diff(L_tilde.indptr)
        hub_node_id = int(np.argmax(nnz_per_row))
        return hub_node_id

    def audit_node(self, L_tilde: sp.csr_matrix, node_id: int) -> Dict[str, Any]:
        """
        提取並分析單一節點在拉普拉斯矩陣中的拓樸力學結構。
        """
        # 1. 提取指定節點的 Row
        row = L_tilde.getrow(node_id)
        
        # 2. 提取對角線元素 (自身慣性能量)
        # 注意：若因孤立節點被 eliminate_zeros 剔除，這裡仍能正確取得 0.0
        diag_val = L_tilde[node_id, node_id]

        # 3. 分離非對角線元素 (外部推拉力)
        off_diagonals = row.data[row.indices != node_id]

        # 4. 頻譜檢驗：Row Sum
        row_sum = row.sum()

        # 5. 力場解析
        repulsion_forces = off_diagonals[off_diagonals > 0]
        attraction_forces = off_diagonals[off_diagonals < 0]

        metrics = {
            'node_id': node_id,
            # 修正 Bug：直接使用 off_diagonals 的長度作為連線數，不受對角線是否被剔除的影響
            'degree_nnz': len(off_diagonals), 
            'diag_val': float(diag_val),
            'row_sum': float(row_sum),
            'max_attraction': float(attraction_forces.min()) if len(attraction_forces) > 0 else 0.0,
            'max_repulsion': float(repulsion_forces.max()) if len(repulsion_forces) > 0 else 0.0,
            'repulsion_edge_count': len(repulsion_forces),
            'attraction_edge_count': len(attraction_forces)
        }
        return metrics

    def find_heterophilic_disguise_node(self, L_tilde: sp.csr_matrix) -> int:
        """
        從全矩陣中尋找一個承受強烈「異質推斥力」的代表性詐騙節點。
        """
        coo = L_tilde.tocoo()
        mask = (coo.data > 0.1) & (coo.row != coo.col)
        hetero_rows = coo.row[mask]
        
        if len(hetero_rows) > 0:
            return int(hetero_rows[0])
        return -1