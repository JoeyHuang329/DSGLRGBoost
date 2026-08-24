# utils/csr_constructor.py
import scipy.sparse as sp
import numpy as np
import time
from typing import Dict, Any, Tuple

class DynamicCSRConstructor:
    """
    動態 CSR 稀疏矩陣建構器。
    接收零拷貝切片的 COO 1D 陣列，以極低延遲重構為適用於 SpMV 數學運算的 CSR 格式。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        # 嘗試從配置讀取全局節點數；若未提供，稍後改從切片陣列推斷
        self.num_nodes = config.get('dataset', {}).get('total_nodes')

    def build_csr(self, v_rows: np.ndarray, v_cols: np.ndarray, v_weights: np.ndarray) -> Tuple[sp.csr_matrix, float]:
        """
        將零拷貝視圖轉換為 CSR 矩陣。
        回傳: (CSR 矩陣物件, 構建耗時_毫秒)
        """
        if self.num_nodes is None:
            inferred_nodes = int(max(v_rows.max(), v_cols.max()) + 1)
            self.num_nodes = inferred_nodes
            print(f"[CSR Constructor] 未提供 total_nodes，改從 COO 切片推斷節點數: {self.num_nodes:,}")

        start_time = time.perf_counter()
        
        # 利用 scipy.sparse 的底層建構子，直接吃入 1D Numpy 陣列
        # 指定 shape 極度重要，這保證了矩陣恆定為 |V| x |V|
        csr_mat = sp.csr_matrix(
            (v_weights, (v_rows, v_cols)), 
            shape=(self.num_nodes, self.num_nodes)
        )
        
        # scipy 預設可能會產生重複座標 (若原始資料不潔)，此操作可確保記憶體連續且唯一
        csr_mat.sum_duplicates() 
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        return csr_mat, elapsed_ms