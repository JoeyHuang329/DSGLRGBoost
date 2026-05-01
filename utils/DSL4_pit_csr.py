import numpy as np
import pandas as pd
import time
from typing import Dict, Any, Iterator, Tuple
import scipy.sparse as sp

# utils/DS41_coo_builder.py
class TemporalCOOBuilder:
    """
    時序座標矩陣建構器 (Temporal COO Array Builder)。
    將笨重的 Pandas DataFrame 轉換為四個平行、輕量且記憶體連續的 Numpy 1D 陣列。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config.get('matrix_construction', {})
        self.default_weight = self.config.get('default_edge_weight', 1.0)
        
        # 解析資料型態以優化記憶體
        self.idx_dtype = getattr(np, self.config.get('dtype_index', 'int32'))
        self.wt_dtype = getattr(np, self.config.get('dtype_weight', 'float32'))

    def build_from_dataframe(self, edges_df: pd.DataFrame, phase: str = "train") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        從截斷後的歷史邊界 DataFrame 萃取平行一維陣列。
        回傳: (row_indices, col_indices, edge_weights, edge_times)
        """
        print(f"\n[COO Builder] 啟動平行 1D 陣列預配置 | 目標階段: {phase.upper()}")
        
        # 1. 萃取基礎拓樸座標
        row_indices = edges_df['source'].values.astype(self.idx_dtype)
        col_indices = edges_df['target'].values.astype(self.idx_dtype)
        
        # 2. 萃取時間戳 (直接沿用 idx_dtype 即可，因為時間步 821 遠小於 int32 上限)
        edge_times = edges_df['timestamp'].values.astype(self.idx_dtype)
        
        # 3. 預配置權重陣列 (全為 1.0，等待 4.2 階段賦予 Signed 符號)
        edge_weights = np.full(len(row_indices), self.default_weight, dtype=self.wt_dtype)
        
        # 4. 記憶體稽核報告
        original_mem = edges_df.memory_usage(deep=True).sum() / (1024 ** 2)
        
        # 計算 Numpy arrays 的記憶體佔用
        arr_mem = (row_indices.nbytes + col_indices.nbytes + edge_times.nbytes + edge_weights.nbytes) / (1024 ** 2)
        
        print(f"  * 邊界總數 |E|: {len(row_indices):,}")
        print(f"  * 記憶體佈局: Structure of Arrays (SoA) - 4 Parallel 1D Arrays")
        print(f"  * 記憶體佔用比較 (DataFrame vs Numpy): {original_mem:.2f} MB -> {arr_mem:.2f} MB")
        print(f"  * 壓縮率達 {((original_mem - arr_mem) / original_mem):.2%}，準備進入極速運算模式。")
        
        return row_indices, col_indices, edge_weights, edge_times
    
# utils/DS42_pit_slicer.py
class ZeroCopyPITSlicer:
    """
    PIT 零拷貝切片引擎。
    利用時間單調性與二元搜尋，在 $O(\log E)$ 複雜度內產生無記憶體拷貝的圖快照視圖。
    """
    def __init__(self, config: Dict[str, Any], rows: np.ndarray, cols: np.ndarray, weights: np.ndarray, times: np.ndarray):
        self.config = config
        self.rows = rows
        self.cols = cols
        self.weights = weights
        self.times = times
        
        # 嚴謹的系統斷言：保證時序陣列連續且單調遞增，這是 searchsorted 成功的先決條件
        assert self.times.flags.c_contiguous, "效能警告：Times 陣列在記憶體中不連續！"
        assert np.all(np.diff(self.times) >= 0), "致命錯誤：Times 陣列未呈現嚴格單調遞增，無法使用 O(log N) 切片！"

    def get_snapshot_at_T(self, current_t: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        獲取時間點 T 的圖拓樸視圖 (View)。
        """
        # 1. 核心加速：使用二元搜尋找到第一個大於 current_t 的索引位置 (side='right')
        # 複雜度從 O(E) 降至 O(log E)
        cutoff_idx = np.searchsorted(self.times, current_t, side='right')
        
        # 2. 基礎切片 (Basic Slicing)：回傳的只是原陣列的記憶體指標 (Pointer)，不發生複製
        v_rows = self.rows[:cutoff_idx]
        v_cols = self.cols[:cutoff_idx]
        v_weights = self.weights[:cutoff_idx]
        v_times = self.times[:cutoff_idx]
        
        return v_rows, v_cols, v_weights, v_times
    
# utils/DS43_csr_constructor.py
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
    
# utils/DS44_adaptive_regularization.py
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
    
# utils/DS45_degree_tracker.py
class DynamicDegreeTracker:
    """
    動態時序度數追蹤器 (Dynamic Temporal Degree Tracker)。
    高效計算當下時間點 T 的度數陣列，並生成防溢位的 D^{-1/2} 正規化乘子。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        norm_config = config.get('degree_normalization', {})
        self.epsilon = float(norm_config.get('epsilon', 1e-8))
        self.total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)

    def compute_degree_multipliers(self, csr_mat: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        利用 CSR 矩陣特性，計算 out-degree 與 in-degree 的 D^{-1/2} 正規化乘子。
        回傳: (row_inv_sqrt, col_inv_sqrt, 運算耗時_毫秒)
        """
        start_time = time.perf_counter()

        # 1. 極速提取度數：CSR 的 sum 操作在底層由 C 語言執行
        # axis=1 代表 Row-sum (Out-degree)，axis=0 代表 Col-sum (In-degree)
        # .A1 將回傳的矩陣扁平化為 1D Numpy Array
        out_degrees = csr_mat.sum(axis=1).A1
        in_degrees = csr_mat.sum(axis=0).A1

        # 2. 物理防護線：加上極小值 epsilon，防止除以零的致命錯誤
        safe_out_degrees = out_degrees + self.epsilon
        safe_in_degrees = in_degrees + self.epsilon

        # 3. 向量化計算負二次方根 D^{-1/2}
        row_inv_sqrt = np.power(safe_out_degrees, -0.5).astype(np.float32)
        col_inv_sqrt = np.power(safe_in_degrees, -0.5).astype(np.float32)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return row_inv_sqrt, col_inv_sqrt, elapsed_ms

# utils/DS46_pit_pipeline.py  
class PITTemporalPipeline:
    """
    動態圖非同步歷史快照產生器管線。
    整合零拷貝切片、CSR重構、閘門自適應與防溢位度數計算，提供極低記憶體佔用的 Iterator。
    """
    def __init__(self, config: Dict[str, Any], slicer: ZeroCopyPITSlicer):
        self.config = config
        self.slicer = slicer
        self.csr_constructor = DynamicCSRConstructor(config)
        self.gating_function = TopologicalGatingFunction(config)
        
        # 修正後的度數防護設定
        self.use_pseudoinverse = config.get('degree_normalization', {}).get('use_pseudoinverse', True)

    def _compute_pseudoinverse_degree(self, degrees: np.ndarray) -> np.ndarray:
        """實作嚴謹的偽反矩陣度數正規化 (Moore-Penrose Pseudoinverse)"""
        inv_sqrt = np.zeros_like(degrees, dtype=np.float32)
        mask = degrees > 0  # 只針對度數大於 0 的節點計算
        inv_sqrt[mask] = np.power(degrees[mask], -0.5)
        return inv_sqrt

    def generate_batches(self, 
                         phase: str, 
                         target_nodes_df: pd.DataFrame, 
                         node_features: pd.DataFrame) -> Iterator[Tuple[int, np.ndarray, np.ndarray, Dict[str, Any]]]:
        """
        核心產生器：隨時間軸推進，即時吐出訓練/推論所需的批次資料與圖譜環境。
        回傳: (時間點 T, X_batch 特徵矩陣, y_batch 標籤, graph_context 圖譜參數包)
        """
        print(f"\n[Pipeline] 啟動非同步 PIT 快照管線 | 階段: {phase.upper()}")
        
        # 依照時間排序目標節點，確保流式處理順序
        target_nodes_df = target_nodes_df.sort_values('birth_time')
        unique_times = target_nodes_df['birth_time'].unique()

        for T in unique_times:
            # 1. 抓取當下時間步的目標實體 (Nodes to predict)
            batch_df = target_nodes_df[target_nodes_df['birth_time'] == T]
            batch_indices = batch_df['node_id'].values
            y_batch = batch_df['label'].values
            
            # 獲取樹模型所需的表格特徵 (X_batch)
            X_batch = node_features.iloc[batch_indices].values

            # 2. 觸發 4.2 零拷貝切片
            v_rows, v_cols, v_weights, v_times = self.slicer.get_snapshot_at_T(T)
            
            # 3. 觸發 4.3 動態 CSR 重構
            csr_mat, _ = self.csr_constructor.build_csr(v_rows, v_cols, v_weights)
            
            # 4. 觸發 4.4 預熱期閘門評估
            lambda_t, gating_metrics = self.gating_function.evaluate_lambda(csr_mat, T)
            
            # 5. 觸發 4.5 修正版的度數追蹤 (Pseudoinverse)
            out_degrees = csr_mat.sum(axis=1).A1
            in_degrees = csr_mat.sum(axis=0).A1
            
            row_inv_sqrt = self._compute_pseudoinverse_degree(out_degrees)
            col_inv_sqrt = self._compute_pseudoinverse_degree(in_degrees)
            
            # 封裝圖譜環境變數
            graph_context = {
                'csr_mat': csr_mat,
                'row_inv_sqrt': row_inv_sqrt,
                'col_inv_sqrt': col_inv_sqrt,
                'lambda_t': lambda_t,
                'gating_status': gating_metrics['status']
            }
            
            # 透過 yield 實現 Lazy Evaluation
            yield T, X_batch, y_batch, graph_context