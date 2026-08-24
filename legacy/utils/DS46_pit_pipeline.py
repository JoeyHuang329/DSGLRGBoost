import numpy as np
import pandas as pd
import scipy.sparse as sp
import time
from typing import Dict, Any, Iterator, Tuple
from .DS42_pit_slicer import ZeroCopyPITSlicer
from .DS43_csr_constructor import DynamicCSRConstructor
from .DS44_adaptive_regularization import TopologicalGatingFunction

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