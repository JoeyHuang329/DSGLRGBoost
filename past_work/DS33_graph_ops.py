# utils/graph_ops.py
import pandas as pd
import numpy as np
from typing import Dict, Any

class TemporalGraphBuilder:
    """
    動態圖快照建構器 (Temporal Graph Snapshot Builder)
    負責物理性地截斷未來連線，確保圖特徵工程與 Laplacian 正則化絕對不會發生資訊穿越。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.train_end = config['temporal_splits']['train_end']
        self.val_end = config['temporal_splits']['val_end']
        self.test_end = config['temporal_splits']['test_end']

    def extract_snapshot(self, temporal_edges: pd.DataFrame, phase: str = 'train') -> pd.DataFrame:
        """
        根據指定階段 (train/val/test) 擷取合法時間窗內的歷史邊界快照。
        """
        print(f"\n[Graph Ops] 啟動拓樸邊緣截斷程序 | 目標階段: {phase.upper()}")
        
        # 1. 決定時間切點
        if phase == 'train':
            cutoff_time = self.train_end
        elif phase == 'val':
            cutoff_time = self.val_end
        elif phase == 'test':
            cutoff_time = self.test_end
        else:
            raise ValueError(f"未知的階段參數: {phase}")

        # 2. 物理性邊緣截斷 (向量化操作)
        # 只保留發生在 cutoff_time 之前(含)的邊
        snapshot_edges = temporal_edges[temporal_edges['timestamp'] <= cutoff_time].copy()
        
        # 3. 稽核報告
        original_edge_count = len(temporal_edges)
        snapshot_edge_count = len(snapshot_edges)
        dropped_edges = original_edge_count - snapshot_edge_count
        drop_ratio = dropped_edges / original_edge_count if original_edge_count > 0 else 0

        print(f"  * 全局總邊數: {original_edge_count:,}")
        print(f"  * 截斷時間點 (Cutoff Threshold): T <= {cutoff_time}")
        print(f"  * 快照子圖邊數: {snapshot_edge_count:,}")
        print(f"  * 物理剔除未來連線數: {dropped_edges:,} ({drop_ratio:.2%} 的未來污染被阻絕)")
        
        # 4. 防呆斷言：確保真的沒有未來邊
        assert snapshot_edges['timestamp'].max() <= cutoff_time, "嚴重錯誤：快照中仍殘留未來時間點的邊界！"
        
        return snapshot_edges.reset_index(drop=True)