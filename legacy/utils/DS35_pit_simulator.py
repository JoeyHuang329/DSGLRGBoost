# utils/pit_simulator.py
import pandas as pd
import numpy as np
from typing import Dict, Any, Iterator, Tuple

class PointInTimeSimulator:
    """
    PIT (Point-in-Time) 動態圖滑動視窗模擬器。
    確保在 Validation 與 Test 階段的推論過程中，網路拓樸隨時間嚴格、單調地增長。
    """
    def __init__(self, config: Dict[str, Any], temporal_edges: pd.DataFrame, node_birth_times: np.ndarray):
        self.config = config
        # 確保邊界列表已經按時間排序 (極度重要，加速二元搜尋或切片)
        self.temporal_edges = temporal_edges.sort_values('timestamp').reset_index(drop=True)
        self.node_birth_times = node_birth_times
        self.step_size = config.get('inference_pipeline', {}).get('time_window_step', 1)

    def generate_streaming_batches(self, phase: str, target_nodes: pd.Series) -> Iterator[Tuple[int, np.ndarray, pd.DataFrame]]:
        """
        產生器函數 (Generator)。
        產出：(當前時間戳, 該時間戳需預測的目標節點 ID 陣列, 截至該時間戳的合法圖快照)
        """
        if phase == 'val':
            start_t = self.config['temporal_splits']['train_end'] + 1
            end_t = self.config['temporal_splits']['val_end']
        elif phase == 'test':
            start_t = self.config['temporal_splits']['val_end'] + 1
            end_t = self.config['temporal_splits']['test_end']
        else:
            raise ValueError("PIT 模擬器僅適用於 val 或 test 階段")

        print(f"\n[PIT Simulator] 啟動流式推論管線 | 階段: {phase.upper()} | 時間區間: {start_t} ~ {end_t}")
        
        # 將目標節點依據其誕生時間分組，這是推論的 Batch 基準
        # target_nodes 是一個 Index 為 node_id, Value 為 label 的 Series
        target_df = pd.DataFrame({
            'node_id': target_nodes.index,
            'label': target_nodes.values,
            'birth_time': self.node_birth_times[target_nodes.index]
        })
        
        # 只保留屬於當前階段時間窗的目標節點
        phase_targets = target_df[(target_df['birth_time'] >= start_t) & (target_df['birth_time'] <= end_t)]
        
        # 依時間步推進 (Sliding Window)
        for current_t in range(start_t, end_t + 1, self.step_size):
            # 1. 找出這個 Time Step 需要被預測的節點
            batch_nodes = phase_targets[phase_targets['birth_time'] == current_t]['node_id'].values
            
            if len(batch_nodes) == 0:
                continue # 若此時間點無標籤節點需預測，直接跳過以加速
                
            # 2. 高效截斷圖譜：利用 Pandas 的向量化特性獲取歷史視角
            # (在生產環境中，這裡可改用 numpy searchsorted 進一步壓榨效能)
            valid_edges_view = self.temporal_edges[self.temporal_edges['timestamp'] <= current_t]
            
            yield current_t, batch_nodes, valid_edges_view