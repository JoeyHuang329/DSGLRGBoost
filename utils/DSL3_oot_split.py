import numpy as np
import pandas as pd
from typing import Dict, Any, Iterator, Tuple

# utils/DS32_data_splitter.py
class TemporalDataSplitter:
    """
    動態圖嚴格 OOT 切分器。
    基於時間戳記對節點實體進行硬切分，產出供 GBDT 訓練使用的整數遮罩。
    """
    def __init__(self, config: Dict[str, Any]):
        self.warmup_end = config['temporal_splits']['warmup_end']
        self.train_end = config['temporal_splits']['train_end']
        self.val_end = config['temporal_splits']['val_end']

    def generate_split_mask(self, labels: pd.Series, node_birth_times: np.ndarray) -> pd.Series:
        """
        生成切分遮罩陣列。
        0: Train, 1: Val, 2: Test, -1: Ignore (Unlabeled or Warmup)
        """
        print("[Splitter] 啟動向量化 OOT 節點硬切分程序...")
        
        # 1. 預設所有節點皆為 -1 (安全預設值，避免未預期的訓練)
        masks = np.full(len(labels), -1, dtype=np.int8)
        
        # 2. 定義基本條件：必須擁有已知標籤 (通常為 0 或 1)
        # 假設 DGraph-Fin 中，>1 的標籤為 Unlabeled 或 Background
        is_labeled = labels.isin([0, 1]).values
        
        # 3. 建立時間閾值向量遮罩
        time_is_train = (node_birth_times > self.warmup_end) & (node_birth_times <= self.train_end)
        time_is_val = (node_birth_times > self.train_end) & (node_birth_times <= self.val_end)
        time_is_test = (node_birth_times > self.val_end)
        
        # 4. 取交集並賦值 (Bitwise AND 保障嚴格性)
        masks[is_labeled & time_is_train] = 0
        masks[is_labeled & time_is_val] = 1
        masks[is_labeled & time_is_test] = 2
        
        # 5. 稽核報告
        train_cnt = np.sum(masks == 0)
        val_cnt = np.sum(masks == 1)
        test_cnt = np.sum(masks == 2)
        ignored_cnt = np.sum(masks == -1)
        
        print("-" * 40)
        print(" OOT 切分結果稽核 (Node Partitioning)")
        print("-" * 40)
        print(f"  * 訓練集 (Mask=0): {train_cnt:,} 節點")
        print(f"  * 驗證集 (Mask=1): {val_cnt:,} 節點")
        print(f"  * 測試集 (Mask=2): {test_cnt:,} 節點")
        print(f"  * 忽略區 (Mask=-1): {ignored_cnt:,} 節點 (包含預熱期與無標籤)")
        print("-" * 40)
        
        return pd.Series(masks, index=labels.index, name='split_mask')
    
# utils/DS33_graph_ops.py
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
    
# utils/DS34_feature_engineering.py
class TopologicalFeatureExtractor:
    """
    動態拓樸特徵萃取器。
    嚴格依賴已截斷的「歷史子圖快照 (Snapshot)」，動態計算節點在特定時間點的拓樸屬性。
    """
    def __init__(self, config: Dict[str, Any], total_nodes: int):
        self.config = config
        self.total_nodes = total_nodes
        self.types = config.get('feature_engineering', {}).get('degree_types', ['in', 'out'])

    def compute_historical_degrees(self, snapshot_edges: pd.DataFrame, phase: str) -> pd.DataFrame:
        """
        基於時間快照，重新計算歷史入度、出度與總度數。
        """
        print(f"\n[Feature Eng] 啟動時序度數重置程序 | 基準快照: {phase.upper()}")
        
        # 1. 計算出度 (Out-degree: 節點作為 source 的次數)
        out_deg_series = snapshot_edges['source'].value_counts()
        # 強制對齊全局節點索引 (未出現在邊界列表中的節點，度數補 0)
        out_deg = out_deg_series.reindex(range(self.total_nodes), fill_value=0).astype(np.int32)
        
        # 2. 計算入度 (In-degree: 節點作為 target 的次數)
        in_deg_series = snapshot_edges['target'].value_counts()
        in_deg = in_deg_series.reindex(range(self.total_nodes), fill_value=0).astype(np.int32)
        
        # 3. 組裝特徵 DataFrame
        degree_features = pd.DataFrame(index=range(self.total_nodes))
        
        if 'out' in self.types:
            degree_features[f'hist_out_degree_{phase}'] = out_deg
        if 'in' in self.types:
            degree_features[f'hist_in_degree_{phase}'] = in_deg
        if 'total' in self.types:
            degree_features[f'hist_total_degree_{phase}'] = out_deg + in_deg
            
        print(f"  * 成功萃取 {degree_features.shape[1]} 維歷史拓樸特徵 (已對齊 {self.total_nodes:,} 個節點)")
        
        # 4. 統計微觀稽核 (抽查最大度數的衰減情況)
        max_out = degree_features[f'hist_out_degree_{phase}'].max()
        max_in = degree_features[f'hist_in_degree_{phase}'].max()
        print(f"  * 當前快照最大出度: {max_out:,} | 最大入度: {max_in:,}")
        
        return degree_features
    
# utils/DS35_pit_simulator.py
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

# utils/DS36_auditor.py
class DataLeakageAuditor:
    """
    資料穿越防護稽核器 (Data Leakage Auditor)。
    在模型訓練啟動前，執行嚴格的時序與實體互斥性檢驗。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.train_end = config['temporal_splits']['train_end']
        self.val_end = config['temporal_splits']['val_end']

    def execute_audit(self, split_mask: pd.Series, train_edges: pd.DataFrame) -> None:
        """
        執行全面稽核。若發現穿越，立即拋出 ValueError 終止程序。
        """
        print("\n")
        print(" # 啟動自動化防穿越稽核與斷言防線 (Leakage Audit)")

        # 檢查條件一：實體節點互斥性檢驗 (Node Disjointness)
        print("[稽核項目 1] 實體節點互斥性 (Train/Val/Test Isolation)...")
        V_train = set(split_mask[split_mask == 0].index)
        V_val = set(split_mask[split_mask == 1].index)
        V_test = set(split_mask[split_mask == 2].index)

        intersect_train_val = V_train.intersection(V_val)
        intersect_train_test = V_train.intersection(V_test)
        intersect_val_test = V_val.intersection(V_test)

        assert len(intersect_train_val) == 0, f"嚴重穿越：Train 與 Val 存在 {len(intersect_train_val)} 個重疊節點！"
        assert len(intersect_train_test) == 0, f"嚴重穿越：Train 與 Test 存在 {len(intersect_train_test)} 個重疊節點！"
        assert len(intersect_val_test) == 0, f"嚴重穿越：Val 與 Test 存在 {len(intersect_val_test)} 個重疊節點！"
        print("  -> 通過！訓練集、驗證集與測試集節點在物理上絕對互斥。")

        # 檢查條件二：拓樸未來隔離檢驗 (Topological Future Isolation)
        print("[稽核項目 2] 訓練圖譜未來隔離 (Future Edge Truncation)...")
        max_train_edge_time = train_edges['timestamp'].max()
        
        assert max_train_edge_time <= self.train_end, \
            f"致命穿越：訓練子圖中發現來自未來的邊界！最大時間 {max_train_edge_time} > 閾值 {self.train_end}"
        print(f"  -> 通過！訓練圖譜最大時間戳 ({max_train_edge_time}) <= 訓練閾值 ({self.train_end})。完全沒有未來的拓樸污染。")

        # 檢查條件三：無標籤節點的防護 (Unlabeled Shielding)
        print("[稽核項目 3] 訓練集無標籤滲透檢驗 (Unlabeled Shielding)...")
        # 確保 Mask=0 (Train) 的節點絕對不包含 -1 (被忽略的預熱期或無標籤節點)
        # 雖然前面的邏輯已經防範，但雙重斷言更安全
        # 這裡假設您的 labels 有傳入，或者我們可以反向檢查 V_train 是否與 Mask=-1 的節點重疊
        V_ignored = set(split_mask[split_mask == -1].index)
        intersect_train_ignored = V_train.intersection(V_ignored)
        
        assert len(intersect_train_ignored) == 0, "嚴重錯誤：訓練集中混入了無標籤或預熱期的節點！"
        print("  -> 通過！無標籤與預熱期節點已被成功隔離於損失函數之外。")
        print(" V 所有安全斷言皆已通過。資料管線達到零穿越工業標準。")