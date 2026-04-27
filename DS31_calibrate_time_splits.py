import numpy as np
import pandas as pd
from data_loaders.dgraph_loader import DGraphFinLoader

def calibrate_oot_splits(config_dict: dict):
    print("啟動全局時間軸映射與動態切點勘定 (OOT Calibration)...")
    
    # 1. 初始化 Loader 並獲取基礎資料
    loader = DGraphFinLoader(config_dict)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    
    nodes_df = loader.get_node_features()
    edges_df = loader.get_temporal_edges()
    labels = loader.get_labels()
    
    # 2. 獲取每個節點的誕生時間 (基於 target 被連線的最早時間或 source 發起時間)
    # 利用 loader 中已對齊的 birth times
    node_birth_times = loader._node_birth_times
    
    # 建立標籤與時間的映射 DataFrame
    temporal_df = pd.DataFrame({
        'node_id': np.arange(len(labels)),
        'label': labels.values,
        'timestamp': node_birth_times
    })
    
    # 濾除無標籤節點 (Label != 0 且 Label != 1)
    labeled_df = temporal_df[temporal_df['label'].isin([0, 1])].copy()
    total_labeled = len(labeled_df)
    
    print(f"\n[物理切分點計算]")
    print(f"有效標籤節點總數: {total_labeled:,}")
    
    # 3. 處理預熱期限制
    warmup_threshold = 51 # 根據 EDA 報告證據
    valid_labeled_df = labeled_df[labeled_df['timestamp'] > warmup_threshold]
    discarded_nodes = len(labeled_df) - len(valid_labeled_df)
    print(f"排除預熱期 (Timestamp <= {warmup_threshold}) 標籤節點數: {discarded_nodes:,}")
    
    # 4. 根據累積密度勘定 OOT 切點 (比例設定為 70% Train, 15% Val, 15% Test)
    # 必須以 timestamp 排序來確保無未來穿越
    valid_labeled_df = valid_labeled_df.sort_values('timestamp')
    
    train_idx = int(len(valid_labeled_df) * 0.70)
    val_idx = int(len(valid_labeled_df) * 0.85)
    
    t_train = valid_labeled_df.iloc[train_idx]['timestamp']
    t_val = valid_labeled_df.iloc[val_idx]['timestamp']
    t_max = valid_labeled_df['timestamp'].max()
    
    # 5. 驗證切分後的詐騙分佈 (確保每個階段都有 Fraud 樣本)
    train_df = valid_labeled_df[valid_labeled_df['timestamp'] <= t_train]
    val_df = valid_labeled_df[(valid_labeled_df['timestamp'] > t_train) & (valid_labeled_df['timestamp'] <= t_val)]
    test_df = valid_labeled_df[valid_labeled_df['timestamp'] > t_val]
    
    def print_stats(name, df, t_start, t_end):
        fraud_cnt = (df['label'] == 1).sum()
        total_cnt = len(df)
        ratio = fraud_cnt / total_cnt if total_cnt > 0 else 0
        print(f"  * {name} ({t_start} < T <= {t_end}): 總樣本 {total_cnt:,} | 詐騙數 {fraud_cnt:,} ({ratio:.2%})")

    print("\n[OOT 動態切分結果建議]")
    print_stats("Train", train_df, warmup_threshold, t_train)
    print_stats("Validation", val_df, t_train, t_val)
    print_stats("Test", test_df, t_val, t_max)
    
    print("\n[YAML 設定檔建議]")
    print("請將以下切點更新至 configs/dgraph_fin.yaml:")
    print("temporal_splits:")
    print(f"  warmup_end: {warmup_threshold}")
    print(f"  train_end: {t_train}")
    print(f"  val_end: {t_val}")

if __name__ == "__main__":
    dummy_config = {'raw_data_path': 'data/raw/dgraphfin.npz'}
    calibrate_oot_splits(dummy_config)