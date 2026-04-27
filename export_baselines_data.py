# export_baselines_data.py
import os
import yaml
import pandas as pd
from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DS32_data_splitter import TemporalDataSplitter
from utils.DS33_graph_ops import TemporalGraphBuilder
from utils.DS34_feature_engineering import TopologicalFeatureExtractor

def export_baseline_datasets():
    print("="*70)
    print(" 啟動 Baseline 基準模型靜態資料集交接匯出程序")
    print("="*70)

    # ---------------------------------------------------------
    # 步驟一：基礎環境初始化與嚴格切分
    # ---------------------------------------------------------
    print("\n[步驟 1] 基礎環境初始化與資料載入...")
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    # 避免執行耗時的 EDA，我們直接呼叫底層載入與排序方法
    loader.load_raw_data()
    loader.enforce_time_sorting()
    
    node_features = loader.get_node_features()
    labels = loader.get_labels()
    temporal_edges = loader.get_temporal_edges()
    node_birth_times = loader._node_birth_times
    total_nodes = len(node_features)
    
    # 執行嚴格 OOT 節點切分
    splitter = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(labels, node_birth_times)
    
    # 實例化拓樸工具
    builder = TemporalGraphBuilder(config)
    extractor = TopologicalFeatureExtractor(config, total_nodes)

    # 定義輔助函數：負責特定階段的過濾、截斷、萃取與合併
    def prepare_phase_dataset(phase_name: str, mask_value: int) -> pd.DataFrame:
        print(f"\n[步驟處理] 正在構建 {phase_name.upper()} 集合...")
        
        # 1. 截斷：取得該階段合法邊界快照
        snapshot_edges = builder.extract_snapshot(temporal_edges, phase=phase_name)
        
        # 2. 萃取：基於合法快照重新計算全局節點的歷史度數
        historical_degrees = extractor.compute_historical_degrees(snapshot_edges, phase=phase_name)
        
        # 3. 過濾：只保留屬於該階段的節點 (利用 split_mask)
        phase_mask = (split_mask == mask_value)
        sub_features = node_features[phase_mask]
        sub_degrees = historical_degrees[phase_mask]
        sub_labels = labels[phase_mask].rename('label')
        
        # 4. 合併：將表格特徵、拓樸特徵、標籤水平拼接
        # 由於 index 是對齊的，直接 concat 即可保證資料不會錯位
        phase_df = pd.concat([sub_features, sub_degrees, sub_labels], axis=1)
        
        # 物理防呆斷言
        assert len(phase_df) == phase_mask.sum(), f"嚴重錯誤：{phase_name} 集合合併後資料筆數不符！"
        assert not phase_df.isnull().any().any(), f"嚴重錯誤：{phase_name} 集合產生了 NaN 缺失值！"
        
        return phase_df

    # ---------------------------------------------------------
    # 步驟二 & 三：各階段資料集實體化 (PIT 合法快照展平)
    # ---------------------------------------------------------
    # 這裡確保 Val 和 Test 不會偷看到未來的網路度數
    train_data_df = prepare_phase_dataset(phase_name='train', mask_value=0)
    val_data_df   = prepare_phase_dataset(phase_name='val',   mask_value=1)
    test_data_df  = prepare_phase_dataset(phase_name='test',  mask_value=2)

    # ---------------------------------------------------------
    # 步驟四：物理儲存 (Data Persistence)
    # ---------------------------------------------------------
    print("\n[步驟 4] 執行物理儲存 (Parquet 格式壓縮)...")
    output_dir = 'data/processed'
    os.makedirs(output_dir, exist_ok=True)
    
    train_path = os.path.join(output_dir, 'dgraph_fin_train.parquet')
    val_path   = os.path.join(output_dir, 'dgraph_fin_val.parquet')
    test_path  = os.path.join(output_dir, 'dgraph_fin_test.parquet')
    
    train_data_df.to_parquet(train_path, index=False)
    val_data_df.to_parquet(val_path, index=False)
    test_data_df.to_parquet(test_path, index=False)
    
    # ---------------------------------------------------------
    # 終端機稽核報告 (Audit Report)
    # ---------------------------------------------------------
    print("\n" + "="*70)
    print(" 交接資料集稽核報告 (Hand-off Audit Report)")
    print("="*70)
    
    def print_audit(name: str, df: pd.DataFrame, path: str):
        file_size_mb = os.path.getsize(path) / (1024 * 1024)
        fraud_ratio = df['label'].mean()
        print(f"  * {name.ljust(10)} | 維度: {df.shape[0]:>8,} 筆 x {df.shape[1]} 欄 | "
              f"詐騙比例: {fraud_ratio:.2%} | 檔案大小: {file_size_mb:.2f} MB")

    print_audit("Train", train_data_df, train_path)
    print_audit("Validation", val_data_df, val_path)
    print_audit("Test", test_data_df, test_path)
    print("="*70)
    print(" V 資料集匯出成功！請將 data/processed/ 下的 parquet 檔案交接給同仁。")

if __name__ == "__main__":
    export_baseline_datasets()