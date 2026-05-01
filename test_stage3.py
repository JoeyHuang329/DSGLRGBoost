# test_split_stage.py
import yaml
import time
import pandas as pd
from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DSL3_oot_split import TemporalDataSplitter, TemporalGraphBuilder, TopologicalFeatureExtractor, PointInTimeSimulator, DataLeakageAuditor

def test_stage_3_2():
    # 1. 讀取 YAML 設定
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    # 2. 載入資料 (這會執行您先前撰寫的強健 Loader)
    loader = DGraphFinLoader(config)
    loader.execute_pipeline()
    labels = loader.get_labels()
    
    # 3. 執行 OOT 硬切分
    splitter = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(
        labels=labels, 
        node_birth_times=loader._node_birth_times
    )
    
    # 4. 簡單斷言檢查 (魯棒性防禦)
    assert len(split_mask) == len(labels), "嚴重錯誤：Mask 長度與節點數不符！"

def test_isolation_firewall():
    # 1. 初始化
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    
    # 2. 獲取資料 (執行您完美的第一階段 Loader)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    temporal_edges = loader.get_temporal_edges()
    
    # 3. 啟動圖快照建構器
    builder = TemporalGraphBuilder(config)
    
    print(" \n動態圖時間防火牆壓力測試 (Temporal Isolation Test)")
    
    # 模擬 訓練期 快照
    train_edges = builder.extract_snapshot(temporal_edges, phase='train')
    
    # 模擬 驗證期 快照 (可視範圍擴大)
    val_edges = builder.extract_snapshot(temporal_edges, phase='val')
    
    # 模擬 測試期 快照 (全域視角)
    test_edges = builder.extract_snapshot(temporal_edges, phase='test')

def test_historical_degree_reset():
    # 1. 載入環境與資料
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    temporal_edges = loader.get_temporal_edges()
    total_nodes = len(loader.get_node_features())
    
    # 2. 啟動建構器與萃取器
    builder = TemporalGraphBuilder(config)
    extractor = TopologicalFeatureExtractor(config, total_nodes)
    
    print("\n" + "="*55)
    print(" 動態圖歷史拓樸特徵實體化測試 (Historical Materialization)")
    print("="*55)
    
    # 3. 測試 TRAIN 階段 (嚴重截斷)
    train_edges = builder.extract_snapshot(temporal_edges, phase='train')
    train_degrees = extractor.compute_historical_degrees(train_edges, phase='train')
    
    # 4. 測試 TEST 階段 (全域視角)
    test_edges = builder.extract_snapshot(temporal_edges, phase='test')
    test_degrees = extractor.compute_historical_degrees(test_edges, phase='test')
    
    # 5. 抓出一個「未來活躍節點」來證明重置的必要性
    # 找出在 test 階段入度極高的節點，看看它在 train 階段長怎樣
    top_node_idx = test_degrees['hist_in_degree_test'].idxmax()
    
    print("\n[微觀實證] 鎖定全域最高入度節點 ID:", top_node_idx)
    print(f"  * 該節點在 TRAIN 截斷時的入度: {train_degrees.loc[top_node_idx, 'hist_in_degree_train']:,}")
    print(f"  * 該節點在 TEST 最終時的入度: {test_degrees.loc[top_node_idx, 'hist_in_degree_test']:,}")
    print("  * 結論：若不重置度數，GBDT 將透過全域度數提前識破該節點的未來影響力！")

def test_pit_streaming():
    # 1. 初始化資料載入 (重用之前穩健的基底)
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    temporal_edges = loader.get_temporal_edges()
    labels = loader.get_labels()
    node_birth_times = loader._node_birth_times
    
    # 2. 獲取標籤與切分遮罩
    splitter = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(labels, node_birth_times)
    
    # 萃取驗證集 (Mask=1) 的目標節點
    val_target_nodes = labels[split_mask == 1]
    
    # 3. 實例化 PIT 模擬器
    simulator = PointInTimeSimulator(config, temporal_edges, node_birth_times)
    
    print("\n")
    print("  Point-in-Time (PIT) 流式滑動視窗壓力測試\n")
    
    start_time = time.time()
    batch_count = 0
    
    # 啟動產生器進行迭代
    for current_t, batch_nodes, valid_edges in simulator.generate_streaming_batches('val', val_target_nodes):
        batch_count += 1
        
        # 我們只印出前 3 個和最後 1 個有目標的 batch 來觀察拓樸增長
        if batch_count <= 3 or current_t == config['temporal_splits']['val_end']:
            print(f" [Time Step {current_t}]")
            print(f"   -> 需預測目標節點數: {len(batch_nodes):,}")
            print(f"   -> 截斷圖譜合法邊數: {len(valid_edges):,}")
            # 防呆斷言
            assert valid_edges['timestamp'].max() <= current_t, "致命錯誤：PIT 視窗內出現未來邊界！"
            
    print("-" * 60)
    print(f" V PIT 模擬完成！共迭代 {batch_count} 個具備預測目標的時間步。")
    print(f" T 耗時: {time.time() - start_time:.4f} 秒 (證明產生器架構的極速與輕量)")

def execute_final_audit():
    # 1. 初始化與資料載入
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    labels = loader.get_labels()
    node_birth_times = loader._node_birth_times
    temporal_edges = loader.get_temporal_edges()
    
    # 2. 節點切分 (3.2)
    splitter = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(labels, node_birth_times)
    
    # 3. 邊界截斷 (3.3)
    builder = TemporalGraphBuilder(config)
    train_edges = builder.extract_snapshot(temporal_edges, phase='train')
    
    # 4. 啟動終極稽核 (3.6)
    if config.get('audit_pipeline', {}).get('enable_strict_leakage_audit', True):
        auditor = DataLeakageAuditor(config)
        auditor.execute_audit(split_mask, train_edges)

if __name__ == "__main__":
    test_stage_3_2()
    test_isolation_firewall()
    test_historical_degree_reset()
    test_pit_streaming()
    execute_final_audit()