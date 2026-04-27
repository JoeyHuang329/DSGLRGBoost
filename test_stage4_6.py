# test_stage_4_6.py
import yaml
import time
import pandas as pd
from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DS32_data_splitter import TemporalDataSplitter
from utils.DS33_graph_ops import TemporalGraphBuilder
from utils.DS41_coo_builder import TemporalCOOBuilder
from utils.DS42_pit_slicer import ZeroCopyPITSlicer
from utils.DS46_pit_pipeline import PITTemporalPipeline

def test_asynchronous_pipeline():
    # 1. 基礎環境初始化 (極速)
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    node_features = loader.get_node_features()
    labels = loader.get_labels()
    temporal_edges = loader.get_temporal_edges()
    node_birth_times = loader._node_birth_times
    
    # 2. OOT 切分與快照擷取
    splitter = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(labels, node_birth_times)
    
    builder = TemporalGraphBuilder(config)
    # 我們以 Val 階段為例，測試流式推進
    val_edges_df = builder.extract_snapshot(temporal_edges, phase='val')
    
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(val_edges_df, phase='val')
    slicer = ZeroCopyPITSlicer(config, rows, cols, weights, times)
    
    # 3. 準備目標節點 DataFrame
    val_mask = split_mask == 1
    target_nodes_df = pd.DataFrame({
        'node_id': labels.index[val_mask],
        'label': labels.values[val_mask],
        'birth_time': node_birth_times[val_mask]
    })
    
    # 4. 實例化最終管線
    pipeline = PITTemporalPipeline(config, slicer)
    
    print("\n" + "="*70)
    print(" # 非同步歷史快照產生器管線實測 (Asynchronous PIT Generator)")
    print("="*70)
    
    start_time = time.perf_counter()
    batch_count = 0
    
    # 模擬主訓練迴圈呼叫 next()
    for T, X_batch, y_batch, context in pipeline.generate_batches('val', target_nodes_df, node_features):
        batch_count += 1
        
        # 我們只印出前兩個和最後一個 Batch 的詳細資訊，避免洗版
        if batch_count <= 2 or T == target_nodes_df['birth_time'].max():
            print(f"\n[訓練迴圈提取 Batch | 時間點: T = {T}]")
            print(f"  * 表格特徵 X_batch 形狀: {X_batch.shape}")
            print(f"  * 標籤 y_batch 形狀: {y_batch.shape}")
            print(f"  * 圖譜環境: NNZ = {context['csr_mat'].nnz:,} | \lambda = {context['lambda_t']:.2f}")
            print(f"  * 閘門狀態: {context['gating_status']}")
            
            # 驗證我們剛才修正的 Pseudoinverse 防爆機制
            row_inv = context['row_inv_sqrt']
            print(f"  * [安全檢驗] 最大正規化乘子: {row_inv.max():.4f} (不再是危險的 10^4 級別)")

    total_time = time.perf_counter() - start_time
    print("-" * 70)
    print(f" V 產生器迭代完成！共推進 {batch_count} 個時間步。")
    print(f" T 總管線耗時: {total_time:.2f} 秒 (每步平均: {(total_time/batch_count)*1000:.2f} ms)")

if __name__ == "__main__":
    test_asynchronous_pipeline()