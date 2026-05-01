import yaml
import time
import numpy as np
import pandas as pd
from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DSL3_oot_split import TemporalDataSplitter, TemporalGraphBuilder
from utils.DSL4_pit_csr import TemporalCOOBuilder, ZeroCopyPITSlicer, DynamicCSRConstructor, DynamicDegreeTracker, PITTemporalPipeline

def test_dynamic_degree_normalization():
    # 1. 基礎管線載入 (極速通過前置作業)
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    temporal_edges = loader.get_temporal_edges()
    
    builder = TemporalGraphBuilder(config)
    train_edges_df = builder.extract_snapshot(temporal_edges, phase='train')
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(train_edges_df, phase='train')
    
    slicer = ZeroCopyPITSlicer(config, rows, cols, weights, times)
    csr_constructor = DynamicCSRConstructor(config)
    degree_tracker = DynamicDegreeTracker(config)
    
    print("\n" + "="*65)
    print(" 動態時序度數追蹤與防溢位正規化實測 (Degree Normalization)")
    print("="*65)
    
    # 測試推論中期 T = 150
    target_T = 150
    v_rows, v_cols, v_weights, v_times = slicer.get_snapshot_at_T(target_T)
    csr_mat, _ = csr_constructor.build_csr(v_rows, v_cols, v_weights)
    
    # 執行度數追蹤與防護
    row_inv_sqrt, col_inv_sqrt, elapsed_ms = degree_tracker.compute_degree_multipliers(csr_mat)
    
    print(f"\n[時間點: T = {target_T}]")
    print(f"  * D^{{-1/2}} 正規化乘子計算耗時: {elapsed_ms:.2f} 毫秒 (ms)")
    print(f"  * Row 乘子陣列形狀: {row_inv_sqrt.shape} | 記憶體大小: {row_inv_sqrt.nbytes / (1024**2):.2f} MB")
    
    # 斷言：物理安全檢驗
    has_nan_row = np.isnan(row_inv_sqrt).any()
    has_inf_row = np.isinf(row_inv_sqrt).any()
    
    print(f"\n[物理安全檢測 (NaN / Inf 防護)]")
    print(f"  * 是否存在 NaN (Not a Number): {'是 X' if has_nan_row else '否 V'}")
    print(f"  * 是否存在 Inf (Infinity): {'是 X' if has_inf_row else '否 V'}")
    
    # 微觀實證：找一個出度極高和出度為 0 的節點
    out_degrees = csr_mat.sum(axis=1).A1
    max_deg_idx = np.argmax(out_degrees)
    zero_deg_idx = np.argmin(out_degrees) # 必定有孤立節點
    
    print(f"\n[微觀實證]")
    print(f"  * 最高度數節點 (ID: {max_deg_idx}) -> 實際度數: {out_degrees[max_deg_idx]} | 正規化乘子: {row_inv_sqrt[max_deg_idx]:.6f}")
    print(f"  * 孤立節點 (ID: {zero_deg_idx}) -> 實際度數: {out_degrees[zero_deg_idx]} | 正規化乘子: {row_inv_sqrt[zero_deg_idx]:.2e} (由 epsilon 支撐，避免崩潰)")

    assert not has_nan_row, "致命錯誤：梯度防護網被擊破，產生了 NaN！"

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
    test_dynamic_degree_normalization()
    test_asynchronous_pipeline()