import numpy as np
import yaml
import time
from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DS33_graph_ops import TemporalGraphBuilder
from utils.DS41_coo_builder import TemporalCOOBuilder
from utils.DS42_pit_slicer import ZeroCopyPITSlicer
from utils.DS43_csr_constructor import DynamicCSRConstructor
from utils.DS44_adaptive_regularization import TopologicalGatingFunction

def test_coo_preallocation():
    # 1. 初始化與資料載入 (從頭開始)
    print(">>> 執行第一階段：資料載入與排序")
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    temporal_edges = loader.get_temporal_edges()
    
    # 2. 邊界截斷 (取得純淨的 Train 歷史快照)
    print("\n>>> 執行第三階段：嚴格時間截斷")
    builder = TemporalGraphBuilder(config)
    train_edges_df = builder.extract_snapshot(temporal_edges, phase='train')
    
    # 3. 執行 4.1 COO 陣列轉換
    print("\n>>> 執行第四階段：底層陣列預配置")
    print("="*60)
    print(" 動態符號圖拉普拉斯準備工作 (Temporal COO Pre-allocation)")
    print("="*60)
    
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(train_edges_df, phase='train')
    
    # 4. 簡單的物理斷言檢驗
    assert len(rows) == len(cols) == len(weights) == len(times), "嚴重錯誤：平行陣列長度不一致！"
    assert rows.dtype == np.int32, "型態錯誤：節點 ID 必須為 int32"
    assert weights.dtype == np.float32, "型態錯誤：權重必須為 float32"
    
    print("\n[預覽底層數據結構 (前 5 筆)]")
    for i in range(5):
        print(f"  Edge {i}: {rows[i]} -> {cols[i]} | Time: {times[i]} | Weight: {weights[i]}")

def test_zero_copy_slicing():
    # 1. 基礎管線載入
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    temporal_edges = loader.get_temporal_edges()
    
    # 2. 獲取全域圖 (模擬推論期擁有全量歷史資料的情境)
    builder = TemporalGraphBuilder(config)
    # 這裡我們取 validation 階段，涵蓋更多資料
    val_edges_df = builder.extract_snapshot(temporal_edges, phase='val')
    
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(val_edges_df, phase='val')
    
    # 3. 實例化切片引擎
    print("\n" + "="*60)
    print(" PIT 零拷貝時序切片引擎效能實測 (Zero-Copy Engine)")
    print("="*60)
    
    slicer = ZeroCopyPITSlicer(config, rows, cols, weights, times)
    
    target_T = 452  # 模擬推論進行到 T=452 (Train 的結尾)
    
    # --- 效能測試開始 ---
    start_time = time.perf_counter()
    v_rows, v_cols, v_weights, v_times = slicer.get_snapshot_at_T(target_T)
    elapsed_time = (time.perf_counter() - start_time) * 1e6  # 轉換為微秒 (Microseconds)
    
    print(f"[效能檢驗]")
    print(f"  * 切片查詢時間點: T = {target_T}")
    print(f"  * 截斷後子圖邊數: {len(v_rows):,} / {len(rows):,} (總量)")
    print(f"  * 引擎運算耗時: {elapsed_time:.2f} 微秒 (Microseconds)")
    
    # --- 零拷貝 (Zero-Copy) 實體驗證 ---
    print(f"\n[物理記憶體檢驗]")
    is_shared = np.shares_memory(rows, v_rows)
    print(f"  * 視圖是否與原陣列共用記憶體 (Zero-Copy 證明): {'是 (True) V ' if is_shared else '否 (False) ❌'}")
    
    assert is_shared, "嚴重失敗：切片發生了深拷貝，記憶體優化無效！"
    assert v_times.max() <= target_T, "穿越防線失敗：視圖中包含了未來的邊界！"

def test_dynamic_csr_reconstruction():
    # 1. 基礎管線載入 (重用之前穩健的基底)
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    temporal_edges = loader.get_temporal_edges()
    config.setdefault('dataset', {})['total_nodes'] = len(loader.get_node_features())
    
    # 2. 準備 Validation 視角的 COO 底層陣列
    builder = TemporalGraphBuilder(config)
    val_edges_df = builder.extract_snapshot(temporal_edges, phase='val')
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(val_edges_df, phase='val')
    
    # 3. 實例化引擎與建構器
    slicer = ZeroCopyPITSlicer(config, rows, cols, weights, times)
    csr_constructor = DynamicCSRConstructor(config)
    
    print("\n" + "="*65)
    print(" ⚡ 動態圖快照重建極限測試 (Dynamic CSR Reconstruction)")
    print("="*65)
    
    # 模擬推論期進入到 T=452 (Train 末期) 與 T=596 (Val 末期)
    target_times = [452, 596]
    
    for T in target_times:
        print(f"\n[模擬推論時間點: T = {T}]")
        
        # (A) O(log E) 零拷貝切片
        v_rows, v_cols, v_weights, v_times = slicer.get_snapshot_at_T(T)
        
        # (B) CSR 重構
        csr_mat, elapsed_ms = csr_constructor.build_csr(v_rows, v_cols, v_weights)
        
        # 稽核報告
        print(f"  * 取得 {len(v_rows):,} 條邊界的零拷貝視圖")
        print(f"  * CSR 矩陣維度: {csr_mat.shape}")
        print(f"  * CSR 非零元素 (NNZ): {csr_mat.nnz:,}")
        print(f"  * CSR 重構耗時: {elapsed_ms:.2f} 毫秒 (ms)")
        
        # 物理斷言防呆
        assert csr_mat.shape == (config['dataset']['total_nodes'], config['dataset']['total_nodes']), "致命錯誤：CSR 矩陣維度與全局節點數不匹配。"

def test_adaptive_gating():
    # 1. 基礎管線載入
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    temporal_edges = loader.get_temporal_edges()
    
    # 2. 獲取全量訓練期資料並預配置 COO
    builder = TemporalGraphBuilder(config)
    train_edges_df = builder.extract_snapshot(temporal_edges, phase='train')
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(train_edges_df, phase='train')
    
    # 3. 實例化各項引擎
    slicer = ZeroCopyPITSlicer(config, rows, cols, weights, times)
    csr_constructor = DynamicCSRConstructor(config)
    gating_function = TopologicalGatingFunction(config)
    
    print("\n" + "="*65)
    print(" 拓樸預熱期自適應閘門實測 (Topological Gating Mechanism)")
    print("="*65)
    
    # 挑選三個極具代表性的時間點：極早期、中期、訓練末期
    test_time_steps = [10, 150, 450]
    
    for T in test_time_steps:
        # 零拷貝切片與 CSR 重構
        v_rows, v_cols, v_weights, v_times = slicer.get_snapshot_at_T(T)
        csr_mat, _ = csr_constructor.build_csr(v_rows, v_cols, v_weights)
        
        # 閘門評估
        current_lambda, metrics = gating_function.evaluate_lambda(csr_mat, T)
        
        print(f"\n[推論時間點: T = {T}]")
        print(f"  * 當下有效邊界數: {metrics['edges']:,} (閾值: {metrics['threshold']:,})")
        print(f"  * 全域平均度數: {metrics['avg_degree']:.4f}")
        print(f"  * 閘門狀態: {metrics['status']}")
        print(f"  * 動態正則化係數 (\lambda): {current_lambda:.4f}")

if __name__ == "__main__":
    test_coo_preallocation()
    test_zero_copy_slicing()
    test_dynamic_csr_reconstruction()
    test_adaptive_gating()