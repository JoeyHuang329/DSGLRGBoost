import yaml
import time
import numpy as np
from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DS33_graph_ops import TemporalGraphBuilder
from utils.DS41_coo_builder import TemporalCOOBuilder
from utils.DS42_pit_slicer import ZeroCopyPITSlicer
from utils.DS43_csr_constructor import DynamicCSRConstructor
from utils.DS45_degree_tracker import DynamicDegreeTracker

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

if __name__ == "__main__":
    test_dynamic_degree_normalization()