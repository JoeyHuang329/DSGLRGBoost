import numpy as np
import scipy.sparse as sp
import xgboost as xgb
import time

# 匯入我們在前面階段精心打造的引擎與類別
from utils.DSL8_lagged_caching import EMAGlobalPredictionCacheManager
from utils.DSL7_obj_function import FocalLossEngine, SpMVTopologicalEngine, GlobalGradientAssembler
from models.laplacian_booster import LaplacianObjectiveFactory

def generate_stage9_mock_data(num_nodes: int = 5000, num_active: int = 1000):
    """
    生成用於 Stage 9 的虛擬圖譜與預測狀態。
    """
    print(f"[*] 正在生成虛擬圖譜資料 (N_global: {num_nodes}, N_batch: {num_active})...")
    
    # 模擬 L_tilde (對稱、CSR、對角線為 1)
    random_adj = sp.random(num_nodes, num_nodes, density=0.002, format='csr', data_rvs=np.random.randn)
    L_tilde = random_adj + random_adj.T
    L_tilde.setdiag(1.0)
    
    # 模擬活躍節點 (Train Mask)
    active_indices = np.random.choice(num_nodes, size=num_active, replace=False)
    active_indices.sort()
    
    # 模擬預測標籤與 Logits
    labels_batch = np.random.randint(0, 2, size=num_active).astype(np.float32)
    # 產生一些極端的 Logits 測試防護線
    logits_batch = np.random.uniform(-10.0, 10.0, size=num_active).astype(np.float32)
    
    return L_tilde, active_indices, labels_batch, logits_batch

def test_stage9_pipeline():
    print("\n" + "="*70)
    print(" [Stage 9] 終極目標函數與底層防線整合測試 (Stage 9.1 - 9.6)")
    print("="*70)
    
    # 模擬 YAML Config
    config = {
        'dataset': {'total_nodes': 5000},
        'objective_function': {
            'focal_loss': {'gamma': 2.0, 'alpha': 0.75, 'epsilon': 1e-6},
            'gradient_clip': 15.0,
            'force_prob_to_logit': False,
            'lagged_caching': {'prior_fraud_ratio': 0.0127, 'use_ema': False}
        }
    }
    
    num_nodes = config['dataset']['total_nodes']
    lambda_t = 0.8
    
    L_tilde, active_indices, labels_batch, logits_batch = generate_stage9_mock_data(num_nodes, 1000)
    
    # 初始化 EMA 全域快取
    cache_manager = EMAGlobalPredictionCacheManager(config)
    cache_manager.initialize_window_cache()
    
    print("\n[Test 9.1] 靜態圖譜資源預載與閉包綁定")
    factory = LaplacianObjectiveFactory(
        config=config,
        L_tilde=L_tilde,
        cache_manager=cache_manager,
        lambda_t=lambda_t,
        active_indices=active_indices
    )
    
    assert factory.L_tilde.data.flags.writeable == False, "防護失敗：L_tilde 記憶體未被唯讀鎖定！"
    assert factory.d_bar.flags.writeable == False, "防護失敗：d_bar 記憶體未被唯讀鎖定！"
    print("  => [PASS] 閉包綁定完成，記憶體唯讀防護 (Read-only Lock) 生效。")

    print("\n[Test 9.2] Logits 校準引擎與探針防護")
    prob_preds = np.random.uniform(0.1, 0.9, size=1000).astype(np.float32)
    rectified_logits = factory._calibrate_logits(prob_preds)
    
    assert np.any(rectified_logits < 0) or np.any(rectified_logits > 1), "防護失敗：機率值未被正確反推回 Logits！"
    print("  => [PASS] 探針成功偵測機率空間，並完成數學反推 (Sigmoid Inverse)。")
    
    print("\n[Test 9.3] 向量化 Focal Loss 基礎梯度計算")
    focal_engine = FocalLossEngine(config)
    start_t = time.perf_counter()
    g_focal, h_focal = focal_engine.compute_focal_derivatives(logits_batch, labels_batch)
    focal_time = (time.perf_counter() - start_t) * 1000
    
    assert g_focal.shape == (1000,), "維度錯誤！"
    assert np.all(h_focal >= focal_engine.eps), "Hessian 破防：出現小於 epsilon 的數值！"
    print(f"  => [PASS] 向量化計算完成 ({focal_time:.3f} ms)，Hessian 大於等於 {focal_engine.eps}。")

    print("\n[Test 9.4] 極速 SpMV 拓樸梯度推演")
    topo_engine = SpMVTopologicalEngine(config)
    f_global = cache_manager.get_global_state()
    start_t = time.perf_counter()
    g_topo_global, h_topo_global = topo_engine.compute_topological_derivatives(f_global, L_tilde, factory.d_bar, lambda_t)
    topo_time = (time.perf_counter() - start_t) * 1000
    
    assert g_topo_global.shape == (num_nodes,), "SpMV 推演未涵蓋全域節點！"
    assert np.max(np.abs(g_topo_global)) <= topo_engine.clip_val + 1e-4, "梯度裁剪 (Clipping) 失效！"
    print(f"  => [PASS] SpMV 運算極速完成 ({topo_time:.3f} ms)，並成功執行 O(N_global) 推拉力計算。")

    print("\n[Test 9.5 & 9.6] 梯度降維、凸性防護與 C-Contiguous 記憶體回傳")
    assembler = GlobalGradientAssembler(config)
    g_final, h_final = assembler.assemble_and_shield(
        g_focal, h_focal, g_topo_global, h_topo_global, active_indices
    )
    
    assert g_final.shape == (1000,), "維度降解失敗，未退回 Batch 空間！"
    assert np.all(h_final >= assembler.eps), "終極凸性防護失效！"
    assert g_final.flags.c_contiguous, "記憶體連續性破壞：g_final 非 C-Contiguous！"
    assert h_final.flags.c_contiguous, "記憶體連續性破壞：h_final 非 C-Contiguous！"
    print("  => [PASS] 降維精準，Hessian 絕對凸性維持，記憶體達成嚴格 C-Contiguous 佈局！")

    print("\n[Integration Test] XGBoost API 介面對接測試")
    dtrain = xgb.DMatrix(np.random.randn(1000, 5), label=labels_batch)
    custom_obj = factory.get_objective()
    
    g_out, h_out = custom_obj(logits_batch, dtrain)
    assert isinstance(g_out, np.ndarray) and isinstance(h_out, np.ndarray), "回傳型別錯誤！"
    assert g_out.flags.c_contiguous and h_out.flags.c_contiguous, "Closure 回傳的陣列非 C-Contiguous！"
    print("  => [PASS] 完美符合 XGBoost API 規範，準備進入實戰訓練！")

if __name__ == "__main__":
    test_stage9_pipeline()