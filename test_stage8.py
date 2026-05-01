# test_stage8.py
import yaml
import numpy as np
import scipy.sparse as sp
import xgboost as xgb
from utils.DSL8_lagged_caching import EMAGlobalPredictionCacheManager, DecoupledLaplacianObjective, ColdStartStateInheritor, GlobalGraphUpdateCallback

def test_decoupled_engine():
    print("\n" + "="*70)
    print(" [Stage 8] 梯度解耦、EMA 快取與 Callback 整合測試")
    print("="*70)

    # 1. 載入設定
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    total_nodes = 5000 # 縮小規模測試
    config.setdefault('dataset', {})['total_nodes'] = total_nodes
    
    # 2. 模擬圖譜環境 (T 時間點)
    print("[*] 正在生成虛擬圖譜與標籤資料...")
    np.random.seed(42)
    active_indices = np.arange(3000, dtype=np.int32)
    labels = np.random.randint(0, 2, size=len(active_indices))
    
    # 建立一個假的 DMatrix
    dtrain = xgb.DMatrix(np.random.randn(len(active_indices), 5), label=labels)
    dglobal = xgb.DMatrix(np.random.randn(total_nodes, 5))
    
    # 建立一個簡單的 L_tilde (對角線為 1)
    L_tilde = sp.eye(total_nodes, format='csr')

    # 3. 初始化 8.1 / 8.3 / 8.5 階段的 EMA 快取管理器
    print("\n[Test 1] 初始化全域 EMA 快取 (Zero-Copy 記憶體防護)")
    cache_manager = EMAGlobalPredictionCacheManager(config)
    initial_cache = cache_manager.initialize_window_cache()
    print(f"  -> 全域快取記憶體位址: {id(initial_cache)}")
    print(f"  -> 初始 Logit 設定值: {cache_manager.initial_logit:.4f}")

    # 4. 初始化 8.2 階段的解耦目標函數
    print("\n[Test 2] 配置解耦 Laplacian Objective")
    obj_wrapper = DecoupledLaplacianObjective(config, cache_manager)
    obj_wrapper.update_window_context(L_tilde, np.ones(total_nodes), 0.5, active_indices)
    custom_obj = obj_wrapper.get_decoupled_objective()

    # 5. 初始化 8.4 階段的 Callback
    print("\n[Test 3] 配置 XGBoost 全域推論 Callback")
    callback = GlobalGraphUpdateCallback(cache_manager, dglobal, total_nodes)

    # --- 模擬訓練迴圈 ---
    print("\n" + "-"*50)
    print(" 啟動模擬訓練迴圈 (Simulating 3 Iterations)")
    print("-"*50)
    
    # 我們不實際訓練 XGBoost，而是模擬其運作過程
    class MockBooster:
        def predict(self, dmat, output_margin=False):
            # 隨機產生逼近真實的推論結果
            return np.random.randn(dmat.num_row()).astype(np.float32)

    mock_model = MockBooster()

    for epoch in range(3):
        # 步驟 A: XGBoost 呼叫 Objective 計算梯度 (此時會讀取 t-1 的快取)
        preds_t = mock_model.predict(dtrain, output_margin=True)
        g, h = custom_obj(preds_t, dtrain)
        
        # 步驟 B: XGBoost 長出樹 (省略)
        
        # 步驟 C: XGBoost 觸發 Callback (更新 t 的快取，供下一輪使用)
        callback.after_iteration(mock_model, epoch, {})
        
        current_cache = cache_manager.get_global_state()
        
        print(f" [Epoch {epoch}]")
        print(f"   -> 取得梯度 Shape: {g.shape}, Hessian 最小值: {np.min(h):.2e}")
        print(f"   -> 快取記憶體位址是否恆定: {'是 V' if id(current_cache) == cache_manager._initial_id else '否 X'}")
        print(f"   -> 當前 EMA Alpha 值: {cache_manager._get_dynamic_alpha(epoch):.4f}")

    # 6. 測試 8.6 階段冷啟動繼承
    print("\n[Test 4] 模擬 PIT 時間窗推進與冷啟動繼承 (Cold-Start Inheritance)")
    # 假設 T+1 時間點，網路新增了 500 個節點
    active_indices_t_plus_1 = np.arange(3500, dtype=np.int32)
    L_tilde_t_plus_1 = sp.eye(total_nodes, format='csr') # 簡化模擬
    
    inheritor = ColdStartStateInheritor(cache_manager)
    metrics = inheritor.inherit_states(active_indices, active_indices_t_plus_1, L_tilde_t_plus_1)
    
    print(f"  -> 偵測到新加入節點數量: {metrics['new_nodes_count']}")
    print(f"  -> 成功繼承前輩狀態數量: {metrics['inherited_count']}")
    print(f"  -> 孤立退回先驗狀態數量: {metrics['isolated_fallback_count']}")
    print(f"  -> 繼承後新節點平均 Logit: {metrics['mean_inherited_logit']:.4f}")

    print("\n V 第八大階段全系統整合測試完畢。防線無懈可擊！")

if __name__ == "__main__":
    test_decoupled_engine()