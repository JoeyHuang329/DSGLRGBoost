import numpy as np
import scipy.sparse as sp
import time

# 假設你的模組放在 utils 目錄下
from utils.DSL7_obj_function import (
    LaplacianObjectiveWrapper, 
    GradientQAAuditor
)

def generate_mock_graph_data(num_nodes: int = 5000, num_active: int = 3000):
    """
    生成用於單元測試的虛擬圖譜資料與訓練狀態。
    """
    print(f"[*] 正在生成虛擬圖譜資料 (節點數: {num_nodes})...")
    
    # 1. 模擬階段 6 產出的對稱正規化符號拉普拉斯矩陣 L_tilde
    # 建立一個隨機的稀疏對稱矩陣
    random_adj = sp.random(num_nodes, num_nodes, density=0.001, format='csr', data_rvs=np.random.randn)
    L_tilde = random_adj + random_adj.T  # 保證對稱
    L_tilde.setdiag(1.0)                 # 確保對角線為 1.0 (正規化特性)
    
    # 2. 模擬階段 6.2 的絕對度數向量 d_bar (用於 Hessian 凸性防護)
    # 取絕對值後對行求和
    d_bar = np.abs(L_tilde).sum(axis=1).A1
    
    # 3. 模擬當前參與訓練的節點 (Train Mask)
    active_indices = np.random.choice(num_nodes, size=num_active, replace=False)
    active_indices.sort()
    
    # 4. 模擬當前樹模型的預測輸出 Logits 與真實標籤
    # Logits 範圍抓在 -3.0 到 3.0 之間
    preds_batch = np.random.uniform(-3.0, 3.0, size=num_active).astype(np.float32)
    labels_batch = np.random.randint(0, 2, size=num_active).astype(np.float32)
    
    return L_tilde, d_bar, active_indices, preds_batch, labels_batch

def test_stage7_gradient_engine():
    """
    測試階段 7：梯度引擎的數學正確性與數值穩定性
    """
    print("\n" + "="*60)
    print(" [Stage 7] 客製化目標函數與梯度引擎整合測試")
    print("="*60)
    
    # 設定檔 Mock
    num_nodes = 5000
    config = {
        'dataset': {'total_nodes': num_nodes},
        'objective_function': {
            'focal_loss': {'gamma': 2.0, 'alpha': 0.25, 'epsilon': 1e-6}, # 使用標準的 alpha 值
            'gradient_clip': 15.0,
            'lagged_caching': {'initial_logit': 0.0}
        }
    }
    
    # 準備資料
    L_tilde, d_bar, active_indices, preds_batch, labels_batch = generate_mock_graph_data(num_nodes=num_nodes, num_active=3000)
    lambda_t = 0.5  # 模擬閘門開啟，施加拓樸正則化
    
    # 初始化包裝器
    obj_wrapper = LaplacianObjectiveWrapper(config)
    
    # 模擬主迴圈在每棵樹訓練前的 Context 更新
    print(f"[*] 更新圖譜環境 (lambda_t={lambda_t})...")
    obj_wrapper.update_graph_context(L_tilde, d_bar, lambda_t, active_indices)
    
    # 取得 Callable Objective
    custom_obj = obj_wrapper.get_objective_function()
    
    # 建立一個 Mock DMatrix 以符合 GBDT 介面
    class MockDMatrix:
        def __init__(self, labels): self.labels = labels
        def get_label(self): return self.labels
    dtrain = MockDMatrix(labels_batch)
    
    # ---------------------------------------------------------
    # 測試 1：執行效能與基礎輸出形狀驗證
    # ---------------------------------------------------------
    print("\n[Test 1] 梯度計算效能與 Shape 驗證")
    start_time = time.time()
    g, h = custom_obj(preds_batch, dtrain)
    elapsed = time.time() - start_time
    
    print(f"  -> 計算耗時: {elapsed * 1000:.2f} ms")
    print(f"  -> Gradient Shape: {g.shape}, Expected: {preds_batch.shape}")
    print(f"  -> Hessian Shape: {h.shape}, Expected: {preds_batch.shape}")
    
    assert g.shape == preds_batch.shape, "一階梯度維度與輸入不符！"
    assert h.shape == preds_batch.shape, "二階導數維度與輸入不符！"
    print("  => [PASS] 維度驗證通過。")

    # ---------------------------------------------------------
    # 測試 2：Hessian 絕對凸性防護驗證 (Convexity Assurance)
    # ---------------------------------------------------------
    print("\n[Test 2] Hessian 絕對正值與凸性防護驗證")
    eps = config['objective_function']['focal_loss']['epsilon']
    min_h = np.min(h)
    print(f"  -> 最小 Hessian 數值: {min_h:.6e} (設定之下界: {eps:.6e})")
    
    assert min_h >= eps, "嚴重錯誤：Hessian 包含小於等於零的數值，這將導致 XGBoost 分裂增益計算崩潰！"
    print("  => [PASS] 凸性防護驗證通過。目標函數維持嚴格凸性。")

    # ---------------------------------------------------------
    # 測試 3：有限差分法分析解與數值解 QA (Finite Difference)
    # ---------------------------------------------------------
    auditor = GradientQAAuditor(obj_wrapper, epsilon=1e-4)
    # 由於你的程式碼 Auditor 會印出完整報告，這裡直接呼叫
    auditor.run_finite_difference_check(preds_batch, labels_batch, num_samples=5)

if __name__ == "__main__":
    np.random.seed(42) # 固定隨機種子確保測試結果可重現
    test_stage7_gradient_engine()