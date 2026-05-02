import numpy as np
import time
from utils.metrics import MetricsEvaluator, HardwareProfiler

def test_metrics_evaluator():
    print(" [Test 11.1.1] 統一評估管線測試 (MetricsEvaluator)")
    
    evaluator = MetricsEvaluator(top_k_ratios=[0.01, 0.05])
    
    # 模擬 1000 個樣本，僅有 20 個詐騙 (符合高度不平衡的 2% 詐騙率)
    y_true = np.zeros(1000)
    y_true[:20] = 1 
    
    # 模擬預測機率：給予 0.0 ~ 0.1 的隨機基礎機率
    y_pred_prob = np.random.rand(1000) * 0.1
    
    # 【修正處】拉開真正例與假正例的機率差距，確保排序穩定性
    y_pred_prob[:15] += 0.9   # 真正例 (True Positives)，機率落於 [0.9, 1.0)
    y_pred_prob[20:25] += 0.7  # 假正例 (False Positives)，機率落於 [0.7, 0.8)
    
    metrics = evaluator.compute_comprehensive_metrics(y_true, y_pred_prob)
    
    print("-> 模擬資料維度:", y_true.shape)
    print("-> 評估結果:")
    for key, value in metrics.items():
        print(f"   * {key:<12}: {value:.4f}")
    
    # 驗證 Recall@1%：
    # 樣本數 1000，Top-1% = 10 筆。最高機率的 10 筆中，必定皆為前 15 筆真實詐騙
    # 因此 10 / 20 = 0.5 (Recall@1% 應為 0.50)
    assert np.isclose(metrics['Recall@1%'], 0.5), "Recall@1% 計算有誤！"
    print("=> [PASS] MetricsEvaluator 邏輯驗證通過。")


def test_hardware_profiler():
    print("\n [Test 11.1.2] 跨框架硬體探針測試 (HardwareProfiler)")
    
    profiler = HardwareProfiler()
    
    print("-> 啟動探針，分配大型陣列以引發峰值記憶體 (Peak RAM Spike)...")
    profiler.start()
    
    # 分配一個約 76.2 MB 的 numpy array (10000 x 1000 x 8 bytes)
    dummy_data = np.zeros((10000, 1000), dtype=np.float64)
    time.sleep(0.5) # 模擬運算耗時
    
    # 釋放部分記憶體，讓 Current RAM 掉下來，但 Peak RAM 必須記錄到高點
    del dummy_data 
    time.sleep(0.5) 
    
    metrics = profiler.stop()
    
    print("-> 記憶體探測報告:")
    for key, value in metrics.items():
        print(f"   * {key:<16}: {value:.2f} MB")
        
    assert metrics['Peak_RAM_MB'] >= 75.0, "探針未能捕捉到 Peak RAM！"
    print("=> [PASS] HardwareProfiler 峰值記憶體捕捉成功。")

if __name__ == "__main__":
    test_metrics_evaluator()
    test_hardware_profiler()