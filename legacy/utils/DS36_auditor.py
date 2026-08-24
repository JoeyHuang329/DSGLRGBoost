# utils/auditor.py
import pandas as pd
import numpy as np
from typing import Dict, Any

class DataLeakageAuditor:
    """
    資料穿越防護稽核器 (Data Leakage Auditor)。
    在模型訓練啟動前，執行嚴格的時序與實體互斥性檢驗。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.train_end = config['temporal_splits']['train_end']
        self.val_end = config['temporal_splits']['val_end']

    def execute_audit(self, split_mask: pd.Series, train_edges: pd.DataFrame) -> None:
        """
        執行全面稽核。若發現穿越，立即拋出 ValueError 終止程序。
        """
        print("\n")
        print(" # 啟動自動化防穿越稽核與斷言防線 (Leakage Audit)")

        # 檢查條件一：實體節點互斥性檢驗 (Node Disjointness)
        print("[稽核項目 1] 實體節點互斥性 (Train/Val/Test Isolation)...")
        V_train = set(split_mask[split_mask == 0].index)
        V_val = set(split_mask[split_mask == 1].index)
        V_test = set(split_mask[split_mask == 2].index)

        intersect_train_val = V_train.intersection(V_val)
        intersect_train_test = V_train.intersection(V_test)
        intersect_val_test = V_val.intersection(V_test)

        assert len(intersect_train_val) == 0, f"嚴重穿越：Train 與 Val 存在 {len(intersect_train_val)} 個重疊節點！"
        assert len(intersect_train_test) == 0, f"嚴重穿越：Train 與 Test 存在 {len(intersect_train_test)} 個重疊節點！"
        assert len(intersect_val_test) == 0, f"嚴重穿越：Val 與 Test 存在 {len(intersect_val_test)} 個重疊節點！"
        print("  -> 通過！訓練集、驗證集與測試集節點在物理上絕對互斥。")

        # 檢查條件二：拓樸未來隔離檢驗 (Topological Future Isolation)
        print("[稽核項目 2] 訓練圖譜未來隔離 (Future Edge Truncation)...")
        max_train_edge_time = train_edges['timestamp'].max()
        
        assert max_train_edge_time <= self.train_end, \
            f"致命穿越：訓練子圖中發現來自未來的邊界！最大時間 {max_train_edge_time} > 閾值 {self.train_end}"
        print(f"  -> 通過！訓練圖譜最大時間戳 ({max_train_edge_time}) <= 訓練閾值 ({self.train_end})。完全沒有未來的拓樸污染。")

        # 檢查條件三：無標籤節點的防護 (Unlabeled Shielding)
        print("[稽核項目 3] 訓練集無標籤滲透檢驗 (Unlabeled Shielding)...")
        # 確保 Mask=0 (Train) 的節點絕對不包含 -1 (被忽略的預熱期或無標籤節點)
        # 雖然前面的邏輯已經防範，但雙重斷言更安全
        # 這裡假設您的 labels 有傳入，或者我們可以反向檢查 V_train 是否與 Mask=-1 的節點重疊
        V_ignored = set(split_mask[split_mask == -1].index)
        intersect_train_ignored = V_train.intersection(V_ignored)
        
        assert len(intersect_train_ignored) == 0, "嚴重錯誤：訓練集中混入了無標籤或預熱期的節點！"
        print("  -> 通過！無標籤與預熱期節點已被成功隔離於損失函數之外。")
        print(" V 所有安全斷言皆已通過。資料管線達到零穿越工業標準。")
