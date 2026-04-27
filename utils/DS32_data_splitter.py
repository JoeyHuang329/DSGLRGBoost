# utils/data_splitter.py
import numpy as np
import pandas as pd
from typing import Dict, Any

class TemporalDataSplitter:
    """
    動態圖嚴格 OOT 切分器。
    基於時間戳記對節點實體進行硬切分，產出供 GBDT 訓練使用的整數遮罩。
    """
    def __init__(self, config: Dict[str, Any]):
        self.warmup_end = config['temporal_splits']['warmup_end']
        self.train_end = config['temporal_splits']['train_end']
        self.val_end = config['temporal_splits']['val_end']

    def generate_split_mask(self, labels: pd.Series, node_birth_times: np.ndarray) -> pd.Series:
        """
        生成切分遮罩陣列。
        0: Train, 1: Val, 2: Test, -1: Ignore (Unlabeled or Warmup)
        """
        print("[Splitter] 啟動向量化 OOT 節點硬切分程序...")
        
        # 1. 預設所有節點皆為 -1 (安全預設值，避免未預期的訓練)
        masks = np.full(len(labels), -1, dtype=np.int8)
        
        # 2. 定義基本條件：必須擁有已知標籤 (通常為 0 或 1)
        # 假設 DGraph-Fin 中，>1 的標籤為 Unlabeled 或 Background
        is_labeled = labels.isin([0, 1]).values
        
        # 3. 建立時間閾值向量遮罩
        time_is_train = (node_birth_times > self.warmup_end) & (node_birth_times <= self.train_end)
        time_is_val = (node_birth_times > self.train_end) & (node_birth_times <= self.val_end)
        time_is_test = (node_birth_times > self.val_end)
        
        # 4. 取交集並賦值 (Bitwise AND 保障嚴格性)
        masks[is_labeled & time_is_train] = 0
        masks[is_labeled & time_is_val] = 1
        masks[is_labeled & time_is_test] = 2
        
        # 5. 稽核報告
        train_cnt = np.sum(masks == 0)
        val_cnt = np.sum(masks == 1)
        test_cnt = np.sum(masks == 2)
        ignored_cnt = np.sum(masks == -1)
        
        print("-" * 40)
        print(" OOT 切分結果稽核 (Node Partitioning)")
        print("-" * 40)
        print(f"  * 訓練集 (Mask=0): {train_cnt:,} 節點")
        print(f"  * 驗證集 (Mask=1): {val_cnt:,} 節點")
        print(f"  * 測試集 (Mask=2): {test_cnt:,} 節點")
        print(f"  * 忽略區 (Mask=-1): {ignored_cnt:,} 節點 (包含預熱期與無標籤)")
        print("-" * 40)
        
        return pd.Series(masks, index=labels.index, name='split_mask')