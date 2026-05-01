import numpy as np
import xgboost as xgb
from typing import Dict, Any

class GlobalGraphUpdateCallback(xgb.callback.TrainingCallback):
    """
    階段 8.4：樹模型原生訓練迴圈之回調掛載。
    在每一棵樹生長完畢後 (after_iteration)，強制對全域 DMatrix 進行推論，
    並將最新的 Logits 送入 EMA 快取管理器，驅動延遲逼近系統。
    """
    def __init__(self, cache_manager, dglobal: xgb.DMatrix, total_nodes: int):
        self.cache_manager = cache_manager
        self.dglobal = dglobal
        
        # 由於是全域更新，active_indices 為所有節點的索引
        self.global_indices = np.arange(total_nodes, dtype=np.int32)

    def after_iteration(self, model: xgb.Booster, epoch: int, evals_log: Dict[str, Any]) -> bool:
        """
        在第 t 棵樹建構完成後自動觸發。
        
        參數:
            model: 當前的 XGBoost Booster 實體
            epoch: 當前的迭代次數 (Iteration t)
            evals_log: 評估指標日誌
            
        回傳:
            bool: 若回傳 True 則會提前終止訓練 (Early Stopping)，這裡固定回傳 False。
        """
        # 1. 全域極速推論
        # output_margin=True 確保我們取得的是原始的 Logits (f_current) 而非 Sigmoid 機率
        # 這是 XGBoost 底層 C++ 執行的推論，速度極快
        f_current_t = model.predict(self.dglobal, output_margin=True)
        
        # 2. 驅動 EMA 狀態快取更新
        # 將取得的全域預測值，連同當前的 epoch，送入 8.3 階段建構的 EMA 引擎
        self.cache_manager.update_cache(
            active_indices=self.global_indices,
            current_preds=f_current_t,
            current_round=epoch
        )
        
        # 繼續訓練迴圈
        return False