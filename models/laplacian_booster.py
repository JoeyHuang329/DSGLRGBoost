import numpy as np
import scipy.sparse as sp
from typing import Tuple, Dict, Any, Callable
import xgboost as xgb

from utils.DSL7_obj_function import FocalLossEngine, GlobalGradientAssembler, SpMVTopologicalEngine
from utils.DSL8_lagged_caching import EMAGlobalPredictionCacheManager

class LaplacianObjectiveFactory:
    """
    階段 9.1 & 9.2: 靜態圖譜資源預載、閉包綁定與 Logits 校準
    """
    def __init__(self, 
                 config: Dict[str, Any],
                 L_tilde: sp.csr_matrix,
                 cache_manager: EMAGlobalPredictionCacheManager,
                 lambda_t: float,
                 active_indices: np.ndarray):
        
        print("\n[Stage 9.1 & 9.2] 啟動 LaplacianObjectiveFactory 資源預載與 API 介面建置...")
        
        # --- 9.1 靜態資源預載與斷言 ---
        assert sp.isspmatrix_csr(L_tilde), "致命錯誤：L_tilde 必須是 CSR 格式！"
        assert L_tilde.shape[0] == L_tilde.shape[1], "致命錯誤：L_tilde 必須是方陣！"
        
        self.config = config
        self.lambda_t = lambda_t
        self.active_indices = active_indices
        self.cache_manager = cache_manager
        
        self.L_tilde = L_tilde
        self.d_bar = self.L_tilde.diagonal().astype(np.float32)
        
        # 記憶體唯讀鎖定防護
        self.d_bar.flags.writeable = False
        self.L_tilde.data.flags.writeable = False
        
        # 底層數學運算引擎
        self.focal_engine = FocalLossEngine(config)
        self.topo_engine = SpMVTopologicalEngine(config)
        self.assembler = GlobalGradientAssembler(config)
        
        # --- 9.2 Logits 校準設定 ---
        # 允許透過 YAML 強制指定傳入的 preds 是否為機率值，預設為 False (假設 XGBoost 傳入 Logit raw)
        self.force_prob_to_logit = config.get('objective_function', {}).get('force_prob_to_logit', False)
        
        print(f"  * 已綁定 L_tilde (NNZ: {self.L_tilde.nnz:,}) 與 唯讀對角線 d_bar。")
        print(f"  * Logits 空間校準防護: {'啟動' if self.force_prob_to_logit else '自動偵測'}")

    def _calibrate_logits(self, preds: np.ndarray) -> np.ndarray:
        """
        階段 9.2: 預測值空間校準 (Logits Calibration)
        
        [工程脈絡]
        確保傳入的 preds 絕對是未經過 Sigmoid 轉換的 Logits (Margin)。
        若發現傳入的是機率值 p_i，則透過反函數 f_i = ln(p_i / (1 - p_i)) 將其推回 Logits 空間。
        """
        # 探針邏輯 (Heuristic Probe)：若數值全數落在 [0, 1] 區間，且不全為 0.0 (因 base_score=0.5 的 logit 是 0.0)，
        # 則極高機率底層引擎傳入了 Sigmoid 機率值。
        is_probability_space = False
        if self.force_prob_to_logit:
            is_probability_space = True
        elif np.all(preds >= 0.0) and np.all(preds <= 1.0) and np.any(preds != 0.0):
            is_probability_space = True
            
        if is_probability_space:
            # 加入微小容差 epsilon 防止 log(0) 導致數值爆炸 (NaN/Inf)
            eps = 1e-7
            p_safe = np.clip(preds, eps, 1.0 - eps)
            # 數學反推：Logit = ln(Odds) = ln(p / (1-p))
            logits = np.log(p_safe / (1.0 - p_safe))
            return logits.astype(np.float32)
        
        # 若本來就是 Logits，直接回傳
        return preds.astype(np.float32)

    def get_objective(self) -> Callable:
        """
        回傳符合 XGBoost API 規範的 custom_objective(preds, dtrain) 閉包。
        """
        def custom_objective(preds: np.ndarray, dtrain: xgb.DMatrix) -> Tuple[np.ndarray, np.ndarray]:
            # ---------------------------------------------------------
            # 1. API 介面接收與 9.2 Logits 空間嚴格校準
            # ---------------------------------------------------------
            logits_t = self._calibrate_logits(preds)
            labels = dtrain.get_label()
            
            # ---------------------------------------------------------
            # 2. 獲取 T-1 全域狀態 (Lagged Caching)
            # ---------------------------------------------------------
            # 全域狀態在外部的 Callback 由 XGBoost 的 predict(output_margin=True) 推進
            # 這裡保證取出的 f_global 也是純 Logits 空間
            f_global_t_minus_1 = self.cache_manager.get_global_state()
            
            # ---------------------------------------------------------
            # 3. 雙邊梯度運算與融合 (Focal Loss + Laplacian Penalty)
            # ---------------------------------------------------------
            # 將校準後的 logits_t 餵入 Focal Engine 計算 Local 梯度
            # 1. 計算 Local 基礎梯度 (N_batch, )
            g_focal_batch, h_focal_batch = self.focal_engine.compute_focal_derivatives(logits_t, labels)

            # 2. 呼叫我們剛寫好的 SpMV 引擎，計算 Global 拓樸梯度 (N_global, )
            # 3. 呼叫 SpMV 引擎計算 Global 拓樸梯度 (9.4 實作)
            g_topo_global, h_topo_global = self.topo_engine.compute_topological_derivatives(
                f_global_t_minus_1=f_global_t_minus_1,
                L_tilde=self.L_tilde,
                d_bar=self.d_bar,
                lambda_t=self.lambda_t
            )
            
            # 4. 呼叫 Assembler 進行降維、融合與 9.5 凸性防護
            g_total_batch, h_total_batch = self.assembler.assemble_and_shield(
                g_focal_batch=g_focal_batch,
                h_focal_batch=h_focal_batch,
                g_topo_global=g_topo_global,
                h_topo_global=h_topo_global,
                active_indices=self.active_indices
            )
            
            # 回傳給 XGBoost 底層 C++ 的一階與二階導數
            return g_total_batch, h_total_batch
            
        return custom_objective