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
        [v2 安全版] 完全信任 XGBoost custom_obj API 契約：
        當 obj=custom_obj 時，preds 一律是 raw margin (logits)。
        僅在使用者透過 YAML 顯式設定 force_prob_to_logit=True 時才轉換。
        """
        if not self.force_prob_to_logit:
            return preds.astype(np.float32)
        eps = 1e-7
        p_safe = np.clip(preds, eps, 1.0 - eps)
        return np.log(p_safe / (1.0 - p_safe)).astype(np.float32)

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