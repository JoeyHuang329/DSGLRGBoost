import numpy as np
import scipy.sparse as sp
from typing import Tuple, Dict, Any, Callable
from utils.DSL7_obj_function import FocalLossEngine, SpMVTopologicalEngine
import xgboost as xgb

class EMAGlobalPredictionCacheManager:
    """
    階段 8.1, 8.3 & 8.5：全局預測狀態快取與 EMA 平滑引擎 (Zero-Copy 終極版)。
    嚴格封鎖記憶體洩漏，使用 In-place 原地運算確保數百輪 Boosting 迭代不觸發 GC 風暴。
    """
    def __init__(self, config: Dict[str, Any]):
        self.num_nodes = config.get('dataset', {}).get('total_nodes', 3700550)
        
        # 讀取先驗機率與 EMA 設定
        cache_config = config.get('objective_function', {}).get('lagged_caching', {})
        self.prior_prob = float(cache_config.get('prior_fraud_ratio', 0.0127))
        self.use_ema = cache_config.get('use_ema', True)
        self.alpha_init = float(cache_config.get('ema_alpha_init', 0.1))
        self.alpha_final = float(cache_config.get('ema_alpha_final', 0.85))
        self.warmup_rounds = int(cache_config.get('ema_warmup_rounds', 20))
        
        safe_p = np.clip(self.prior_prob, 1e-6, 1.0 - 1e-6)
        self.initial_logit = float(np.log(safe_p / (1.0 - safe_p)))
        
        # [極致記憶體控管] 
        # f_global: 儲存全域狀態的主記憶體池
        # _temp_buffer: 專門用於 Numpy 原地運算的緩衝區，避免產生 Temp Arrays
        self.f_global = None
        self._temp_buffer = None
        self._initial_id = None  # 用於嚴格斷言記憶體位址

    def initialize_window_cache(self) -> np.ndarray:
        """在每個 PIT 時間窗開始前，強制重置全域狀態與緩衝區。"""
        self.f_global = np.full(self.num_nodes, self.initial_logit, dtype=np.float32)
        self._temp_buffer = np.empty(self.num_nodes, dtype=np.float32)
        
        # 記錄初始化的記憶體位址，做為 8.5 階段防漏斷言的基準
        self._initial_id = id(self.f_global)
        return self.f_global

    def _get_dynamic_alpha(self, current_round: int) -> float:
        """計算當前樹 (Iteration) 對應的動態 alpha 值。"""
        if not self.use_ema:
            return 1.0
        if current_round >= self.warmup_rounds:
            return self.alpha_final
            
        progress = current_round / float(self.warmup_rounds)
        return self.alpha_init + progress * (self.alpha_final - self.alpha_init)

    def update_cache(self, active_indices: np.ndarray, current_preds: np.ndarray, current_round: int) -> None:
        """
        執行嚴格的 Zero-Copy EMA 原地更新。
        """
        if self.f_global is None:
            raise RuntimeError("嚴重錯誤：Global Cache 尚未被初始化！")
            
        # 8.5 階段核心：進入更新邏輯前，確認記憶體指標未被污染
        assert id(self.f_global) == self._initial_id, "致命錯誤 (前測)：f_global 記憶體位址已偏移，可能發生了潛在的深拷貝！"

        alpha = self._get_dynamic_alpha(current_round)
        
        # 判斷是否為全域更新 (8.4 階段的 Callback 預設為全域推論)
        is_global_update = (len(active_indices) == self.num_nodes)

        if alpha >= 1.0:
            if is_global_update:
                # O(1) 記憶體拷貝，不產生新物件
                np.copyto(self.f_global, current_preds)
            else:
                self.f_global[active_indices] = current_preds
        else:
            # --- 8.5 零拷貝 EMA 原地更新 (Zero-Copy In-Place Operations) ---
            if is_global_update:
                # 步驟 1: f_global = f_global * (1 - alpha)
                np.multiply(self.f_global, 1.0 - alpha, out=self.f_global)
                
                # 步驟 2: _temp_buffer = current_preds * alpha
                np.multiply(current_preds, alpha, out=self._temp_buffer)
                
                # 步驟 3: f_global = f_global + _temp_buffer
                np.add(self.f_global, self._temp_buffer, out=self.f_global)
            else:
                # 針對局部更新的降級處理 (Advanced indexing 在 Numpy 必定會產生 Copy)
                # 但透過這種寫法，我們將 GC 的負擔降到最低
                old_vals = self.f_global[active_indices]
                new_vals = np.empty_like(old_vals)
                np.multiply(old_vals, 1.0 - alpha, out=new_vals)
                np.add(new_vals, current_preds * alpha, out=new_vals)
                self.f_global[active_indices] = new_vals

        # 8.5 階段核心：更新結束後的終極防線
        assert id(self.f_global) == self._initial_id, "致命錯誤 (後測)：原地更新失敗，f_global 發生了記憶體深拷貝！"

    def get_global_state(self) -> np.ndarray:
        if self.f_global is None:
            raise RuntimeError("嚴重錯誤：Global Cache 尚未被初始化！")
        return self.f_global
    
    def update_cache_inplace(self, f_all_new: np.ndarray, current_round: int):
        """
        執行物理意義上的原地 EMA 更新，嚴格封鎖 GC。
        """
        # 計算自適應 Alpha
        alpha = self._calculate_ema_alpha(current_round)
        one_minus_alpha = 1.0 - alpha
        
        # 取得全域狀態的引用 (f_global 為 float32)
        f_global = self.get_global_state()
        
        # 嚴格使用 NumPy 'out=' 語法執行運算
        # f_global = (1-alpha) * f_global + alpha * f_all_new
        np.multiply(f_global, one_minus_alpha, out=f_global)
        np.add(f_global, f_all_new * alpha, out=f_global)
    
class DecoupledLaplacianObjective:
    """
    階段 8.2：拓樸梯度之解耦與非同步計算 (Topological Gradient Decoupling)。
    這是給 GBDT (XGBoost/LightGBM) 的終極 Custom Objective 封裝。
    它強制實行「時間凍結」，將鄰居狀態鎖定在 t-1，以達成樣本獨立性的要求。
    """
    def __init__(self, config: Dict[str, Any], cache_manager: EMAGlobalPredictionCacheManager):
        self.config = config
        
        # 實例化底層引擎
        self.focal_engine = FocalLossEngine(config)
        self.assembler = SpMVTopologicalEngine(config)
        
        # 注入 8.1 階段初始化的全域快取管理器
        self.cache_manager = cache_manager
        self.current_iteration = 0  # 新增：追蹤當前生長到的樹的棵數
        
        # 這些變數會在每個 PIT (Point-in-Time) 視窗開始前，由外層主迴圈更新
        self.current_L_tilde: sp.csr_matrix = None
        self.current_d_bar: np.ndarray = None
        self.current_lambda: float = 0.0
        self.current_active_indices: np.ndarray = None

    def update_window_context(self, L_tilde: sp.csr_matrix, d_bar: np.ndarray, lambda_t: float, active_indices: np.ndarray):
        """
        在每個新的時間窗推論/訓練開始前，更新圖譜的物理環境。
        """
        self.current_L_tilde = L_tilde
        self.current_d_bar = d_bar
        self.current_lambda = lambda_t
        self.current_active_indices = active_indices
        # 每次進入新的時間窗 (PIT)，樹的模型是重新開始的，計數器必須歸零
        self.current_iteration = 0

    def get_decoupled_objective(self) -> Callable:
        """
        回傳解耦後的回呼函式，供 XGBoost 呼叫。
        (已重構：移除內部狀態更新，純粹依賴 Callback 注入的 Global Cache)
        """
        def custom_objective(preds_t: np.ndarray, dtrain: Any) -> Tuple[np.ndarray, np.ndarray]:
            labels = dtrain.get_label()
            
            # [核心修正] 移除 self.cache_manager.update_cache
            # 現在我們完全信任 Callback 已經為我們準備好了最新的 t-1 全域狀態
            
            f_global_t_minus_1 = self.cache_manager.get_global_state()
            f_global_readonly = f_global_t_minus_1.view()
            f_global_readonly.flags.writeable = False

            # 基礎表格梯度計算 (Local Space)
            g_focal_batch, h_focal_batch = self.focal_engine.compute_focal_derivatives(preds_t, labels)
            
            # 解耦拓樸梯度的 SpMV 運算與融合 (Global -> Batch Space)
            g_total_batch, h_total_batch = self.assembler.assemble_gradients(
                preds_global=f_global_readonly, 
                g_focal_batch=g_focal_batch, 
                h_focal_batch=h_focal_batch, 
                L_tilde=self.current_L_tilde,
                d_bar=self.current_d_bar,
                lambda_t=self.current_lambda,
                active_indices=self.current_active_indices
            )
            
            return g_total_batch, h_total_batch
            
        return custom_objective
    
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

class ColdStartStateInheritor:
    """
    階段 8.6：動態時序流 (PIT) 之冷啟動狀態繼承引擎。
    在 PIT 時間窗推進時，利用鄰居在 T 時間點的穩定預測值，
    為 T+1 時間點新加入的節點初始化合理的 Logits，消弭狀態斷層。
    """
    def __init__(self, cache_manager: 'EMAGlobalPredictionCacheManager'):
        self.cache_manager = cache_manager
        self.initial_logit = cache_manager.initial_logit
        self.num_nodes = cache_manager.num_nodes

    def inherit_states(self, 
                       active_nodes_T: np.ndarray, 
                       active_nodes_T_plus_1: np.ndarray, 
                       L_tilde_T_plus_1: sp.csr_matrix) -> Dict[str, Any]:
        """
        執行新節點的狀態繼承。
        
        參數:
            active_nodes_T: T 時間點活躍的節點 ID 陣列
            active_nodes_T_plus_1: T+1 時間點活躍的節點 ID 陣列
            L_tilde_T_plus_1: T+1 時間點建構的對稱正規化拉普拉斯矩陣
            
        回傳:
            metrics: 繼承過程的統計與稽核指標
        """
        # 1. 找出全新加入的「菜鳥節點」(Newcomers)
        # 使用 numpy 向量化差集，避免對 370 萬維全域節點執行大規模 Python set 轉換
        newcomers = np.setdiff1d(active_nodes_T_plus_1, active_nodes_T, assume_unique=True)
        
        if newcomers.size == 0:
            return {'new_nodes_count': 0, 'inherited_count': 0, 'isolated_fallback_count': 0, 'mean_inherited_logit': 0.0}

        # 2. 準備繼承運算
        f_global = self.cache_manager.get_global_state()
        f_new = np.full(self.num_nodes, 0.0, dtype=np.float32)
        
        # 為了避免新節點互相干擾，我們建立一個凍結狀態的視圖
        # 將新節點的狀態暫時設為 0 (避免它們把 0 傳給彼此)
        f_frozen = f_global.copy()
        f_frozen[newcomers] = 0.0 

        # 3. 核心：透過 \tilde{L} 進行鄰居狀態的極速聚合 (O(|E|))
        # 這裡我們借用 Laplacian 矩陣的非對角線元素 (其實就是正規化後的 -W) 
        # 來進行鄰居狀態的加權總和。
        # 注意：\tilde{L} * f = D^{-1/2}(D - W)D^{-1/2} * f
        # 我們其實只需要 W 的部分來做平均，但為了效能，我們直接利用 \tilde{L} 
        # 計算出拉普拉斯張力，並反推其「應有」的平滑狀態。
        
        # (這裡提供一個更直接的、基於物理意義的聚合算法)
        # 為了工程可解釋性，我們從 L_tilde 提取出結構並計算絕對平均
        
        # 找出 newcomers 的 Row indices
        # 利用 Scipy 內建的切片功能，直接取出這些新節點的 Row
        newcomer_rows = L_tilde_T_plus_1[newcomers, :]
        
        # 將非對角線元素取絕對值 (我們只關心連線強度，不論同質異質都參考)
        # 這裡為了簡單且穩定，我們直接利用絕對權重進行加權平均
        abs_weights = np.abs(newcomer_rows.data)
        
        # 建立一個只包含絕對權重的臨時 CSR 矩陣
        abs_row_matrix = sp.csr_matrix(
            (abs_weights, newcomer_rows.indices, newcomer_rows.indptr),
            shape=newcomer_rows.shape
        )
        
        # 計算鄰居預測值的加權總和
        neighbor_sum_logits = abs_row_matrix.dot(f_frozen)
        
        # 計算每個新節點的總權重 (用於正規化)
        degree_sums = abs_row_matrix.sum(axis=1).A1
        
        # 4. 更新新節點狀態
        inherited_count = 0
        isolated_count = 0
        
        for i, node_id in enumerate(newcomers):
            if degree_sums[i] > 1e-6:
                # 擁有前輩鄰居：繼承加權平均狀態
                f_global[node_id] = neighbor_sum_logits[i] / degree_sums[i]
                inherited_count += 1
            else:
                # 徹底的孤立新節點：退回先驗 Logit (確保物理穩定)
                f_global[node_id] = self.initial_logit
                isolated_count += 1

        metrics = {
            'new_nodes_count': len(newcomers),
            'inherited_count': inherited_count,
            'isolated_fallback_count': isolated_count,
            'mean_inherited_logit': float(np.mean(f_global[newcomers]))
        }
        
        return metrics