import numpy as np
import scipy.sparse as sp
from typing import Tuple, Dict, Any, Callable
from utils.DSL7_obj_function import FocalLossEngine, SpMVTopologicalEngine
import xgboost as xgb


class EMAGlobalPredictionCacheManager:
    """
    階段 8.1, 8.3 & 8.5：全局預測狀態快取與 EMA 平滑引擎 (Zero-Copy 終極版)。

    修復清單：
    ─────────────────────────────────────────────────────────
    [BUG-DSL8-1] update_cache_inplace 呼叫了不存在的 self._calculate_ema_alpha()。
                 正確方法名稱為 self._get_dynamic_alpha()。已統一命名為
                 _get_dynamic_alpha，並在 update_cache_inplace 中呼叫正確方法。

    [BUG-DSL8-2] update_cache_inplace 內部 EMA 運算:
                     np.add(f_global, f_all_new * alpha, out=f_global)
                 其中 `f_all_new * alpha` 在 NumPy 中會先配置一個臨時陣列，
                 徹底違反 Zero-Copy 原則，且可能觸發 GC 風暴。
                 修正：引入 self._temp_buffer，透過 np.multiply(f_all_new, alpha,
                 out=self._temp_buffer) 完成無臨時物件的乘法，再以
                 np.add(f_global, self._temp_buffer, out=f_global) 完成加法。

    [BUG-DSL8-3] update_cache_inplace 缺少 _initial_id 記憶體指標斷言防線，
                 而 update_cache 已有此機制，導致兩套方法的安全等級不對稱。
                 修正：在 update_cache_inplace 的前測與後測各加入
                 assert id(self.f_global) == self._initial_id 斷言。

    [BUG-DSL8-4] update_cache_inplace 缺少 f_global is None 的初始化保護。
                 若在 initialize_window_cache() 呼叫前觸發此方法，會得到
                 AttributeError: 'NoneType'，而非友善的 RuntimeError。
                 修正：加入與 update_cache 相同的 None 前置防護。
    ─────────────────────────────────────────────────────────

    嚴格封鎖記憶體洩漏，使用 In-place 原地運算確保數百輪 Boosting 迭代不觸發 GC 風暴。
    """

    def __init__(self, config: Dict[str, Any]):
        self.num_nodes = config.get('dataset', {}).get('total_nodes', 3700550)

        # 讀取先驗機率與 EMA 設定
        cache_config = config.get('objective_function', {}).get('lagged_caching', {})
        self.prior_prob     = float(cache_config.get('prior_fraud_ratio', 0.0127))
        self.use_ema        = cache_config.get('use_ema', True)
        self.alpha_init     = float(cache_config.get('ema_alpha_init', 0.1))
        self.alpha_final    = float(cache_config.get('ema_alpha_final', 0.85))
        self.warmup_rounds  = int(cache_config.get('ema_warmup_rounds', 20))

        safe_p = np.clip(self.prior_prob, 1e-6, 1.0 - 1e-6)
        self.initial_logit = float(np.log(safe_p / (1.0 - safe_p)))

        # [極致記憶體控管]
        # f_global: 儲存全域狀態的主記憶體池
        # _temp_buffer: 專門用於 NumPy 原地運算的緩衝區，避免產生 Temp Arrays
        self.f_global     = None
        self._temp_buffer = None
        self._initial_id  = None   # 用於嚴格斷言記憶體位址

    # ──────────────────────────────────────────────────────────────────────────
    # 初始化
    # ──────────────────────────────────────────────────────────────────────────

    def initialize_window_cache(self) -> np.ndarray:
        """在每個 PIT 時間窗開始前，強制重置全域狀態與緩衝區。"""
        self.f_global     = np.full(self.num_nodes, self.initial_logit, dtype=np.float32)
        self._temp_buffer = np.empty(self.num_nodes, dtype=np.float32)

        # 記錄初始化的記憶體位址，做為後續防漏斷言的基準
        self._initial_id = id(self.f_global)
        return self.f_global

    # ──────────────────────────────────────────────────────────────────────────
    # 私有工具：動態 Alpha 排程
    # 【修復 BUG-DSL8-1】統一方法名稱為 _get_dynamic_alpha，
    #   移除不存在的 _calculate_ema_alpha 別稱。
    # ──────────────────────────────────────────────────────────────────────────

    def _get_dynamic_alpha(self, current_round: int) -> float:
        """
        計算當前樹 (Iteration) 對應的動態 alpha 值。

        - current_round < warmup_rounds  → 線性從 alpha_init 升至 alpha_final
        - current_round >= warmup_rounds → 固定 alpha_final
        - use_ema == False               → 直接回傳 1.0 (等同完整覆寫)
        """
        if not self.use_ema:
            return 1.0
        if current_round >= self.warmup_rounds:
            return self.alpha_final

        progress = current_round / float(self.warmup_rounds)
        return self.alpha_init + progress * (self.alpha_final - self.alpha_init)

    # ──────────────────────────────────────────────────────────────────────────
    # 公開 API：由 Callback 呼叫的批次/全域更新
    # ──────────────────────────────────────────────────────────────────────────

    def update_cache(self,
                     active_indices: np.ndarray,
                     current_preds: np.ndarray,
                     current_round: int) -> None:
        """
        執行嚴格的 Zero-Copy EMA 原地更新 (供 GlobalGraphUpdateCallback 呼叫)。

        active_indices 長度若等於 num_nodes，視為全域更新，採用最高效的
        np.copyto / 三步原地 EMA 路徑；否則退化為局部更新。
        """
        if self.f_global is None:
            raise RuntimeError("嚴重錯誤：Global Cache 尚未被初始化！請先呼叫 initialize_window_cache()。")

        # 8.5 前測：進入更新邏輯前，確認記憶體指標未被污染
        assert id(self.f_global) == self._initial_id, \
            "致命錯誤 (前測)：f_global 記憶體位址已偏移，可能發生了潛在的深拷貝！"

        alpha = self._get_dynamic_alpha(current_round)
        is_global_update = (len(active_indices) == self.num_nodes)

        if alpha >= 1.0:
            # 完整覆寫路徑 (alpha=1.0, EMA 已退化為直接替換)
            if is_global_update:
                np.copyto(self.f_global, current_preds)       # O(1) 記憶體拷貝，不產生新物件
            else:
                self.f_global[active_indices] = current_preds
        else:
            # ── 零拷貝 EMA 原地更新 (Zero-Copy In-Place Operations) ──────────
            if is_global_update:
                # 步驟 1：f_global = f_global * (1 - alpha)
                np.multiply(self.f_global, 1.0 - alpha, out=self.f_global)

                # 步驟 2：_temp_buffer = current_preds * alpha
                np.multiply(current_preds, alpha, out=self._temp_buffer)

                # 步驟 3：f_global = f_global + _temp_buffer
                np.add(self.f_global, self._temp_buffer, out=self.f_global)
            else:
                # 局部更新降級路徑
                # Advanced Indexing 在 NumPy 必定會產生 Copy，但透過此寫法
                # 將 GC 負擔降到最低。
                old_vals = self.f_global[active_indices]
                new_vals = np.empty_like(old_vals)
                np.multiply(old_vals, 1.0 - alpha, out=new_vals)
                np.add(new_vals, current_preds * alpha, out=new_vals)
                self.f_global[active_indices] = new_vals

        # 8.5 後測：更新結束後的終極防線
        assert id(self.f_global) == self._initial_id, \
            "致命錯誤 (後測)：原地更新失敗，f_global 發生了記憶體深拷貝！"

    def update_cache_inplace(self, f_all_new: np.ndarray, current_round: int) -> None:
        """
        執行物理意義上的全域原地 EMA 更新，嚴格封鎖 GC。

        此方法由 train.py 的 Phase 10.6 直接呼叫，傳入對全域 DMatrix 做出
        完整推論後取得的 f_all_new (shape: [num_nodes,])。

        修復說明
        ─────────
        [BUG-DSL8-1] 呼叫不存在的 self._calculate_ema_alpha → 改為 self._get_dynamic_alpha。
        [BUG-DSL8-2] `f_all_new * alpha` 隱式產生臨時陣列 → 改用
                     np.multiply(f_all_new, alpha, out=self._temp_buffer)。
        [BUG-DSL8-3] 缺少 _initial_id 斷言 → 補齊前測與後測斷言。
        [BUG-DSL8-4] 缺少 None 防護 → 補齊初始化前置檢查。
        """
        # ── 【修復 BUG-DSL8-4】初始化防護 ─────────────────────────────────────
        if self.f_global is None:
            raise RuntimeError("嚴重錯誤：Global Cache 尚未被初始化！請先呼叫 initialize_window_cache()。")

        # ── 【修復 BUG-DSL8-3】前測：記憶體位址不得偏移 ────────────────────────
        assert id(self.f_global) == self._initial_id, \
            "致命錯誤 (前測)：f_global 記憶體位址已偏移，可能發生了深拷貝！"

        # ── 【修復 BUG-DSL8-1】使用正確方法名稱取得動態 Alpha ─────────────────
        alpha         = self._get_dynamic_alpha(current_round)
        one_minus_alpha = 1.0 - alpha

        # ── 核心三步原地 EMA（Zero-Copy In-Place）─────────────────────────────
        # 取得 f_global 的本地參照 (Python 不會因此改變 id)
        f_global = self.f_global

        # 步驟 1：f_global = f_global * (1 - alpha)
        np.multiply(f_global, one_minus_alpha, out=f_global)

        # 步驟 2：【修復 BUG-DSL8-2】使用預配置 _temp_buffer 取代隱式臨時陣列
        #         原始錯誤寫法：np.add(f_global, f_all_new * alpha, out=f_global)
        #                        ↑ `f_all_new * alpha` 在此處配置了一個 ~14MB 的臨時陣列
        #         修正寫法：先寫入 _temp_buffer，再原地累加
        np.multiply(f_all_new, alpha, out=self._temp_buffer)

        # 步驟 3：f_global = f_global + _temp_buffer
        np.add(f_global, self._temp_buffer, out=f_global)

        # ── 【修復 BUG-DSL8-3】後測：確認原地操作未引發記憶體重新配置 ──────────
        assert id(self.f_global) == self._initial_id, \
            "致命錯誤 (後測)：update_cache_inplace 原地更新失敗，f_global 發生記憶體深拷貝！"

    # ──────────────────────────────────────────────────────────────────────────
    # 公開 API：狀態讀取
    # ──────────────────────────────────────────────────────────────────────────

    def get_global_state(self) -> np.ndarray:
        """回傳 f_global 的記憶體參照 (非拷貝)。呼叫前請確保已完成初始化。"""
        if self.f_global is None:
            raise RuntimeError("嚴重錯誤：Global Cache 尚未被初始化！")
        return self.f_global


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
        self.assembler    = SpMVTopologicalEngine(config)

        # 注入 8.1 階段初始化的全域快取管理器
        self.cache_manager     = cache_manager
        self.current_iteration = 0   # 追蹤當前生長到的樹的棵數

        # 這些變數會在每個 PIT (Point-in-Time) 視窗開始前，由外層主迴圈更新
        self.current_L_tilde:        sp.csr_matrix = None
        self.current_d_bar:          np.ndarray    = None
        self.current_lambda:         float          = 0.0
        self.current_active_indices: np.ndarray    = None

    def update_window_context(self,
                              L_tilde:        sp.csr_matrix,
                              d_bar:          np.ndarray,
                              lambda_t:       float,
                              active_indices: np.ndarray) -> None:
        """在每個新的時間窗推論/訓練開始前，更新圖譜的物理環境。"""
        self.current_L_tilde         = L_tilde
        self.current_d_bar           = d_bar
        self.current_lambda          = lambda_t
        self.current_active_indices  = active_indices
        # 每次進入新的時間窗 (PIT)，樹的模型是重新開始的，計數器必須歸零
        self.current_iteration       = 0

    def get_decoupled_objective(self) -> Callable:
        """
        回傳解耦後的回呼函式，供 XGBoost 呼叫。
        完全依賴 Callback 注入的 Global Cache，不在 Objective 內部更新快取。
        """
        def custom_objective(preds_t: np.ndarray, dtrain: Any) -> Tuple[np.ndarray, np.ndarray]:
            labels = dtrain.get_label()

            # 完全信任 Callback 已為我們準備好最新的 t-1 全域狀態
            f_global_t_minus_1 = self.cache_manager.get_global_state()
            f_global_readonly  = f_global_t_minus_1.view()
            f_global_readonly.flags.writeable = False

            # 基礎表格梯度計算 (Local Space)
            g_focal_batch, h_focal_batch = self.focal_engine.compute_focal_derivatives(
                preds_t, labels)

            # 解耦拓樸梯度的 SpMV 運算與融合 (Global -> Batch Space)
            g_total_batch, h_total_batch = self.assembler.assemble_gradients(
                preds_global    = f_global_readonly,
                g_focal_batch   = g_focal_batch,
                h_focal_batch   = h_focal_batch,
                L_tilde         = self.current_L_tilde,
                d_bar           = self.current_d_bar,
                lambda_t        = self.current_lambda,
                active_indices  = self.current_active_indices
            )

            return g_total_batch, h_total_batch

        return custom_objective


class GlobalGraphUpdateCallback(xgb.callback.TrainingCallback):
    """
    階段 8.4：樹模型原生訓練迴圈之回調掛載。
    在每一棵樹生長完畢後 (after_iteration)，強制對全域 DMatrix 進行推論，
    並將最新的 Logits 送入 EMA 快取管理器，驅動延遲逼近系統。
    """

    def __init__(self,
                 cache_manager: EMAGlobalPredictionCacheManager,
                 dglobal:       xgb.DMatrix,
                 total_nodes:   int):
        self.cache_manager  = cache_manager
        self.dglobal        = dglobal
        self.global_indices = np.arange(total_nodes, dtype=np.int32)

    def after_iteration(self,
                        model:     xgb.Booster,
                        epoch:     int,
                        evals_log: Dict[str, Any]) -> bool:
        """
        在第 t 棵樹建構完成後自動觸發。

        參數:
            model:     當前的 XGBoost Booster 實體
            epoch:     當前的迭代次數 (Iteration t)
            evals_log: 評估指標日誌

        回傳:
            bool: 固定回傳 False (繼續訓練)
        """
        # 1. 全域極速推論（output_margin=True 取原始 Logits）
        f_current_t = model.predict(self.dglobal, output_margin=True)

        # 2. 驅動 EMA 狀態快取更新
        self.cache_manager.update_cache(
            active_indices = self.global_indices,
            current_preds  = f_current_t,
            current_round  = epoch
        )

        return False   # 繼續訓練迴圈


class ColdStartStateInheritor:
    """
    階段 8.6：動態時序流 (PIT) 之冷啟動狀態繼承引擎。
    在 PIT 時間窗推進時，利用鄰居在 T 時間點的穩定預測值，
    為 T+1 時間點新加入的節點初始化合理的 Logits，消弭狀態斷層。
    """

    def __init__(self, cache_manager: EMAGlobalPredictionCacheManager):
        self.cache_manager = cache_manager
        self.initial_logit = cache_manager.initial_logit
        self.num_nodes     = cache_manager.num_nodes

    def inherit_states(self,
                       active_nodes_T:        np.ndarray,
                       active_nodes_T_plus_1: np.ndarray,
                       L_tilde_T_plus_1:      sp.csr_matrix) -> Dict[str, Any]:
        """
        執行新節點的狀態繼承。

        參數:
            active_nodes_T:        T 時間點活躍的節點 ID 陣列
            active_nodes_T_plus_1: T+1 時間點活躍的節點 ID 陣列
            L_tilde_T_plus_1:      T+1 時間點建構的對稱正規化拉普拉斯矩陣

        回傳:
            metrics: 繼承過程的統計與稽核指標
        """
        # 1. 找出全新加入的「菜鳥節點」(Newcomers)
        newcomers = np.setdiff1d(
            active_nodes_T_plus_1, active_nodes_T, assume_unique=True)

        if newcomers.size == 0:
            return {
                'new_nodes_count':         0,
                'inherited_count':         0,
                'isolated_fallback_count': 0,
                'mean_inherited_logit':    0.0
            }

        # 2. 準備繼承運算
        f_global = self.cache_manager.get_global_state()
        f_frozen = f_global.copy()
        f_frozen[newcomers] = 0.0   # 避免新節點互相干擾

        # 3. 透過 L_tilde 進行鄰居狀態的極速聚合 (O(|E|))
        newcomer_rows = L_tilde_T_plus_1[newcomers, :]
        abs_weights   = np.abs(newcomer_rows.data)
        abs_row_matrix = sp.csr_matrix(
            (abs_weights, newcomer_rows.indices, newcomer_rows.indptr),
            shape=newcomer_rows.shape
        )

        neighbor_sum_logits = abs_row_matrix.dot(f_frozen)
        degree_sums         = abs_row_matrix.sum(axis=1).A1

        # 4. 更新新節點狀態
        inherited_count = 0
        isolated_count  = 0

        for i, node_id in enumerate(newcomers):
            if degree_sums[i] > 1e-6:
                f_global[node_id] = neighbor_sum_logits[i] / degree_sums[i]
                inherited_count += 1
            else:
                f_global[node_id] = self.initial_logit
                isolated_count   += 1

        metrics = {
            'new_nodes_count':         len(newcomers),
            'inherited_count':         inherited_count,
            'isolated_fallback_count': isolated_count,
            'mean_inherited_logit':    float(np.mean(f_global[newcomers]))
        }

        return metrics
