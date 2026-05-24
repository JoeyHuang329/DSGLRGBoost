import numpy as np
import scipy.sparse as sp
from typing import Tuple, Dict, Any, Callable

class FocalLossEngine:
    """
    階段 9.3: 向量化 Focal Loss 基礎梯度計算引擎
    """
    def __init__(self, config: Dict[str, Any]):
        loss_config = config.get('objective_function', {}).get('focal_loss', {})
        self.gamma = float(loss_config.get('gamma', 2.0))
        self.alpha = float(loss_config.get('alpha', 0.75))
        self.eps = float(loss_config.get('epsilon', 1e-6))

    def compute_focal_derivatives(self, logits: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p = 1.0 / (1.0 + np.exp(-logits))
        p = np.clip(p, self.eps, 1.0 - self.eps)
        y = labels.astype(np.float32)
        
        g = np.zeros_like(logits, dtype=np.float32)
        h = np.zeros_like(logits, dtype=np.float32)
        
        pos_mask = (y == 1)
        neg_mask = (y == 0)
        
        if np.any(pos_mask):
            p_pos = p[pos_mask]
            log_p = np.log(p_pos)
            term1_pos = self.gamma * p_pos * log_p - (1.0 - p_pos)
            g[pos_mask] = self.alpha * np.power(1.0 - p_pos, self.gamma) * term1_pos
            term2_pos = -self.gamma * (self.gamma * p_pos * log_p - 1.0 + p_pos) + \
                        (1.0 - p_pos) * (self.gamma * log_p + self.gamma + 1.0)
            h[pos_mask] = self.alpha * p_pos * np.power(1.0 - p_pos, self.gamma) * term2_pos

        if np.any(neg_mask):
            p_neg = p[neg_mask]
            log_1_p = np.log(1.0 - p_neg)
            term1_neg = p_neg - self.gamma * (1.0 - p_neg) * log_1_p
            g[neg_mask] = (1.0 - self.alpha) * np.power(p_neg, self.gamma) * term1_neg
            term2_neg = self.gamma * (p_neg - self.gamma * (1.0 - p_neg) * log_1_p) + \
                        p_neg * (1.0 + self.gamma * log_1_p + self.gamma)
            h[neg_mask] = (1.0 - self.alpha) * np.power(p_neg, self.gamma) * (1.0 - p_neg) * term2_neg

        h = np.clip(h, a_min=self.eps, a_max=None)
        return g, h

class SpMVTopologicalEngine:
    """
    階段 9.4: 極速 SpMV 拓樸梯度推演引擎
    """
    def __init__(self, config: Dict[str, Any]):
        self.clip_val = float(config.get('objective_function', {}).get('gradient_clip', 5.0)) ### 原本是 15.0

    def compute_topological_derivatives(self, 
                                        f_global_t_minus_1: np.ndarray, 
                                        L_tilde: sp.csr_matrix, 
                                        d_bar: np.ndarray,
                                        lambda_t: float) -> Tuple[np.ndarray, np.ndarray]:
        mu = 0.0134  # DGraph-Fin 的先驗詐騙比例
        mu_logit = np.log(mu / (1 - mu))
        f_centered = f_global_t_minus_1 - mu_logit  # 平移到先驗中心
        # 後續所有計算用 f_centered 取代 f_global_t_minus_1
        
        if lambda_t == 0.0:
            # 保留 [1] 的兩行程式碼的化是被 \mu 平移過的；保留 [2] 的兩行程式碼的化是沒有被 \mu 平移過的。
            # g_topo_global = np.zeros_like(f_global_t_minus_1, dtype=np.float32) # [2]
            g_topo_global = np.zeros_like(f_centered, dtype=np.float32) # [1]
            h_topo_global = np.zeros_like(d_bar, dtype=np.float32)
            return g_topo_global, h_topo_global

        # g_topo_global = lambda_t * L_tilde.dot(f_global_t_minus_1) # [2]
        g_topo_global = lambda_t * L_tilde.dot(f_centered) # [1]
        # 梯度裁剪 (Gradient Clipping)：防止單一節點的極端推斥力導致梯度爆炸
        g_topo_global = np.clip(g_topo_global, -self.clip_val, self.clip_val)

        h_topo_global = lambda_t * d_bar

        return g_topo_global.astype(np.float32), h_topo_global.astype(np.float32)

class GlobalGradientAssembler:
    """
    階段 9.5 & 9.6: 全局梯度降維、融合、凸性防護與 C-Contiguous 記憶體回傳
    """
    def __init__(self, config: Dict[str, Any]):
        self.eps = float(config.get('objective_function', {}).get('focal_loss', {}).get('epsilon', 1e-5))

    def assemble_and_shield(self, 
                            g_focal_batch: np.ndarray, 
                            h_focal_batch: np.ndarray, 
                            g_topo_global: np.ndarray, 
                            h_topo_global: np.ndarray, 
                            active_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        
        # 1. 維度降解 (Global -> Batch Space)
        g_topo_batch = g_topo_global[active_indices]
        h_topo_batch = h_topo_global[active_indices]

        # 2. 雙重力場融合 (Force Superposition)
        g_total_batch = g_focal_batch + g_topo_batch
        h_total_batch = h_focal_batch + h_topo_batch

        # 3. 階段 9.5: 終極凸性防護 (Convexity Shield)
        h_total_batch = np.clip(h_total_batch, a_min=self.eps, a_max=None)
        
        assert np.all(h_total_batch >= self.eps), "致命錯誤 (Stage 9.5)：Hessian 凸性防護失效！"
        assert not np.any(np.isnan(g_total_batch)), "致命錯誤 (Stage 9.5)：總梯度出現 NaN！"

        # 4. 階段 9.6: 記憶體佈局強制轉換 (Memory C-Contiguous Guard)
        # 由於 numpy 的 advanced indexing (如 global[active_indices]) 可能會回傳 non-contiguous 的陣列
        # 若直接將其傳給 XGBoost 的 C++ 引擎，將會引發不可預期的崩潰
        g_final = np.ascontiguousarray(g_total_batch, dtype=np.float32)
        h_final = np.ascontiguousarray(h_total_batch, dtype=np.float32)

        return g_final, h_final

class TopologicalGradientEngine:
    """
    階段 7.2：動態符號圖拉普拉斯正則化梯度運算引擎。
    基於已高度優化的 \tilde{L} (CSR 格式)，執行 O(|E|) 的拓樸梯度計算。
    """
    def __init__(self, config: Dict[str, Any]):
        # 在 yaml 的 objective_function 中可設定防止數值極端的邊界
        self.config = config.get('objective_function', {})
        self.clip_val = float(self.config.get('gradient_clip', 15.0))

    def compute_topological_derivatives(self, 
                                        preds: np.ndarray, 
                                        L_tilde: sp.csr_matrix, 
                                        lambda_t: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        計算拓樸懲罰項對 Logits 的一階梯度 (g_topo) 與二階對角導數 (h_topo)。
        
        參數:
            preds: 模型當前迭代輸出的 Logits 陣列 (N,)
            L_tilde: 階段 6 產出的對稱正規化符號拉普拉斯矩陣 (N, N)
            lambda_t: 階段 4.4 閘門函數核發的當下時間點正則化係數
            
        回傳:
            g_topo: 拓樸一階梯度陣列 (N,)
            h_topo: 拓樸二階對角導數陣列 (N,)
        """
        # 1. 物理防呆：若預熱期閘門關閉 (lambda_t == 0)，直接回傳零向量
        if lambda_t == 0.0:
            return np.zeros_like(preds, dtype=np.float32), np.zeros_like(preds, dtype=np.float32)

        # ---------------------------------------------------------
        # 2. 拓樸一階梯度運算 (First-order Gradient)
        # 數學式： g_topo = \lambda * \tilde{L} * \mathbf{f}
        # ---------------------------------------------------------
        # 利用 scipy.sparse 的 CSR dot 進行極速 SpMV (Sparse Matrix-Vector Multiplication)
        g_topo = lambda_t * L_tilde.dot(preds)

        # 梯度截斷 (Gradient Clipping)：防止少數極端 Logits 在乘以權重後造成梯度爆炸
        g_topo = np.clip(g_topo, -self.clip_val, self.clip_val).astype(np.float32)

        # ---------------------------------------------------------
        # 3. 拓樸二階對角導數運算 (Second-order Diagonal Hessian)
        # 數學式： h_topo = \lambda * diag(\tilde{L})
        # ---------------------------------------------------------
        # 直接提取 CSR 矩陣的對角線元素。
        # 根據 6.5 階段的嚴格斷言，有效節點的對角線必定為 1.0，孤立節點為 0.0。
        L_diag = L_tilde.diagonal()
        h_topo = (lambda_t * L_diag).astype(np.float32)

        return g_topo, h_topo

class LaggedStateCache:
    """
    階段 7.5：梯度解耦與延遲預測狀態快取引擎 (Lagged State Caching)。
    負責橋接 GBDT 的局部訓練狀態與圖論的全域拓樸狀態，
    打破空間訊息傳遞與序列加法模型之間的依賴死結。
    """
    def __init__(self, config: Dict[str, Any]):
        # 取得全域節點總數 (DGraph-Fin 為 3,700,550)
        self.num_nodes = config.get('dataset', {}).get('total_nodes', 3700550)
        
        cache_config = config.get('objective_function', {}).get('lagged_caching', {})
        self.default_logit = float(cache_config.get('initial_logit', 0.0))
        
        # [極致記憶體控管] 
        # 預先配置一塊連續的記憶體池，生命週期貫穿整個訓練過程。
        # 使用 float32，總記憶體佔用僅約 14.1 MB (3.7M * 4 bytes)
        self.f_global = np.full(self.num_nodes, self.default_logit, dtype=np.float32)

    def sync_and_get_global_state(self, 
                                  active_indices: np.ndarray, 
                                  preds_t_minus_1: np.ndarray) -> np.ndarray:
        """
        同步當前訓練批次的預測值至全域快取，並回傳完整的全域狀態視圖。
        
        參數:
            active_indices: 參與本次梯度計算的節點 ID 陣列 (例如 Train Mask 的索引)
            preds_t_minus_1: XGBoost/LightGBM 傳入的當前累積預測值 (Logits)
            
        回傳:
            f_global: 更新後的完整 370 萬維度預測向量 (Zero-copy Reference)
        """
        # 1. 原地更新 (In-place update)
        # 這是 Numpy 的 Advanced Indexing，直接覆寫特定記憶體位址，不產生新陣列
        self.f_global[active_indices] = preds_t_minus_1

        # 2. 回傳記憶體參照 (不發生深拷貝)
        # 此向量將直接送入 7.3 階段的 SpMV 引擎進行 \tilde{L} * f_global 運算
        return self.f_global

    def slice_gradients_to_batch(self, 
                                 g_global: np.ndarray, 
                                 h_global: np.ndarray, 
                                 active_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        將全域算出的拓樸梯度，精確裁切回 XGBoost 預期的訓練集維度。
        """
        # 樹模型只需要知道「當下參與訓練的樣本」的梯度
        g_batch = g_global[active_indices]
        h_batch = h_global[active_indices]
        
        return g_batch, h_batch
    
class LaplacianObjectiveWrapper:
    """
    階段 7.6：高階目標函數 API 封裝。
    負責整合 Focal Loss, Topological Gradient 與 Lagged Cache，
    提供符合 XGBoost/LightGBM custom_objective 簽名的介面。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # 實例化底層引擎
        self.focal_engine = FocalLossEngine(config)
        self.assembler = GlobalGradientAssembler(config)
        self.cache = LaggedStateCache(config)
        
        # 這些變數需要在每個 Time Window (或每次迭代前) 由主迴圈動態注入
        self.current_L_tilde: sp.csr_matrix = None
        self.current_d_bar: np.ndarray = None
        self.current_lambda: float = 0.0
        self.current_active_indices: np.ndarray = None

    def update_graph_context(self, L_tilde: sp.csr_matrix, d_bar: np.ndarray, lambda_t: float, active_indices: np.ndarray):
        """
        在每輪 Boosting (或每個 PIT 時間窗) 開始前，由主迴圈呼叫以更新圖譜環境。
        """
        self.current_L_tilde = L_tilde
        self.current_d_bar = d_bar
        self.current_lambda = lambda_t
        self.current_active_indices = active_indices

    def get_objective_function(self) -> Callable:
        def custom_objective(preds: np.ndarray, dtrain: Any) -> Tuple[np.ndarray, np.ndarray]:
            # 1. 取得標籤 (N_batch,)
            labels = dtrain.get_label()
            
            # 2. 同步全域快取 (將 N_batch 更新進 N_global)
            f_global = self.cache.sync_and_get_global_state(
                self.current_active_indices, preds
            )
            
            # 3. 計算基礎表格梯度 (N_batch,)
            g_focal, h_focal = self.focal_engine.compute_focal_derivatives(preds, labels)
            
            # 4. 全域 SpMV 融合、降解與凸性防護
            # 這裡明確傳入 active_indices，讓 Assembler 內部幫我們處理好維度裁切
            g_total_batch, h_total_batch = self.assembler.assemble_gradients(
                preds_global=f_global, 
                g_focal_batch=g_focal, 
                h_focal_batch=h_focal, 
                L_tilde=self.current_L_tilde,
                d_bar=self.current_d_bar,
                lambda_t=self.current_lambda,
                active_indices=self.current_active_indices
            )
            
            # 回傳給 XGBoost 的梯度，完美符合 dtrain 的維度
            return g_total_batch, h_total_batch
            
        return custom_objective

class DynamicPITObjectiveWrapper:
    def __init__(self, config, cache_manager, focal_engine, topo_engine):
        self.config = config
        self.cache_manager = cache_manager
        self.focal_engine = focal_engine
        self.topo_engine = topo_engine
        self.eps_h = float(config.get('objective_function', {})
                               .get('laplacian_regularization', {})
                               .get('hessian_convexity_epsilon', 1e-5))
        self.L_tilde_T = None
        self.d_bar_T = None          # ← 新增
        self.lambda_T = 0.0
        self.active_indices = None

    def update_graph_context(self,
                             L_tilde_T: sp.csr_matrix,
                             d_bar_T: np.ndarray,        # ← 新增
                             lambda_T: float,
                             active_indices: np.ndarray):
        self.L_tilde_T = L_tilde_T
        self.d_bar_T = d_bar_T                           # ← 新增
        self.lambda_T = lambda_T
        self.active_indices = active_indices

    def __call__(self, preds_batch, dtrain):
        labels_batch = dtrain.get_label()

        g_focal_batch, h_focal_batch = self.focal_engine.compute_focal_derivatives(
            preds_batch, labels_batch)

        f_global = self.cache_manager.get_global_state()

        g_topo_global, h_topo_global = self.topo_engine.compute_topological_derivatives(
            f_global_t_minus_1=f_global,
            L_tilde=self.L_tilde_T,
            d_bar=self.d_bar_T,          # ← 補上遺漏的參數
            lambda_t=self.lambda_T
        )

        g_topo_batch = g_topo_global[self.active_indices]
        h_topo_batch = h_topo_global[self.active_indices]

        g_total_batch = g_focal_batch + g_topo_batch
        h_total_batch = h_focal_batch + h_topo_batch
        h_total_batch = np.maximum(h_total_batch, self.eps_h)

        return g_total_batch, h_total_batch

class GradientQAAuditor:
    """
    階段 7.6：數值梯度精準校驗器 (Finite Difference QA)。
    透過微小擾動逼近真實梯度，驗證分析解的正確性。
    """
    def __init__(self, objective_wrapper: LaplacianObjectiveWrapper, epsilon: float = 1e-4):
        self.obj = objective_wrapper
        self.eps = epsilon
        self.tolerance = 1e-3  # 允許的相對/絕對誤差容忍度

    def _compute_loss_scalar(self, preds_global: np.ndarray, labels_batch: np.ndarray, active_indices: np.ndarray) -> float:
        """
        計算全域的純量損失 (Scalar Loss)。
        包含 Focal Loss (僅針對 active_indices) 與 Laplacian 正則化項 (針對全域)。
        """
        # 1. Focal Loss (簡化版，僅供測試計算總和)
        p = 1.0 / (1.0 + np.exp(-preds_global[active_indices]))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        y = labels_batch
        
        gamma = self.obj.focal_engine.gamma
        alpha = self.obj.focal_engine.alpha
        
        loss_pos = -alpha * (1 - p)**gamma * np.log(p) * y
        loss_neg = -(1 - alpha) * p**gamma * np.log(1 - p) * (1 - y)
        total_focal_loss = np.sum(loss_pos + loss_neg)
        
        # 2. Laplacian Penalty: \frac{\lambda}{2} f^T \tilde{L} f
        lambda_t = self.obj.current_lambda
        L_tilde = self.obj.current_L_tilde
        
        # 稀疏矩陣二次型計算
        penalty = 0.5 * lambda_t * np.dot(preds_global, L_tilde.dot(preds_global))
        
        return total_focal_loss + penalty

    def run_finite_difference_check(self, preds_batch: np.ndarray, labels_batch: np.ndarray, num_samples: int = 5):
        """
        隨機抽取 num_samples 個節點，比較分析梯度與數值梯度。
        """
        print("\n" + "="*60)
        print(" 啟動有限差分法數值梯度校驗 (Finite Difference QA)")
        print("="*60)
        
        # 建立 Mock 的 DMatrix 物件以餵給 objective
        class MockDMatrix:
            def __init__(self, labels): self.labels = labels
            def get_label(self): return self.labels
        dtrain = MockDMatrix(labels_batch)
        
        # 取得待測函數與分析梯度
        custom_obj = self.obj.get_objective_function()
        g_analytical, _ = custom_obj(preds_batch.copy(), dtrain)
        
        active_indices = self.obj.current_active_indices
        f_global_base = self.obj.cache.f_global.astype(np.float64)  # 使用更高精度的 float64 進行數值梯度計算，減少誤差累積
        
        # 隨機抽樣進行擾動測試
        test_indices = np.random.choice(len(preds_batch), size=num_samples, replace=False)
        passed_all = True
        
        for idx in test_indices:
            global_idx = active_indices[idx]
            
            # 產生擾動
            preds_plus = f_global_base.copy()
            preds_plus[global_idx] += self.eps
            
            preds_minus = f_global_base.copy()
            preds_minus[global_idx] -= self.eps
            
            # 計算數值損失
            loss_plus = self._compute_loss_scalar(preds_plus, labels_batch, active_indices)
            loss_minus = self._compute_loss_scalar(preds_minus, labels_batch, active_indices)
            
            # 中央差分 (Central Difference)
            g_numerical = (loss_plus - loss_minus) / (2 * self.eps)
            
            # 對比分析解
            g_analy = g_analytical[idx]
            diff = abs(g_numerical - g_analy)
            
            print(f"[Node {global_idx}] 數值梯度: {g_numerical: >9.5f} | 分析梯度: {g_analy: >9.5f} | 絕對誤差: {diff: >9.5e}")
            
            if diff > self.tolerance:
                print(f"  X 警告：節點 {global_idx} 梯度驗證失敗！")
                passed_all = False
                
        if passed_all:
            print("-" * 60)
            print(" V 數值梯度校驗完美通過！微積分推導與程式碼實作絕對一致。")
            print("   模型具備進入實質訓練的資格。")
        else:
            print("-" * 60)
            print(" X 校驗失敗。請回頭檢查 DS71 或 DS73 的推導與陣列維度。")