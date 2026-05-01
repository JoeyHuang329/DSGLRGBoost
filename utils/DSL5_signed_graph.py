import numpy as np
import time
import scipy.sparse as sp
import numpy as np
from typing import Dict, Any, Tuple, List

# utils/DS51_feature_aligner.py
class PITFeatureAligner:
    """
    PIT 拓樸與特徵空間對齊引擎 (Topology & Feature Space Aligner)。
    利用 NumPy 進階索引 (Advanced Indexing) 在 O(|E|) 時間內完成來源與目標節點特徵的批量提取。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
    def align_edge_features(self, 
                            X_global: np.ndarray, 
                            v_rows: np.ndarray, 
                            v_cols: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        根據當下 PIT 快照的邊界索引，提取兩端節點的特徵矩陣。
        
        參數:
            X_global: 全局節點特徵矩陣，形狀為 (N, F)
            v_rows: 當前快照的來源節點索引 1D 陣列，長度為 |E|
            v_cols: 當前快照的目標節點索引 1D 陣列，長度為 |E|
            
        回傳:
            X_src: 來源節點特徵矩陣，形狀為 (|E|, F)
            X_dst: 目標節點特徵矩陣，形狀為 (|E|, F)
            metrics: 效能與記憶體監控指標
        """
        start_time = time.perf_counter()
        
        # 1. 向量化特徵提取 (觸發 Advanced Indexing)
        # 注意：此處會產生 Memory Copy，無法為 Zero-Copy View
        X_src = X_global[v_rows]
        X_dst = X_global[v_cols]
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 2. 計算記憶體足跡 (MB)
        # 由於是拷貝，我們必須嚴格監控記憶體佔用，避免 OOM (Out of Memory)
        mem_mb_src = X_src.nbytes / (1024 ** 2)
        mem_mb_dst = X_dst.nbytes / (1024 ** 2)
        total_mem_mb = mem_mb_src + mem_mb_dst
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'mem_mb_src': mem_mb_src,
            'mem_mb_dst': mem_mb_dst,
            'total_mem_mb': total_mem_mb,
            'edge_count': len(v_rows)
        }
        
        return X_src, X_dst, metrics
    
# utils/DS52_sign_initializer.py
class UnsupervisedSignInitializer:
    """
    無監督連續符號基準初始化器。
    基於特徵空間的幾何餘弦相似度，為每一條邊賦予 [-1, 1] 的連續權重。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config.get('sign_initialization', {})
        self.epsilon = float(self.config.get('epsilon', 1e-8))
        bounds = self.config.get('clip_bounds', [-1.0, 1.0])
        self.lower_bound = float(bounds[0])
        self.upper_bound = float(bounds[1])

    def compute_base_weights(self, X_src: np.ndarray, X_dst: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        運用愛因斯坦求和約定 (einsum) 執行極速、零暫存記憶體的餘弦相似度計算。
        
        參數:
            X_src: 來源節點特徵矩陣，形狀為 (|E|, F)
            X_dst: 目標節點特徵矩陣，形狀為 (|E|, F)
            
        回傳:
            W_base: 連續符號基準權重陣列，形狀為 (|E|,)
            metrics: 效能與統計指標
        """
        start_time = time.perf_counter()
        
        # 1. 計算分子：內積 (Dot Product)
        # 'ij,ij->i' 代表將第 i 條邊的兩個 j 維特徵向量相乘並加總
        dot_product = np.einsum('ij,ij->i', X_src, X_dst)
        
        # 2. 計算分母：向量長度 (L2 Norm)
        norm_src = np.sqrt(np.einsum('ij,ij->i', X_src, X_src))
        norm_dst = np.sqrt(np.einsum('ij,ij->i', X_dst, X_dst))
        
        # 3. 餘弦相似度計算與安全防護
        denominator = (norm_src * norm_dst) + self.epsilon
        W_base = dot_product / denominator
        
        # 4. 數值穩定性裁切 (Clipping)
        # 避免浮點數誤差產生 1.0000001 的不合法權重
        W_base = np.clip(W_base, self.lower_bound, self.upper_bound)
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 5. 統計指標盤點
        # 計算正向、負向與中性邊的比例，驗證異質性網路特徵
        positive_edges = np.sum(W_base > 0)
        negative_edges = np.sum(W_base < 0)
        zero_edges = np.sum(W_base == 0)
        total_edges = len(W_base)
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'pos_ratio': positive_edges / total_edges if total_edges > 0 else 0,
            'neg_ratio': negative_edges / total_edges if total_edges > 0 else 0,
            'mean_weight': float(np.mean(W_base)),
            'std_weight': float(np.std(W_base))
        }
        
        return W_base.astype(np.float32), metrics
    
# utils/DS53_domain_overwriter.py
class DomainKnowledgeOverwriter:
    """
    業務領域驅動之符號強制覆寫器 (Domain-Driven Sign Overwriter)。
    基於專家規則 (如相同設備、相同 IP 等)，強制修正純數學計算的基礎權重。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('domain_rules', {})
        self.enabled = rules.get('enable_homophilic_overwrite', True)
        self.overwrite_weight = float(rules.get('overwrite_weight', 1.0))
        self.critical_indices = rules.get('critical_feature_indices', [])
        self.tol = float(rules.get('match_tolerance', 1e-5))

    def apply_homophilic_rules(self, 
                               W_base: np.ndarray, 
                               X_src: np.ndarray, 
                               X_dst: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        利用向量化布林遮罩，找出關鍵特徵完全一致的連線，並強制覆寫為強正向權重。
        """
        start_time = time.perf_counter()
        
        # 若未啟用或未設定關鍵特徵，直接回傳原權重
        if not self.enabled or len(self.critical_indices) == 0:
            return W_base, {'elapsed_ms': 0.0, 'overwritten_edges': 0, 'overwrite_ratio': 0.0}

        # 1. 萃取關鍵特徵子矩陣 (Shape: |E| x len(critical_indices))
        X_src_crit = X_src[:, self.critical_indices]
        X_dst_crit = X_dst[:, self.critical_indices]
        
        # 2. 向量化差異計算與布林遮罩生成
        # 使用絕對誤差小於容差 (tol) 來判斷浮點數是否「相等」
        # np.all(..., axis=1) 代表「指定的所有關鍵特徵都必須同時匹配」
        diff = np.abs(X_src_crit - X_dst_crit)
        mask_homo = np.all(diff < self.tol, axis=1)
        
        # 3. 執行 O(1) 記憶體複雜度的 In-place 強制覆寫
        # 將遮罩命中的邊界權重強制設為 1.0
        W_updated = W_base.copy() # 避免直接修改原始傳入的陣列
        W_updated[mask_homo] = self.overwrite_weight
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        overwritten_count = int(np.sum(mask_homo))
        total_edges = len(W_base)
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'overwritten_edges': overwritten_count,
            'overwrite_ratio': overwritten_count / total_edges if total_edges > 0 else 0
        }
        
        return W_updated, metrics
    
# utils/DS54_divergence_profiler.py
class FeatureDivergenceProfiler:
    """
    多維度特徵發散度盤點引擎 (Data-Driven Feature Divergence Profiler)。
    利用向量化運算，自動找出在 Class 0 (正常) 與 Class 1 (詐騙) 之間差異最大的 Top K 特徵。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('divergence_profiling', {})
        self.enabled = rules.get('enable_auto_profiling', True)
        self.top_k = int(rules.get('top_k_features', 3))
        
    def profile_features(self, X_global: np.ndarray, y_global: np.ndarray) -> Tuple[List[int], Dict[str, Any]]:
        """
        計算特徵發散度，回傳最具鑑別度的特徵索引列表與統計數據。
        
        參數:
            X_global: 全局節點特徵矩陣 (N, F)
            y_global: 全局標籤陣列 (N,)
            
        回傳:
            top_k_indices: 發散度最高的 Top K 特徵索引列表
            metrics: 統計與效能指標
        """
        start_time = time.perf_counter()
        
        if not self.enabled:
            return [], {'elapsed_ms': 0.0}

        # 1. 建立類別布林遮罩 (只考慮已知標籤的節點)
        mask_normal = (y_global == 0)
        mask_fraud = (y_global == 1)
        
        # 2. 向量化計算兩類的特徵均值 (Shape: (F,))
        mean_normal = X_global[mask_normal].mean(axis=0)
        mean_fraud = X_global[mask_fraud].mean(axis=0)
        
        # 3. 計算發散度 (絕對均值差 Absolute Mean Difference)
        divergence_scores = np.abs(mean_fraud - mean_normal)
        
        # 4. 取得 Top K 的特徵索引 (由大到小排序)
        # np.argsort 預設是從小到大，[::-1] 將其反轉
        sorted_indices = np.argsort(divergence_scores)[::-1]
        top_k_indices = sorted_indices[:self.top_k].tolist()
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 封裝統計報告
        feature_stats = {}
        for rank, idx in enumerate(top_k_indices):
            feature_stats[f"Rank_{rank+1}_feat_{idx}"] = {
                "divergence": float(divergence_scores[idx]),
                "mean_normal": float(mean_normal[idx]),
                "mean_fraud": float(mean_fraud[idx])
            }
            
        metrics = {
            'elapsed_ms': elapsed_ms,
            'top_k_indices': top_k_indices,
            'feature_stats': feature_stats
        }
        
        return top_k_indices, metrics

# utils/DS55_multi_hetero_overwriter.py
class MultiDimensionalHeteroOverwriter:
    """
    多維度異質偽裝強制覆寫器。
    基於 5.4 階段找出的 Top K 鑑別特徵，掃描極端特徵落差的雙向連線，
    並強制賦予絕對負權重 (-1.0) 以啟動拉普拉斯推斥力。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('domain_rules', {})
        self.enabled = rules.get('enable_heterophilic_overwrite', True)
        self.weight = float(rules.get('hetero_overwrite_weight', -1.0))
        self.target_features = rules.get('hetero_anomaly_features', [])
        self.high_thresh = float(rules.get('hetero_src_high_threshold', 2.7))
        self.low_thresh = float(rules.get('hetero_dst_low_threshold', -0.8))

    def apply_heterophilic_rules(self, 
                                 W_current: np.ndarray, 
                                 X_src: np.ndarray, 
                                 X_dst: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        利用多維度聯集布林遮罩，找出任何維度發生極端落差的異質連線。
        """
        start_time = time.perf_counter()
        
        if not self.enabled or len(self.target_features) == 0:
            return W_current, {'elapsed_ms': 0.0, 'overwritten_edges': 0, 'overwrite_ratio': 0.0}

        # 預配置一個全為 False 的全域遮罩
        mask_hetero_total = np.zeros(len(W_current), dtype=bool)
        
        # 針對被選中的 Top K 特徵，逐一建立雙向異常遮罩並取聯集
        for feat_idx in self.target_features:
            src_feat = X_src[:, feat_idx]
            dst_feat = X_dst[:, feat_idx]
            
            # 雙向極端落差判定
            cond_A = (src_feat > self.high_thresh) & (dst_feat < self.low_thresh)
            cond_B = (src_feat < self.low_thresh) & (dst_feat > self.high_thresh)
            
            # 將當前特徵的異常邊界，聯集 (OR) 到全域遮罩中
            mask_hetero_total |= (cond_A | cond_B)
        
        # 執行 In-place 強制覆寫 (-1.0)
        W_updated = W_current.copy()
        W_updated[mask_hetero_total] = self.weight
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        overwritten_count = int(np.sum(mask_hetero_total))
        total_edges = len(W_current)
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'overwritten_edges': overwritten_count,
            'overwrite_ratio': overwritten_count / total_edges if total_edges > 0 else 0.0,
            'features_scanned': self.target_features
        }
        
        return W_updated, metrics
    
# utils/DS56_temperature_scaler.py
class WeightTemperatureScaler:
    """
    動態符號圖權重溫度縮放與防爆破校準器。
    引入溫度係數 (Temperature) 平滑或銳化連續權重，並具備保護專家絕對權重的機制。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('temperature_scaling', {})
        self.enabled = rules.get('enable_scaling', True)
        self.tau = float(rules.get('tau', 1.0))
        # 容差值：用來判定哪些權重是「專家強制覆寫」的絕對值
        self.absolute_tol = 1e-6 

    def calibrate_weights(self, W_current: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        執行向量化 Tanh 溫度縮放，並嚴格斷言數值邊界。
        """
        start_time = time.perf_counter()
        
        if not self.enabled:
            return W_current, {'elapsed_ms': 0.0, 'tau': self.tau}

        # 1. 建立隔離遮罩 (Isolation Masking)
        # 鎖定專家規則覆寫的邊界 (權重極度接近 1.0 或 -1.0)
        is_absolute_pos = np.abs(W_current - 1.0) < self.absolute_tol
        is_absolute_neg = np.abs(W_current - (-1.0)) < self.absolute_tol
        expert_mask = is_absolute_pos | is_absolute_neg
        
        # 鎖定需要被縮放的純數學連續權重
        math_mask = ~expert_mask
        
        # 2. 執行非線性溫度縮放 (僅針對數學權重)
        W_calibrated = W_current.copy()
        
        # 核心公式： W_final = tanh(W_base / tau)
        safe_tau = max(self.tau, 1e-8) # 防止除以零
        W_calibrated[math_mask] = np.tanh(W_current[math_mask] / safe_tau)
        
        # 3. 終極防爆破斷言 (Assertion Guardrail)
        # 這是保護後續 Laplacian 矩陣不出現 Inf/NaN 的最後一道物理防線
        assert np.all(W_calibrated >= -1.0) and np.all(W_calibrated <= 1.0), \
            "致命錯誤：溫度縮放後發現越界權重，Laplacian 矩陣面臨崩潰風險！"
        assert not np.any(np.isnan(W_calibrated)), "致命錯誤：權重中出現 NaN 雜訊！"
        assert not np.any(np.isinf(W_calibrated)), "致命錯誤：權重中出現 Inf 溢位！"
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'tau': self.tau,
            'expert_edges_preserved': int(np.sum(expert_mask)),
            'math_edges_scaled': int(np.sum(math_mask)),
            'calibrated_mean': float(np.mean(W_calibrated))
        }
        
        return W_calibrated.astype(np.float32), metrics

# utils/DS57_global_auditor.py
# 以 $\mathcal{O}(|E|)$ 的時間複雜度，精算整個 $W_{final}$ 的物理特徵
class SignedGraphAuditor:
    """
    全域符號圖體檢與分佈特徵萃取器 (Global Signed Graph Auditor)。
    負責在權重陣列寫入圖引擎前，執行最後的統計驗證與論文級別的數據產出。
    """
    def __init__(self, config: Dict[str, Any]):
        rules = config.get('global_audit', {})
        self.enabled = rules.get('enable_audit', True)
        self.tol = float(rules.get('expert_tolerance', 1e-6))

    def audit_final_weights(self, W_final: np.ndarray) -> Dict[str, Any]:
        """
        精算 W_final 的分佈特徵、動差與專家干預比例。
        """
        start_time = time.perf_counter()
        
        if not self.enabled:
            return {'elapsed_ms': 0.0}

        total_edges = len(W_final)
        if total_edges == 0:
            raise ValueError("嚴重錯誤：傳入的權重陣列為空！")

        # 1. 基礎符號分佈盤點 (Sign Distribution)
        pos_edges = int(np.sum(W_final > 0))
        neg_edges = int(np.sum(W_final < 0))
        zero_edges = int(np.sum(W_final == 0))

        # 2. 專家干預比例盤點 (Domain Expert Intervention)
        # 尋找極度接近 1.0 (同質共犯) 與 -1.0 (異質偽裝) 的邊界
        expert_pos = int(np.sum(np.abs(W_final - 1.0) < self.tol))
        expert_neg = int(np.sum(np.abs(W_final - (-1.0)) < self.tol))
        total_expert = expert_pos + expert_neg

        # 3. 統計動差與能量 (Statistical Moments & Energy)
        mean_val = float(np.mean(W_final))
        variance_val = float(np.var(W_final))
        
        # 絕對能量 (Absolute Energy)：衡量整個網路的「連繫強度」總和
        # 這對後續拉普拉斯矩陣的特徵值分佈有決定性影響
        total_energy = float(np.sum(np.abs(W_final)))

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metrics = {
            'elapsed_ms': elapsed_ms,
            'total_edges': total_edges,
            'distribution': {
                'positive': pos_edges,
                'negative': neg_edges,
                'zero': zero_edges
            },
            'expert_intervention': {
                'expert_positive': expert_pos,
                'expert_negative': expert_neg,
                'total_expert': total_expert,
                'intervention_ratio': total_expert / total_edges
            },
            'statistics': {
                'mean': mean_val,
                'variance': variance_val,
                'total_energy': total_energy,
                'avg_energy': total_energy / total_edges
            }
        }
        
        return metrics
    
# utils/DS58_csr_updater.py
class DynamicCSRUpdater:
    """
    動態 CSR 權重陣列原地熱更新引擎 (Dynamic CSR In-Place Updater)。
    利用 O(1) 的指標替換，將計算完畢的 Signed Weights 無縫縫合回 CSR 矩陣，
    避免重新建圖帶來的龐大記憶體開銷。
    """
    def __init__(self, config: Dict[str, Any]):
        # 讀取我們在 YAML 設定的底層型別 (通常為 float32 以節省記憶體)
        self.wt_dtype = getattr(np, config.get('matrix_construction', {}).get('dtype_weight', 'float32'))

    def update_inplace(self, csr_mat: sp.csr_matrix, W_final: np.ndarray) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """
        執行 O(1) 權重陣列原地替換。
        """
        start_time = time.perf_counter()
        
        # 1. 終極防呆斷言：確保權重長度與矩陣的非零元素數量 (NNZ) 絕對一致
        assert csr_mat.nnz == len(W_final), \
            f"嚴重對齊錯誤！矩陣 NNZ ({csr_mat.nnz}) 與 W_final 長度 ({len(W_final)}) 不符！"
            
        # 2. 強制型別轉換 (確保與底層 C 結構相容，並降低記憶體)
        W_ready = np.asarray(W_final, dtype=self.wt_dtype)
        
        # 3. The Magic of O(1): 指標原地替換
        # 這裡直接覆寫 SciPy Sparse 的底層 numpy array
        csr_mat.data = W_ready
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 4. 驗證是否成功注入負權重
        has_negative = bool(np.any(csr_mat.data < 0))
        
        metrics = {
            'elapsed_ms': elapsed_ms,
            'updated_nnz': csr_mat.nnz,
            'is_signed_graph': has_negative,
            'final_memory_mb': csr_mat.data.nbytes / (1024 ** 2)
        }
        
        return csr_mat, metrics