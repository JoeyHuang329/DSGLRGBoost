import numpy as np
import scipy.sparse as sp
import time
from typing import Dict, Any, Tuple
import tracemalloc

# utils/DS61_matrix_validator.py
class SignedMatrixValidator:
    """
    階段 6.1：符號權重矩陣 (W_final) 完整性校驗與提取器。
    作為進入拉普拉斯代數運算前的最後一道物理安全防線。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config.get('laplacian_generation', {})
        self.bounds = self.config.get('weight_bounds', [-1.0, 1.0])
        self.enable_strict_validation = self.config.get('enable_strict_validation', True)

    def validate_and_extract(self, csr_mat: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        提取 CSR 矩陣底層屬性，並執行強制斷言 (Assertion)。
        
        Returns:
            data, indices, indptr, metrics (效能量測與稽核結果)
        """
        start_time = time.perf_counter()

        # 1. 提取 CSR 的底層屬性 (Zero-copy view)
        data = csr_mat.data
        indices = csr_mat.indices
        indptr = csr_mat.indptr

        metrics = {
            'nnz': len(data),
            'min_val': float(data.min()) if len(data) > 0 else 0.0,
            'max_val': float(data.max()) if len(data) > 0 else 0.0,
            'has_nan': False,
            'has_inf': False,
            'passed_bounds': True
        }

        # 2. 執行物理安全斷言
        if self.enable_strict_validation and len(data) > 0:
            # (A) NaN / Inf 乾淨度檢驗
            has_nan = np.isnan(data).any()
            has_inf = np.isinf(data).any()
            metrics['has_nan'] = bool(has_nan)
            metrics['has_inf'] = bool(has_inf)
            
            assert not has_nan, "致命錯誤 (Stage 6.1)：權重矩陣中偵測到 NaN (Not a Number) 數值，代數運算將崩潰！"
            assert not has_inf, "致命錯誤 (Stage 6.1)：權重矩陣中偵測到 Inf (Infinity) 數值，代數運算將崩潰！"

            # (B) 絕對物理邊界檢驗 [-1.0, 1.0]
            out_of_bounds_max = data.max() > self.bounds[1]
            out_of_bounds_min = data.min() < self.bounds[0]
            
            if out_of_bounds_max or out_of_bounds_min:
                metrics['passed_bounds'] = False
                
            assert not out_of_bounds_max, f"致命錯誤 (Stage 6.1)：最大權重 ({data.max():.4f}) 超出合法上限 ({self.bounds[1]})！"
            assert not out_of_bounds_min, f"致命錯誤 (Stage 6.1)：最小權重 ({data.min():.4f}) 低於合法下限 ({self.bounds[0]})！"

        metrics['elapsed_ms'] = (time.perf_counter() - start_time) * 1000

        return data, indices, indptr, metrics
    
# utils/DS62_absolute_degree.py
class AbsoluteDegreeExtractor:
    """
    階段 6.2：絕對度數向量 (\bar{d}) 的極速萃取與防溢位處理器。
    解決符號圖正負權重抵銷的數學盲點，並針對孤立節點注入 epsilon 防止除以零。
    """
    def __init__(self, config: Dict[str, Any]):
        # 從 6.1 階段設定檔中讀取 epsilon，預設為 1e-8
        self.epsilon = float(config.get('laplacian_generation', {}).get('epsilon', 1e-8))

    def compute_absolute_degree(self, csr_mat: sp.csr_matrix) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        計算節點的絕對度數向量 \bar{d}。
        
        參數:
            csr_mat: 經過校驗的符號權重 CSR 矩陣
            
        回傳:
            d_bar: 長度為 N 的 1D 絕對度數陣列 (float32)
            metrics: 效能與稽核指標
        """
        start_time = time.perf_counter()
        
        # 1. 萃取絕對權重 (O(|E|) 複雜度)
        abs_weights = np.abs(csr_mat.data)
        
        # 2. 極速聚合：利用 SciPy 建立輕量級絕對值 CSR 視圖，並呼叫底層 C 引擎執行 Row-sum
        # 這樣可以完美避開 np.add.reduceat 在處理空行 (Empty Rows) 時的邊界問題
        abs_csr = sp.csr_matrix(
            (abs_weights, csr_mat.indices, csr_mat.indptr), 
            shape=csr_mat.shape
        )
        
        # 取得一維度數向量 (N,)
        d_bar = abs_csr.sum(axis=1).A1.astype(np.float32)
        
        # 3. 找出傳統度數與絕對度數發生「數學抵銷」的節點 (供稽核使用)
        # 傳統度數 (直接加總)
        traditional_degree = csr_mat.sum(axis=1).A1
        # 計算抵銷差距
        cancellation_diff = d_bar - np.abs(traditional_degree)
        severe_cancellation_nodes = int(np.sum(cancellation_diff > 0.5))
        
        # 4. 實作防溢位處理 (Anti-overflow)
        # 針對絕對度數為 0 的孤立節點，強制注入極小值 epsilon，避免後續 D^{-1/2} 發生除以零災難
        isolated_mask = (d_bar == 0)
        isolated_count = int(np.sum(isolated_mask))
        d_bar[isolated_mask] = self.epsilon
        
        # 終極防線斷言
        assert not np.any(d_bar == 0), "致命錯誤 (Stage 6.2)：防溢位處理失敗，仍存在度數為 0 的節點！"
        assert not np.any(np.isnan(d_bar)), "致命錯誤 (Stage 6.2)：絕對度數向量產生 NaN！"

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metrics = {
            'elapsed_ms': elapsed_ms,
            'total_nodes': len(d_bar),
            'isolated_nodes_fixed': isolated_count,
            'severe_cancellation_nodes': severe_cancellation_nodes,
            'max_absolute_degree': float(np.max(d_bar)),
            'mean_absolute_degree': float(np.mean(d_bar))
        }
        
        return d_bar, metrics
    
# utils/DS63_diagonal_matrix.py
class DiagonalMatrixBuilder:
    """
    階段 6.3：符號對角矩陣 (\bar{D}) 之稀疏建構器。
    將一維絕對度數向量映射為高維對角矩陣，並執行極致的記憶體壓縮。
    """
    def __init__(self, config: Dict[str, Any]):
        # 讀取系統設定的權重資料型態，確保與 W_final 一致 (通常為 float32)
        self.dtype = getattr(np, config.get('matrix_construction', {}).get('dtype_weight', 'float32'))

    def build_sparse_diagonal(self, d_bar: np.ndarray) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """
        將一維陣列轉換為 CSR 格式的稀疏對角矩陣。
        
        參數:
            d_bar: 長度為 N 的 1D 絕對度數陣列
            
        回傳:
            D_bar_mat: N x N 的 CSR 稀疏對角矩陣
            metrics: 記憶體與效能稽核指標
        """
        start_time = time.perf_counter()
        
        total_nodes = len(d_bar)
        
        # 1. 極速稀疏建構：利用 scipy.sparse.diags
        # offsets=0 代表放置於主對角線
        # format='csr' 強制直接生成 Compressed Sparse Row 格式，避免後續轉換開銷
        D_bar_mat = sp.diags(d_bar, offsets=0, format='csr', dtype=self.dtype)
        
        # 2. 記憶體足跡盤點 (Memory Footprint Profiling)
        # CSR 矩陣由三個一維 Numpy 陣列組成，我們精算其真實物理佔用
        data_bytes = D_bar_mat.data.nbytes
        indices_bytes = D_bar_mat.indices.nbytes
        indptr_bytes = D_bar_mat.indptr.nbytes
        total_memory_mb = (data_bytes + indices_bytes + indptr_bytes) / (1024 ** 2)
        
        # 計算理論稠密矩陣的記憶體大小 (僅供報告對比使用)
        dense_memory_tb = (total_nodes ** 2 * np.dtype(self.dtype).itemsize) / (1024 ** 4)
        
        # 3. 物理防護線斷言
        assert D_bar_mat.shape == (total_nodes, total_nodes), "致命錯誤：對角矩陣維度與節點數不匹配！"
        assert D_bar_mat.format == 'csr', "致命錯誤：矩陣未成功壓縮為 CSR 格式！"
        assert D_bar_mat.nnz == total_nodes, "致命錯誤：對角線非零元素數量異常！"

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        metrics = {
            'elapsed_ms': elapsed_ms,
            'shape': D_bar_mat.shape,
            'nnz': D_bar_mat.nnz,
            'memory_mb': float(total_memory_mb),
            'dense_memory_tb': float(dense_memory_tb)
        }
        
        return D_bar_mat, metrics
    
# utils/DS64_laplacian_generator.py
class SignedLaplacianGenerator:
    """
    階段 6.4：動態符號拉普拉斯矩陣 (\bar{L}) 核心衍生引擎。
    執行 \bar{L} = \bar{D} - W_{final} 的極速代數運算，並嚴密監控記憶體峰值 (Memory Spike)。
    """
    def __init__(self, config: Dict[str, Any]):
        # 未來若有進階的 Laplacian 設定可擴充於此
        self.config = config

    def compute_laplacian(self, D_bar_mat: sp.csr_matrix, W_final_mat: sp.csr_matrix) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """
        執行 CSR 矩陣相減。
        
        參數:
            D_bar_mat: 符號絕對度數矩陣 (CSR 格式)
            W_final_mat: 符號權重矩陣 (CSR 格式)
            
        回傳:
            L_bar_mat: 未正規化的符號拉普拉斯矩陣 (\bar{L})
            metrics: 效能與記憶體峰值稽核指標
        """
        # 啟動記憶體峰值追蹤
        tracemalloc.start()
        start_time = time.perf_counter()
        
        # 1. 核心數學運算：\bar{L} = \bar{D} - W_{final}
        # 由於兩者皆為 CSR 格式，Scipy 會呼叫底層 C 語言執行極速的稀疏矩陣減法
        L_bar_mat = D_bar_mat - W_final_mat
        
        # 停止計時與記憶體追蹤
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        # 2. 記憶體足跡盤點 (Memory Footprint)
        data_bytes = L_bar_mat.data.nbytes
        indices_bytes = L_bar_mat.indices.nbytes
        indptr_bytes = L_bar_mat.indptr.nbytes
        final_memory_mb = (data_bytes + indices_bytes + indptr_bytes) / (1024 ** 2)
        peak_memory_mb = peak_mem / (1024 ** 2)
        
        # 3. 物理防護線斷言
        assert L_bar_mat.shape == W_final_mat.shape, "致命錯誤：拉普拉斯矩陣維度異常！"
        assert L_bar_mat.format == 'csr', "致命錯誤：運算後矩陣丟失了 CSR 格式！"

        metrics = {
            'elapsed_ms': elapsed_ms,
            'shape': L_bar_mat.shape,
            'nnz': L_bar_mat.nnz,
            'final_memory_mb': float(final_memory_mb),
            'peak_memory_mb': float(peak_memory_mb)
        }
        
        return L_bar_mat, metrics
    
# utils/DS65_symmetric_normalizer.py
class SymmetricNormalizer:
    """
    階段 6.5：對稱正規化 (Symmetric Normalization) 引擎。
    執行 \tilde{L} = \bar{D}^{-1/2} \bar{L} \bar{D}^{-1/2}，確保梯度穩定性。
    具備 Moore-Penrose 偽反矩陣防護，徹底解決 Epsilon 導致的數值爆炸問題。
    """
    def __init__(self, config: Dict[str, Any]):
        self.dtype = getattr(np, config.get('matrix_construction', {}).get('dtype_weight', 'float32'))
        norm_config = config.get('degree_normalization', {})
        self.use_pseudoinverse = norm_config.get('use_pseudoinverse', True)
        
        # 設定一個極小閾值，過濾掉 6.2 階段注入的 epsilon (通常為 1e-8)
        self.zero_threshold = 1e-7

    def normalize(self, L_bar_mat: sp.csr_matrix, d_bar: np.ndarray):
        """
        [v2 修正版] 度數下限保護 (Degree Floor Guard)
        
        原版直接用 d_bar^{-1/2}，當 d_bar < 1 時會放大原始權重；
        新版對 d_bar 設下限 floor (預設 1.0)，保證 d^{-1/2} ≤ 1，
        從而 \tilde{L} 的非對角線值嚴格落在 [-|w|, +|w|] ⊆ [-1, 1] 區間。
        """
        import time
        start_time = time.perf_counter()

        # 從 config 讀取 floor，未設定預設 1.0
        # degree_floor = float(
        #     self.config if hasattr(self, 'config') else {}
        # ) if False else 1.0
        # ↑ 請在 __init__ 加：
        #     self.degree_floor = float(
        #         config.get('degree_normalization', {}).get('degree_floor', 1.0)
        #     )
        # degree_floor = self.degree_floor
        
        degree_floor = 1.0
        d_floored = np.maximum(d_bar, degree_floor).astype(self.dtype)
        d_inv_sqrt = np.zeros_like(d_bar, dtype=self.dtype)

        if self.use_pseudoinverse:
            valid_mask = d_bar > self.zero_threshold
            d_inv_sqrt[valid_mask] = np.power(d_floored[valid_mask], -0.5).astype(self.dtype)
        else:
            d_inv_sqrt = np.power(d_floored, -0.5).astype(self.dtype)

        D_inv_sqrt_mat = sp.diags(d_inv_sqrt, offsets=0, format='csr', dtype=self.dtype)
        L_tilde_mat = D_inv_sqrt_mat.dot(L_bar_mat).dot(D_inv_sqrt_mat)
        L_tilde_mat.eliminate_zeros()

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        diag = L_tilde_mat.diagonal()
        valid_nodes_mask = d_bar > self.zero_threshold
        floor_active = int(np.sum((d_bar < degree_floor) & valid_nodes_mask))

        metrics = {
            'elapsed_ms': elapsed_ms, 'shape': L_tilde_mat.shape, 'nnz': L_tilde_mat.nnz,
            'valid_nodes': int(np.sum(valid_nodes_mask)),
            'floor_active_nodes': floor_active,
            'diag_mean_valid': float(np.mean(diag[valid_nodes_mask])) if np.any(valid_nodes_mask) else 0.0,
            'diag_min': float(np.min(diag)), 'diag_max': float(np.max(diag)),
            'mat_min': float(L_tilde_mat.data.min()) if L_tilde_mat.nnz > 0 else 0.0,
            'mat_max': float(L_tilde_mat.data.max()) if L_tilde_mat.nnz > 0 else 0.0,
        }

        # ★ 注意：不再強制 diag_mean_valid ≈ 1.0
        #    因為 floor 機制會讓低度數節點的對角線 < 1（這是設計意圖）
        #    改為更弱的健康度斷言：對角線不可大於 1
        assert metrics['diag_max'] <= 1.0 + 1e-4, "對角線超過 1 — floor 邏輯失效"
        assert not np.any(np.isnan(L_tilde_mat.data)), "正規化過程產生 NaN"

        return L_tilde_mat, metrics
    
# utils/DS66_spmv_optimizer.py
class SpMVLayoutOptimizer:
    """
    階段 6.6：極致稀疏化壓縮與 SpMV 佈局優化器。
    執行物理邊界裁剪、結構零值剔除與記憶體索引排序，確保 XGBoost/LightGBM 底層運算效能與安全。
    """
    def __init__(self, config: Dict[str, Any]):
        opt_config = config.get('laplacian_generation', {}).get('spmv_optimization', {})
        self.enable_clipping = opt_config.get('enable_clipping', True)
        self.clip_bounds = opt_config.get('clip_bounds', [-1.0, 1.0])
        self.do_eliminate = opt_config.get('eliminate_zeros', True)
        self.do_sort = opt_config.get('sort_indices', True)

    def optimize(self, L_tilde_mat: sp.csr_matrix) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
        """
        對正規化後的拉普拉斯矩陣執行終極優化。
        """
        start_time = time.perf_counter()
        metrics = {}

        # 1. 物理邊界裁剪 (Physical Bounds Clipping)
        # 直接對底層 data 陣列操作 (O(|E|))，強制將過度放大的推拉力鎖死在 [-1.0, 1.0]
        if self.enable_clipping:
            L_tilde_mat.data = np.clip(L_tilde_mat.data, self.clip_bounds[0], self.clip_bounds[1])
            metrics['clipping_applied'] = True

        # 2. 剔除結構零值 (Eliminate Zeros)
        # 移除運算過程中可能產生的 0.0 (例如偽反矩陣導致的零化)，釋放記憶體
        before_nnz = L_tilde_mat.nnz
        if self.do_eliminate:
            L_tilde_mat.eliminate_zeros()
        metrics['zeros_eliminated'] = before_nnz - L_tilde_mat.nnz

        # 3. 強制索引排序 (Sort Indices)
        # 保證 Row 指標在記憶體中單調遞增，避免 CPU SpMV 運算時發生 Cache Miss
        if self.do_sort:
            L_tilde_mat.sort_indices()
            metrics['indices_sorted'] = True

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        # 精算最終記憶體佔用 (MB)
        data_mb = L_tilde_mat.data.nbytes / (1024**2)
        indices_mb = L_tilde_mat.indices.nbytes / (1024**2)
        indptr_mb = L_tilde_mat.indptr.nbytes / (1024**2)
        total_mem_mb = data_mb + indices_mb + indptr_mb

        metrics.update({
            'elapsed_ms': elapsed_ms,
            'final_nnz': L_tilde_mat.nnz,
            'final_memory_mb': float(total_mem_mb),
            'val_min': float(L_tilde_mat.data.min()) if L_tilde_mat.nnz > 0 else 0.0,
            'val_max': float(L_tilde_mat.data.max()) if L_tilde_mat.nnz > 0 else 0.0
        })

        return L_tilde_mat, metrics
    
# utils/DS67_laplacian_auditor.py
class LaplacianInterpretabilityAuditor:
    """
    階段 6.7：拉普拉斯矩陣微觀實證與頻譜邊界檢驗器。
    剖析特定節點的拉普拉斯 Row，驗證「影響力壓縮」與「反平滑 (Anti-smoothing) 張力」。
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def find_hub_node(self, L_tilde: sp.csr_matrix) -> int:
        """
        利用 CSR 矩陣的 indptr 陣列，動態找出當下時間快照中，
        擁有最多活躍連線 (非零元素最多) 的超級節點 ID。
        """
        # indptr 的差值即為每一 Row 的非零元素數量 (NNZ per row)
        nnz_per_row = np.diff(L_tilde.indptr)
        hub_node_id = int(np.argmax(nnz_per_row))
        return hub_node_id

    def audit_node(self, L_tilde: sp.csr_matrix, node_id: int) -> Dict[str, Any]:
        """
        提取並分析單一節點在拉普拉斯矩陣中的拓樸力學結構。
        """
        # 1. 提取指定節點的 Row
        row = L_tilde.getrow(node_id)
        
        # 2. 提取對角線元素 (自身慣性能量)
        # 注意：若因孤立節點被 eliminate_zeros 剔除，這裡仍能正確取得 0.0
        diag_val = L_tilde[node_id, node_id]

        # 3. 分離非對角線元素 (外部推拉力)
        off_diagonals = row.data[row.indices != node_id]

        # 4. 頻譜檢驗：Row Sum
        row_sum = row.sum()

        # 5. 力場解析
        repulsion_forces = off_diagonals[off_diagonals > 0]
        attraction_forces = off_diagonals[off_diagonals < 0]

        metrics = {
            'node_id': node_id,
            # 修正 Bug：直接使用 off_diagonals 的長度作為連線數，不受對角線是否被剔除的影響
            'degree_nnz': len(off_diagonals), 
            'diag_val': float(diag_val),
            'row_sum': float(row_sum),
            'max_attraction': float(attraction_forces.min()) if len(attraction_forces) > 0 else 0.0,
            'max_repulsion': float(repulsion_forces.max()) if len(repulsion_forces) > 0 else 0.0,
            'repulsion_edge_count': len(repulsion_forces),
            'attraction_edge_count': len(attraction_forces)
        }
        return metrics

    def find_heterophilic_disguise_node(self, L_tilde: sp.csr_matrix) -> int:
        """
        從全矩陣中尋找一個承受強烈「異質推斥力」的代表性詐騙節點。
        """
        coo = L_tilde.tocoo()
        mask = (coo.data > 0.1) & (coo.row != coo.col)
        hetero_rows = coo.row[mask]
        
        if len(hetero_rows) > 0:
            return int(hetero_rows[0])
        return -1