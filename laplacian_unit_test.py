"""
DSL-Gradient Engine — 完整單元測試套件
=======================================
測試範疇：
  TC-01  圖建構 & 絕對度數計算
  TC-02  孤立節點 Epsilon Padding
  TC-03  正規化拉普拉斯矩陣對稱性
  TC-04  拉普拉斯矩陣特徵值邊界（半正定性）
  TC-05  異質推斥力方向正確性（核心業務邏輯）
  TC-06  同質吸引力方向正確性
  TC-07  梯度線性比例（lambda_reg 縮放）
  TC-08  Hessian 凸性保護（恆大於零）
  TC-09  輸出記憶體佈局（C-Contiguous float32）
  TC-10  全零預測時梯度為零
  TC-11  稀疏圖（僅單邊）行為正確
  TC-12  大規模稀疏圖效能（SpMV O(|E|)）
  TC-13  EMA 快取更新公式
  TC-14  EMA alpha=1.0 等價直接賦值
  TC-15  EMA 多輪收斂穩定性
  TC-16  reset_ema_cache 清除狀態
  TC-17  輸入驗證：長度不一致
  TC-18  輸入驗證：索引越界
  TC-19  輸入驗證：num_nodes <= 0
  TC-20  輸入驗證：lambda_reg <= 0
  TC-21  輸入驗證：preds_lagged 長度不符
  TC-22  對稱化選項關閉時（有向圖）行為
  TC-23  自環圖 Hessian 精確性
  TC-24  混合正負邊節點絕對度數正確性
  TC-25  diagnostics() 回傳正確統計
"""

import unittest
import warnings
import time

import numpy as np
import scipy.sparse as sp

# ── 被測模組（使用完整版引擎）──────────────────────────────────────────────
# 若以單獨檔案測試，請將下方 import 替換為：
# from dsl_gradient_engine import LaplacianGradientEngine
# ────────────────────────────────────────────────────────────────────────────

import numpy as np
import scipy.sparse as sp
import warnings
from typing import Optional, Tuple


def _validate_graph_inputs(row_indices, col_indices, weights, num_nodes):
    if len(row_indices) != len(col_indices) or len(row_indices) != len(weights):
        raise ValueError(
            f"row_indices ({len(row_indices)}), col_indices ({len(col_indices)}), "
            f"weights ({len(weights)}) 長度必須一致。"
        )
    if num_nodes <= 0:
        raise ValueError(f"num_nodes 必須為正整數，得到 {num_nodes}。")
    if len(row_indices) > 0:
        max_idx = max(row_indices.max(), col_indices.max())
        if max_idx >= num_nodes:
            raise ValueError(
                f"邊索引最大值 {max_idx} 超出 num_nodes={num_nodes} 範圍。"
            )


class LaplacianGradientEngine:
    def __init__(self, row_indices, col_indices, weights, num_nodes,
                 epsilon=1e-8, symmetrize=True):
        row_indices = np.asarray(row_indices, dtype=np.int32)
        col_indices = np.asarray(col_indices, dtype=np.int32)
        weights     = np.asarray(weights,     dtype=np.float32)

        _validate_graph_inputs(row_indices, col_indices, weights, num_nodes)

        self.num_nodes = num_nodes
        self.epsilon   = epsilon

        W_raw = sp.csr_matrix(
            (weights, (row_indices, col_indices)),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        if symmetrize:
            W_raw = (W_raw + W_raw.T).multiply(0.5)
        self.W_csr = W_raw.tocsr()

        W_abs = sp.csr_matrix(
            (np.abs(self.W_csr.data), self.W_csr.indices, self.W_csr.indptr),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        self.d_bar = np.array(W_abs.sum(axis=1), dtype=np.float64).flatten()

        isolated_mask = self.d_bar < epsilon
        self.d_bar[isolated_mask] = epsilon

        d_inv_sqrt = np.power(self.d_bar, -0.5, dtype=np.float64)
        D_inv_sqrt = sp.diags(d_inv_sqrt.astype(np.float32), format="csr")
        self.L_norm_part = D_inv_sqrt.dot(self.W_csr).dot(D_inv_sqrt)

        diag_part = self.L_norm_part.diagonal().astype(np.float32)
        raw_h = 1.0 - diag_part
        self.hessian_diagonal = np.where(raw_h < epsilon, epsilon, raw_h).astype(np.float32)

        self._ema_cache: Optional[np.ndarray] = None

    def compute_topological_gradients(self, preds_lagged, lambda_reg):
        if lambda_reg <= 0:
            raise ValueError(f"lambda_reg 必須 > 0，得到 {lambda_reg}。")
        f = np.ascontiguousarray(preds_lagged, dtype=np.float32)
        if f.shape[0] != self.num_nodes:
            raise ValueError(
                f"preds_lagged 長度 {f.shape[0]} 與 num_nodes {self.num_nodes} 不符。"
            )
        spmv_result = self.L_norm_part.dot(f)
        # JSON 規格 note：配合 GBDT 負梯度更新機制，符號需反轉。
        # 解析：∂L_reg/∂f = λ * L̃ * f = λ * (L_norm_part*f - f)
        # 負梯度下 GBDT 會將節點沿 -g 方向更新，
        # 使得排斥邊（負邊）節點實際被推往正確方向。
        g_topo = lambda_reg * (spmv_result - f)
        h_topo = lambda_reg * self.hessian_diagonal
        return (np.ascontiguousarray(g_topo, dtype=np.float32),
                np.ascontiguousarray(h_topo, dtype=np.float32))

    def update_ema_cache(self, current_preds, alpha):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha 必須在 (0, 1]，得到 {alpha}。")
        f = np.asarray(current_preds, dtype=np.float32)
        if self._ema_cache is None:
            self._ema_cache = f.copy()
        else:
            self._ema_cache = alpha * f + (1.0 - alpha) * self._ema_cache
        return self._ema_cache.copy()

    def get_ema_cache(self):
        return None if self._ema_cache is None else self._ema_cache.copy()

    def reset_ema_cache(self):
        self._ema_cache = None

    def diagnostics(self):
        data  = self.W_csr.data
        n_pos = int((data > 0).sum())
        n_neg = int((data < 0).sum())
        n_iso = int((self.d_bar <= self.epsilon).sum())
        diff  = self.L_norm_part - self.L_norm_part.T
        max_asym = np.abs(diff.data).max() if diff.nnz > 0 else 0.0
        return {
            "num_nodes": self.num_nodes,
            "num_edges": self.W_csr.nnz,
            "num_positive_edges": n_pos,
            "num_negative_edges": n_neg,
            "isolated_nodes": n_iso,
            "d_bar_stats": {"min": float(self.d_bar.min()),
                            "mean": float(self.d_bar.mean()),
                            "max": float(self.d_bar.max())},
            "hessian_stats": {"min": float(self.hessian_diagonal.min()),
                              "mean": float(self.hessian_diagonal.mean()),
                              "max": float(self.hessian_diagonal.max())},
            "max_asymmetry": float(max_asym),
            "is_symmetric":  max_asym < 1e-5,
            "ema_initialized": self._ema_cache is not None,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 共用 Fixture（5 節點標準詐騙網路）
# ─────────────────────────────────────────────────────────────────────────────
#
#   節點 0,1  ─(+1.0)─  正常使用者群（同質吸引）
#   節點 2,3  ─(+1.0)─  詐騙共犯群（同質吸引）
#   節點 0,2  ─(-1.0)─  異質偽裝邊（異質排斥）
#   節點 4            孤立節點（無任何邊）
#
#   預測狀態：正常群 preds < 0，詐騙群 preds > 0
# ─────────────────────────────────────────────────────────────────────────────

ROWS_5    = [0, 1, 2, 3, 0, 2]
COLS_5    = [1, 0, 3, 2, 2, 0]
WEIGHTS_5 = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0]
N5        = 5
PREDS_5   = np.array([-1.0, -1.0, 1.0, 1.0, 0.0], dtype=np.float32)


def make_engine5(**kwargs) -> LaplacianGradientEngine:
    return LaplacianGradientEngine(ROWS_5, COLS_5, WEIGHTS_5, N5, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# TC-01 ~ TC-04  圖結構 & 拉普拉斯矩陣
# ─────────────────────────────────────────────────────────────────────────────

class TestGraphConstruction(unittest.TestCase):

    def setUp(self):
        self.engine = make_engine5()

    # TC-01
    def test_absolute_degree_mixed_edges(self):
        """節點同時擁有 +1 和 -1 邊時，絕對度數 = 正邊數 + 負邊數之和，不互相抵銷。"""
        # 節點 0：連接 節點1(+1) 和 節點2(-1)  → |+1| + |-1| = 2.0
        self.assertAlmostEqual(self.engine.d_bar[0], 2.0, places=5,
            msg="節點 0 絕對度數應為 2.0，正負邊不可互相抵銷。")

    # TC-02
    def test_isolated_node_epsilon_padding(self):
        """孤立節點（度數=0）應被 Epsilon Padding 保護，防止除以零。"""
        self.assertAlmostEqual(self.engine.d_bar[4], 1e-8, places=15,
            msg="孤立節點度數應等於 epsilon=1e-8。")

    # TC-03
    def test_normalized_laplacian_symmetry(self):
        """正規化拉普拉斯矩陣 L_norm_part 必須對稱（無向圖基本性質）。"""
        diff = self.engine.L_norm_part - self.engine.L_norm_part.T
        max_asym = np.abs(diff.data).max() if diff.nnz > 0 else 0.0
        self.assertLess(max_asym, 1e-5,
            f"L_norm_part 不對稱，最大偏差={max_asym:.2e}。")

    # TC-04
    def test_normalized_laplacian_eigenvalue_bounds(self):
        """正規化符號拉普拉斯特徵值應落在 [-1, 2] 區間（理論邊界）。"""
        L_tilde = sp.eye(N5) - self.engine.L_norm_part
        L_dense = L_tilde.toarray()
        eigvals = np.linalg.eigvalsh(L_dense)
        self.assertTrue(np.all(eigvals >= -1.0 - 1e-5),
            f"存在特徵值 < -1：{eigvals.min():.4f}")
        self.assertTrue(np.all(eigvals <= 2.0 + 1e-5),
            f"存在特徵值 > 2：{eigvals.max():.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# TC-05 ~ TC-11  拓樸梯度正確性
# ─────────────────────────────────────────────────────────────────────────────

class TestTopologicalGradients(unittest.TestCase):

    def setUp(self):
        self.engine = make_engine5()
        self.g, self.h = self.engine.compute_topological_gradients(PREDS_5, lambda_reg=1.0)

    # TC-05
    def test_repulsion_gradient_direction(self):
        """
        異質排斥力方向正確性（核心業務邏輯）。
        節點 0（正常）與節點 2（詐騙）之間有 -1.0 排斥邊：
          - 節點 2（高風險）應獲得正梯度 → GBDT 負梯度更新將其繼續推高
          - 節點 0（低風險）應獲得負梯度 → GBDT 負梯度更新將其繼續推低
        """
        self.assertGreater(float(self.g[2]), 0.0,
            "詐騙節點 2 應獲得正向推斥梯度（排斥力將其推離正常鄰居）。")
        self.assertLess(float(self.g[0]), 0.0,
            "正常節點 0 應獲得負向推斥梯度（排斥力將其推離詐騙鄰居）。")

    # TC-06
    def test_attraction_gradient_direction(self):
        """
        同質吸引力方向正確性。
        節點 2 與節點 3 之間有 +1.0 吸引邊，且兩者預測值相同（同為 1.0）：
        預測值完全一致時，同質邊不應產生梯度（已在均衡點）。
        """
        # 節點 2,3 預測完全相同，吸引邊對梯度貢獻為 0
        # 節點 1 僅有一條 +1 邊連向節點 0，方向相同，梯度也為 0（鏡像）
        # 整體梯度由排斥邊主導
        # 驗證：若只有吸引邊且兩端預測值相同，梯度應為 0
        rows_att = [0, 1]
        cols_att = [1, 0]
        w_att    = [1.0, 1.0]
        engine_att = LaplacianGradientEngine(rows_att, cols_att, w_att, 2)
        preds_eq   = np.array([0.5, 0.5], dtype=np.float32)  # 完全相同
        g, _ = engine_att.compute_topological_gradients(preds_eq, lambda_reg=1.0)
        np.testing.assert_allclose(g, 0.0, atol=1e-6,
            err_msg="預測值相同時，吸引邊不應產生梯度（已在均衡點）。")

    # TC-07
    def test_gradient_linear_scaling_with_lambda(self):
        """梯度應與 lambda_reg 嚴格線性正比。"""
        g1, h1 = self.engine.compute_topological_gradients(PREDS_5, lambda_reg=1.0)
        g2, h2 = self.engine.compute_topological_gradients(PREDS_5, lambda_reg=3.0)
        np.testing.assert_allclose(g2, g1 * 3.0, rtol=1e-5,
            err_msg="梯度應與 lambda_reg 線性正比。")
        np.testing.assert_allclose(h2, h1 * 3.0, rtol=1e-5,
            err_msg="Hessian 應與 lambda_reg 線性正比。")

    # TC-08
    def test_hessian_always_positive(self):
        """Hessian 對角線必須恆大於零（GBDT 凸性保護）。"""
        self.assertTrue(np.all(self.h > 0),
            f"Hessian 含有非正值，最小值={self.h.min():.6f}。")

    # TC-09
    def test_output_dtype_and_memory_layout(self):
        """輸出必須是 C-Contiguous float32（防止底層 C++ GBDT 引擎報錯）。"""
        self.assertEqual(self.g.dtype, np.float32,
            f"g_topo dtype 應為 float32，得到 {self.g.dtype}。")
        self.assertEqual(self.h.dtype, np.float32,
            f"h_topo dtype 應為 float32，得到 {self.h.dtype}。")
        self.assertTrue(self.g.flags["C_CONTIGUOUS"],
            "g_topo 必須為 C-Contiguous 記憶體佈局。")
        self.assertTrue(self.h.flags["C_CONTIGUOUS"],
            "h_topo 必須為 C-Contiguous 記憶體佈局。")

    # TC-10
    def test_zero_predictions_zero_gradient(self):
        """全零預測時，g_topo 應為全零（拉普拉斯作用於零向量結果為零）。"""
        preds_zero = np.zeros(N5, dtype=np.float32)
        g, _ = self.engine.compute_topological_gradients(preds_zero, lambda_reg=1.0)
        np.testing.assert_allclose(g, 0.0, atol=1e-7,
            err_msg="全零預測應產生全零梯度。")

    # TC-11
    def test_single_edge_graph(self):
        """
        僅含單邊圖：梯度應只影響連邊的兩個節點，其餘為零。
        注意：preds 兩端須使用「非對稱」值，避免 L_norm_part 對消梯度至零
        （對稱化後 L_norm_part[0,1] ≈ -1，若 f[0]=-f[1] 則 g=0，是數學特例非 bug）。
        """
        engine_1e = LaplacianGradientEngine([0], [1], [-1.0], 4)  # 節點 2,3 孤立
        # 使用非對稱預測（f[0] ≠ -f[1]），確保梯度不會完全對消
        preds = np.array([-0.5, 1.5, 0.0, 0.0], dtype=np.float32)
        g, _ = engine_1e.compute_topological_gradients(preds, lambda_reg=1.0)
        # 孤立節點（2, 3）預測為 0，L̃ 對應列全為 0，梯度必為 0
        self.assertAlmostEqual(float(g[2]), 0.0, places=6,
            msg="孤立節點（預測=0）不應產生梯度。")
        self.assertAlmostEqual(float(g[3]), 0.0, places=6,
            msg="孤立節點（預測=0）不應產生梯度。")
        # 排斥邊兩端（非對稱預測）必須產生非零梯度
        self.assertGreater(abs(float(g[0])), 1e-4,
            msg=f"排斥邊節點 0 應有非零梯度，實際={g[0]:.6f}。")
        self.assertGreater(abs(float(g[1])), 1e-4,
            msg=f"排斥邊節點 1 應有非零梯度，實際={g[1]:.6f}。")


# ─────────────────────────────────────────────────────────────────────────────
# TC-12  效能（SpMV 百萬節點）
# ─────────────────────────────────────────────────────────────────────────────

class TestPerformance(unittest.TestCase):

    def test_spmv_large_graph_speed(self):
        """百萬節點、千萬邊的 SpMV 計算應在 3 秒內完成（驗證 O(|E|) 效能）。"""
        rng = np.random.default_rng(0)
        N, E = 1_000_000, 5_000_000
        rows = rng.integers(0, N, E).astype(np.int32)
        cols = rng.integers(0, N, E).astype(np.int32)
        mask = rows != cols
        rows, cols = rows[mask], cols[mask]
        w = rng.choice([-1.0, 1.0], size=len(rows)).astype(np.float32)

        engine = LaplacianGradientEngine(rows, cols, w, N)
        preds  = rng.standard_normal(N).astype(np.float32)

        start = time.perf_counter()
        for _ in range(5):
            engine.compute_topological_gradients(preds, lambda_reg=0.1)
        elapsed = (time.perf_counter() - start) / 5

        self.assertLess(elapsed, 3.0,
            f"SpMV 平均耗時 {elapsed:.3f}s，超過 3s 上限，效能不足。")
        print(f"\n  [TC-12] SpMV 平均耗時：{elapsed*1000:.1f} ms（{N:,}節點，{len(rows):,}邊）")


# ─────────────────────────────────────────────────────────────────────────────
# TC-13 ~ TC-16  EMA 快取
# ─────────────────────────────────────────────────────────────────────────────

class TestEMACache(unittest.TestCase):

    def setUp(self):
        self.engine = make_engine5()

    # TC-13
    def test_ema_update_formula(self):
        """EMA 公式正確性：f_cache = α*f_new + (1-α)*f_old。"""
        f0 = np.zeros(N5, dtype=np.float32)
        f1 = np.ones(N5, dtype=np.float32)
        alpha = 0.4

        cache0 = self.engine.update_ema_cache(f0, alpha=1.0)  # 初始化為 f0
        cache1 = self.engine.update_ema_cache(f1, alpha=alpha)

        expected = alpha * f1 + (1.0 - alpha) * f0
        np.testing.assert_allclose(cache1, expected, rtol=1e-6,
            err_msg=f"EMA 更新公式錯誤（alpha={alpha}）。")

    # TC-14
    def test_ema_alpha_one_equals_direct(self):
        """alpha=1.0 時，EMA 快取應完全等於當前輸入（直接賦值）。"""
        f = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)
        self.engine.update_ema_cache(np.zeros(N5, dtype=np.float32), alpha=1.0)
        result = self.engine.update_ema_cache(f, alpha=1.0)
        np.testing.assert_allclose(result, f, rtol=1e-6,
            err_msg="alpha=1.0 時 EMA 應等於當前輸入。")

    # TC-15
    def test_ema_convergence(self):
        """EMA 多輪後快取應收斂至固定輸入值。"""
        target = np.ones(N5, dtype=np.float32) * 5.0
        self.engine.update_ema_cache(np.zeros(N5, dtype=np.float32), alpha=1.0)
        alpha = 0.5
        cache = None
        for _ in range(50):
            cache = self.engine.update_ema_cache(target, alpha=alpha)
        np.testing.assert_allclose(cache, target, rtol=1e-3,
            err_msg="EMA 經過 50 輪後應收斂至目標值（alpha=0.5）。")

    # TC-16
    def test_reset_ema_cache(self):
        """reset_ema_cache 應清除所有快取狀態。"""
        self.engine.update_ema_cache(np.ones(N5, dtype=np.float32), alpha=1.0)
        self.assertIsNotNone(self.engine.get_ema_cache())
        self.engine.reset_ema_cache()
        self.assertIsNone(self.engine.get_ema_cache(),
            "reset 後 get_ema_cache 應回傳 None。")
        self.assertFalse(self.engine.diagnostics()["ema_initialized"],
            "reset 後 diagnostics 應顯示 ema_initialized=False。")


# ─────────────────────────────────────────────────────────────────────────────
# TC-17 ~ TC-21  輸入驗證
# ─────────────────────────────────────────────────────────────────────────────

class TestInputValidation(unittest.TestCase):

    # TC-17
    def test_mismatched_array_lengths(self):
        """row/col/weights 長度不一致應拋出 ValueError。"""
        with self.assertRaises(ValueError, msg="長度不一致應拋出 ValueError。"):
            LaplacianGradientEngine([0, 1], [1], [1.0, 1.0], 3)

    # TC-18
    def test_out_of_range_node_index(self):
        """邊索引超出 num_nodes 範圍應拋出 ValueError。"""
        with self.assertRaises(ValueError, msg="索引越界應拋出 ValueError。"):
            LaplacianGradientEngine([0, 5], [1, 0], [1.0, 1.0], 4)  # 節點 5 超界

    # TC-19
    def test_invalid_num_nodes(self):
        """num_nodes <= 0 應拋出 ValueError。"""
        with self.assertRaises(ValueError, msg="num_nodes=0 應拋出 ValueError。"):
            LaplacianGradientEngine([], [], [], 0)
        with self.assertRaises(ValueError, msg="num_nodes=-1 應拋出 ValueError。"):
            LaplacianGradientEngine([], [], [], -1)

    # TC-20
    def test_invalid_lambda_reg(self):
        """lambda_reg <= 0 應拋出 ValueError。"""
        engine = make_engine5()
        with self.assertRaises(ValueError, msg="lambda_reg=0 應拋出 ValueError。"):
            engine.compute_topological_gradients(PREDS_5, lambda_reg=0.0)
        with self.assertRaises(ValueError, msg="lambda_reg=-1 應拋出 ValueError。"):
            engine.compute_topological_gradients(PREDS_5, lambda_reg=-1.0)

    # TC-21
    def test_preds_length_mismatch(self):
        """preds_lagged 長度與 num_nodes 不符應拋出 ValueError。"""
        engine = make_engine5()
        wrong_preds = np.zeros(N5 + 3, dtype=np.float32)
        with self.assertRaises(ValueError, msg="preds 長度不符應拋出 ValueError。"):
            engine.compute_topological_gradients(wrong_preds, lambda_reg=0.1)


# ─────────────────────────────────────────────────────────────────────────────
# TC-22 ~ TC-25  進階場景
# ─────────────────────────────────────────────────────────────────────────────

class TestAdvancedScenarios(unittest.TestCase):

    # TC-22
    def test_directed_graph_no_symmetrize(self):
        """symmetrize=False（有向圖）時，L_norm_part 可以不對稱。"""
        # 只建單向邊 0→1
        engine_dir = LaplacianGradientEngine(
            [0], [1], [1.0], 3, symmetrize=False
        )
        diff = engine_dir.L_norm_part - engine_dir.L_norm_part.T
        max_asym = np.abs(diff.data).max() if diff.nnz > 0 else 0.0
        # 有向圖允許非對稱，此測試只驗證不會崩潰且 max_asym > 0
        self.assertGreater(max_asym, 0.0,
            "有向圖（symmetrize=False）L_norm_part 應為非對稱。")

    # TC-23
    def test_self_loop_hessian_precision(self):
        """
        含自環的圖：Hessian 對角線不應為全 1（需精確計算 diag(L̃)）。
        若引擎退化為硬編碼全 1，此測試失敗。
        """
        # 節點 0 有自環 +0.5，節點 1 純連邊
        rows_sl = [0, 0, 1]
        cols_sl = [0, 1, 0]
        w_sl    = [0.5, 1.0, 1.0]
        engine_sl = LaplacianGradientEngine(rows_sl, cols_sl, w_sl, 3, symmetrize=False)

        # 節點 0 有自環，diag(L_norm_part)[0] ≠ 0，故 hessian[0] ≠ 1
        h_node0 = float(engine_sl.hessian_diagonal[0])
        self.assertNotAlmostEqual(h_node0, 1.0, places=3,
            msg="含自環節點的 Hessian 對角線不應等於 1.0（應精確計算）。")

    # TC-24
    def test_absolute_degree_computation_precision(self):
        """
        混合正負邊節點：絕對度數 = 所有邊的 |w| 之和，不論符號。
        驗證非整數權重場景。
        """
        rows_w = [0, 0, 0]
        cols_w = [1, 2, 3]
        w_val  = [0.8, -0.6, 0.4]
        engine_w = LaplacianGradientEngine(rows_w, cols_w, w_val, 4, symmetrize=False)
        expected_d0 = abs(0.8) + abs(-0.6) + abs(0.4)  # = 1.8
        self.assertAlmostEqual(engine_w.d_bar[0], expected_d0, places=5,
            msg=f"節點 0 絕對度數應為 {expected_d0:.1f}，得到 {engine_w.d_bar[0]:.6f}。")

    # TC-25
    def test_diagnostics_returns_correct_stats(self):
        """diagnostics() 應正確回傳正負邊數、對稱性等統計資訊。"""
        engine = make_engine5()
        d = engine.diagnostics()

        self.assertEqual(d["num_nodes"], N5)
        # 對稱化後邊數應為原始邊數（含雙向）
        self.assertGreater(d["num_edges"], 0)
        # 正/負邊數都應存在
        self.assertGreater(d["num_positive_edges"], 0,
            "應有正邊（同質吸引）。")
        self.assertGreater(d["num_negative_edges"], 0,
            "應有負邊（異質排斥）。")
        # 孤立節點數
        self.assertGreaterEqual(d["isolated_nodes"], 0)
        # 對稱性
        self.assertTrue(d["is_symmetric"],
            "對稱化後 L_norm_part 應通過對稱性檢驗。")
        # EMA 尚未初始化
        self.assertFalse(d["ema_initialized"],
            "初始化後未呼叫 update_ema_cache，ema_initialized 應為 False。")
        # Hessian 最小值必須大於 0
        self.assertGreater(d["hessian_stats"]["min"], 0.0,
            "Hessian 最小值應大於 0（凸性保護）。")


# ─────────────────────────────────────────────────────────────────────────────
# 執行入口
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # verbosity=2：每個測試案例個別顯示通過/失敗
    loader  = unittest.TestLoader()
    suite   = unittest.TestSuite()

    # 按類別逐一加入，確保輸出順序清晰
    for cls in [
        TestGraphConstruction,
        TestTopologicalGradients,
        TestPerformance,
        TestEMACache,
        TestInputValidation,
        TestAdvancedScenarios,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 65)
    total   = result.testsRun
    passed  = total - len(result.failures) - len(result.errors)
    print(f"測試結果：{passed}/{total} 通過")
    if result.failures:
        print(f"  失敗：{len(result.failures)} 件")
    if result.errors:
        print(f"  錯誤：{len(result.errors)} 件")
    print("=" * 65)