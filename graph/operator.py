"""
graph/operator.py
=================
Phase 2 —— Signed Graph Laplacian（方法文件 §IV-B）。

    W  ->  d_bar (絕對度數)  ->  L_bar = D_bar - W  ->  L_tilde = S L_bar S

本層沒有任何可學習參數。它的全部內容是四個決定，每一個都有一個具體的失敗模式在背後：

1. **絕對值先於求和**（Eq. 6）。若取有號和 d^trad = sum_u W_vu，一個接了五條 +0.8
   與五條 -0.8 的節點會得到 d = 0 —— 而那正是最該被拓撲先驗仲裁的爭議節點。
   後果有二且彼此獨立：對角項消失使 Theorem 1 的能量分解失效；
   對稱正規化需要 d^{-1/2} 而它發散。取絕對值後 d_v = 0 當且僅當節點完全沒有邊，
   奇異點從稠密且依賴數值的集合，移到孤立且結構可辨識的一點。

2. **偽逆而非 epsilon 加法**（Eq. 9 下分支）。加 epsilon = 1e-8 會讓孤立節點的
   佔位值產生 10^4 量級的虛假放大；偽逆直接把整行整列歸零，等價於把該節點自圖上摘除。

3. **度數地板**（Eq. 9 上分支）。校準後 |W_uv| <= 1 且典型量值約 0.52，
   因此只有一兩條邊的節點 d_v < 1，正規化會**放大**而非衰減，且沿邊相乘複合。
   早期無地板的版本觀察到正規化輸出達到 [-217.46, 22.08]，當時的處理是放寬下游裁剪
   —— 治標。地板保證 0 <= s_v <= 1，而 §IV-B.4 的逐元素界與 Theorem 2 的譜界
   都由這一個事實推出。它不是數值衛生，是有理論後果的建模決定。

4. **L_bar 以顯式 COO 組裝而非 sp.diags(d) - W**。scipy 的稀疏加法會剪除顯式零，
   使孤立節點的對角項與零權重邊在建構當下就消失，nnz 不再可預期；
   顯式組裝則保證 nnz = N + nnz(W) - self_loops，compaction 前後的差值才有診斷意義。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from .config import LaplacianConfig
from .constants import (
    DEGREE_MODE_ROW,
    DEGREE_MODE_SYMMETRIC_D,
    DEGREE_MODE_SYMMETRIZE_W,
)


# ==========================================================================
@dataclass
class SignedLaplacian:
    L_tilde: sp.csr_matrix
    L_bar: sp.csr_matrix
    W: sp.csr_matrix              # 可能已對稱化，取決於 degree_mode
    d_bar: np.ndarray             # 絕對度數
    s: np.ndarray                 # 正規化乘子，0 <= s_v <= 1
    kappa: np.ndarray             # 取消質量 d_bar - |d^trad|
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ==========================================================================
class SignedLaplacianOperator:

    def __init__(self, config: LaplacianConfig) -> None:
        config.validate()
        self.cfg = config

    # ------------------------------------------------------------------
    def build(self, W: sp.csr_matrix) -> SignedLaplacian:
        cfg = self.cfg
        n = W.shape[0]
        diag: Dict[str, Any] = {"degree_mode": cfg.degree_mode}

        W = W.copy()
        W.sort_indices()

        # ---- 對稱化決定（§IV-B.2 / §IV-B.5）：顯式，不隱式發生 ----
        if cfg.degree_mode == DEGREE_MODE_SYMMETRIZE_W:
            before = float(np.abs(W.data).sum(dtype=np.float64))
            W = ((W + W.T) * 0.5).tocsr()
            W.sort_indices()
            after = float(np.abs(W.data).sum(dtype=np.float64))
            diag["symmetrization"] = {
                "applied": True,
                "E_tot_before": before,
                "E_tot_after": after,
                "note": ("對稱化會改變 |W| 的總和，因此 sum_v d_bar_v = E_tot 的恆等式"
                         "不再對照 §IV-A 報告的 E_tot。這是預期行為，不是錯誤。"),
            }
        else:
            diag["symmetrization"] = {"applied": False}

        # ---- 絕對度數（Eq. 6） ----
        d_bar, d_trad = self._absolute_degree(W, cfg.degree_mode)
        kappa = d_bar - np.abs(d_trad)          # Eq. 7，三角不等式保證非負
        kappa = np.maximum(kappa, 0.0)

        # ---- 正規化乘子（Eq. 9） ----
        s = self._normalizer(d_bar)

        # ---- L_bar = D_bar - W，顯式組裝 ----
        L_bar, n_self_loops = self._assemble_L_bar(W, d_bar)
        nnz_after_construction = int(L_bar.nnz)

        # ---- L_tilde = S L_bar S：只動 data，結構不變 ----
        L_tilde = L_bar.copy()
        rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(L_tilde.indptr))
        L_tilde.data = (L_tilde.data * s[rows] * s[L_tilde.indices]).astype(np.float32)

        # ---- 殘留裁剪：§IV-B.4 證明理論上恆不觸發，故觸發本身就是診斷 ----
        n_clipped = int(np.sum(np.abs(L_tilde.data) > cfg.clip_bound))
        if n_clipped:
            np.clip(L_tilde.data, -cfg.clip_bound, cfg.clip_bound, out=L_tilde.data)
        diag["residual_clipping"] = {
            "bound": cfg.clip_bound,
            "entries_clipped": n_clipped,
            "note": ("§IV-B.4 證明地板生效時每個元素都落在 [-1,+1]，"
                     "因此此裁剪應恆為 0。若不為 0，代表浮點誤差已累積到"
                     "足以威脅 Theorem 2 的半正定性，必須追查而非放寬界限。"),
        }

        # ---- Compaction ----
        if cfg.eliminate_zeros:
            L_tilde.eliminate_zeros()
        if cfg.sort_indices:
            L_tilde.sort_indices()
        diag["compaction"] = {
            "nnz_after_construction": nnz_after_construction,
            "nnz_after_compaction": int(L_tilde.nnz),
            "eliminated": nnz_after_construction - int(L_tilde.nnz),
            "self_loops_in_W": n_self_loops,
            "identity_check_nnz": {
                "expected": n + int(W.nnz) - n_self_loops,
                "observed": nnz_after_construction,
                "match": (n + int(W.nnz) - n_self_loops) == nnz_after_construction,
            },
        }

        op = SignedLaplacian(L_tilde=L_tilde, L_bar=L_bar, W=W,
                             d_bar=d_bar, s=s, kappa=kappa, diagnostics=diag)
        op.diagnostics.update(self._diagnose(op, d_trad))
        return op

    # ------------------------------------------------------------------
    @staticmethod
    def _absolute_degree(W: sp.csr_matrix, mode: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Eq. (6)。以「共享 indices / indptr、只替換 data」的絕對值視圖做編譯後的列和，
        Theta(N + nnz)。這個寫法同時避開了 segmented reduction 在空行上的界外例外
        —— 在這個規模下空行非常多。
        """
        absW = sp.csr_matrix((np.abs(W.data), W.indices, W.indptr), shape=W.shape)
        d_row = np.asarray(absW.sum(axis=1)).ravel().astype(np.float64)
        d_trad = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)

        if mode == DEGREE_MODE_SYMMETRIC_D:
            # d_v = 1/2 sum_u (|W_vu| + |W_uv|)。§IV-B.5 指出這是最高槓桿的補救：
            # 它讓「被指名卻從不指名別人」的受害者樞紐重新進入力場，
            # 且仍然滿足 sum_v d_bar_v = E_tot。
            d_col = np.asarray(absW.sum(axis=0)).ravel().astype(np.float64)
            d_bar = 0.5 * (d_row + d_col)
            d_trad = 0.5 * (d_trad + np.asarray(W.sum(axis=0)).ravel().astype(np.float64))
        else:
            d_bar = d_row
        return d_bar, d_trad

    def _normalizer(self, d_bar: np.ndarray) -> np.ndarray:
        """Eq. (9)：偽逆分支 + 度數地板分支。"""
        cfg = self.cfg
        s = np.zeros_like(d_bar, dtype=np.float64)
        valid = d_bar > cfg.true_zero_eps
        s[valid] = np.power(np.maximum(d_bar[valid], cfg.degree_floor), -0.5)
        s = s.astype(np.float32)
        if s.size and (s.max() > 1.0 + 1e-6 or s.min() < 0.0):
            raise AssertionError(
                f"Eq.(10) 違反：s 落在 [{s.min()}, {s.max()}]，不在 [0,1]。"
                f"度數地板未生效，Theorem 2 的譜界與 §IV-B.4 的逐元素界都將失效。")
        return s

    @staticmethod
    def _assemble_L_bar(W: sp.csr_matrix, d_bar: np.ndarray) -> Tuple[sp.csr_matrix, int]:
        """
        以顯式 COO 組裝 L_bar = D_bar - W，保留顯式零。

        直接寫 sp.diags(d_bar) - W 會讓 scipy 剪除結果中的零：孤立節點的對角項
        （d_bar = 0）與零權重邊都會在建構當下消失，使 compaction 的 nnz 差值
        失去診斷意義。此處以 COO 組裝並讓重複座標相加（只有自環會重合），
        因此 nnz = N + nnz(W) - self_loops，是可預期的。
        """
        n = W.shape[0]
        rows_w = np.repeat(np.arange(n, dtype=np.int32), np.diff(W.indptr))
        cols_w = W.indices
        n_self_loops = int(np.sum(rows_w == cols_w))

        r = np.concatenate([np.arange(n, dtype=np.int32), rows_w])
        c = np.concatenate([np.arange(n, dtype=np.int32), cols_w])
        v = np.concatenate([d_bar.astype(np.float32), -W.data.astype(np.float32)])

        L = sp.coo_matrix((v, (r, c)), shape=(n, n)).tocsr()
        L.sort_indices()
        return L, n_self_loops

    # ------------------------------------------------------------------
    def _diagnose(self, op: SignedLaplacian, d_trad: np.ndarray) -> Dict[str, Any]:
        cfg = self.cfg
        W, L_bar, L_tilde = op.W, op.L_bar, op.L_tilde
        d_bar, s, kappa = op.d_bar, op.s, op.kappa
        n = W.shape[0]
        out: Dict[str, Any] = {}

        # ---- 跡恆等式：sum_v d_bar_v = E_tot = tr(L_bar) ----
        e_tot = float(np.abs(W.data).sum(dtype=np.float64))
        sum_d = float(d_bar.sum())
        out["trace_identity"] = {
            "E_tot": e_tot,
            "sum_absolute_degree": sum_d,
            "absolute_error": abs(sum_d - e_tot),
            "match": bool(abs(sum_d - e_tot) <= 1e-3 * max(e_tot, 1.0)),
            "note": ("tr(L_bar) = sum_v d_bar_v = E_tot（無自環時），"
                     "因此 E_tot 固定了 L_bar 的特徵值總和 —— "
                     "拓撲力場總強度的物理量度。"),
        }

        # ---- 平均絕對度數（Eq. 8） ----
        valid = d_bar > cfg.true_zero_eps
        n_valid = int(valid.sum())
        out["degree"] = {
            "mean_absolute_degree_over_all_nodes": sum_d / max(n, 1),
            "nodes_with_positive_degree": n_valid,
            "nodes_with_zero_degree": n - n_valid,
            "fraction_outside_force_field": (n - n_valid) / max(n, 1),
            "max_absolute_degree": float(d_bar.max()) if n else 0.0,
            "nodes_below_degree_floor": int(np.sum(valid & (d_bar < cfg.degree_floor))),
            "note": ("d_bar_v = 0 的節點被偽逆整行整列歸零，完全不受拓撲力場作用。"
                     "在 row 模式下這包含『被很多人指名卻從不指名別人』的受害者樞紐 —— "
                     "§IV-B.5 明言其排除不是捨入效應。"),
        }

        # ---- 對角恆等式：L_tilde_vv = s_v^2 (d_bar_v - W_vv)；無自環時 = min(d_bar_v, 1) ----
        diag_vals = L_tilde.diagonal()
        w_diag = W.diagonal().astype(np.float64)
        expected_general = (s.astype(np.float64) ** 2) * (d_bar - w_diag)
        diag_err = float(np.max(np.abs(diag_vals - expected_general))) if n else 0.0

        expected_min_form = np.minimum(d_bar, cfg.degree_floor)
        expected_min_form[~valid] = 0.0
        min_form_err = float(np.max(np.abs(diag_vals - expected_min_form))) if n else 0.0
        n_self_loops_diag = int(np.sum(w_diag != 0))

        out["diagonal_identity"] = {
            "max_abs_error_vs_general_form": diag_err,
            "match": bool(diag_err <= 1e-4),
            "general_form": "L_tilde_vv = s_v^2 (d_bar_v - W_vv)",
            "self_loops_present": n_self_loops_diag,
            "max_abs_error_vs_min(d_bar,1)": min_form_err,
            "matches_min_d_form": bool(min_form_err <= 1e-4),
            "diagonal_mean_over_valid_nodes": (float(diag_vals[valid].mean())
                                               if n_valid else None),
            "diagonal_max": float(diag_vals.max()) if n else None,
            "note": ("對角均值不接近 1 並非異常，也**不是**專家覆寫把權重堆到對角線上；"
                     "無自環時對角恆等於 min(d_bar_v, 1)，偏低的真正原因是"
                     "度數地板作用在 d_bar_v < 1 的長尾上。"
                     "邊代表『指名另一個人』，因此自環在該資料集上應為零；"
                     "self_loops_present > 0 代表資料或建構有異，需追查。"),
        }
        if not out["diagonal_identity"]["match"]:
            raise AssertionError(
                f"對角恆等式違反（誤差 {diag_err}）：L_tilde_vv 必須等於 s_v^2 (d_bar_v - W_vv)。")

        # ---- 逐元素界：|L_tilde_uv| <= |W_uv| <= 1 ----
        lt_rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(L_tilde.indptr))
        off_mask = lt_rows != L_tilde.indices
        off_vals = L_tilde.data[off_mask]
        out["entrywise_bound"] = {
            "max_abs_offdiagonal": float(np.abs(off_vals).max()) if off_vals.size else 0.0,
            "within_unit_interval": bool(off_vals.size == 0
                                         or np.abs(off_vals).max() <= 1.0 + 1e-5),
        }

        # ---- 列和恆等式（Eq. 14） ----
        # Eq.(14) 的乾淨形式 (L_bar 1)_v = 2 * sum_{u: W_vu<0} |W_vu| 有一個未言明的前提：
        # d_bar_v 必須就是 |W| 的列和。degree_mode='symmetric_degree' 打破了這個前提
        # （對角用對稱度數、非對角用非對稱的 W），此時列和變成
        #     d_bar_v - sum_u W_vu = 1/2 sum_u(|W_vu| + |W_uv|) - sum_u W_vu，
        # 它仍然是一個合法的診斷，但不再等於「負邊質量的兩倍」，
        # 連帶使 unsigned 對照組的列和也不再恆為零。
        # 因此這裡把「建構是否正確」與「Eq.(14) 是否成立」拆成兩件事分別回報。
        row_sum = np.asarray(L_bar.sum(axis=1), dtype=np.float64).ravel()
        w_row_sum = np.asarray(W.sum(axis=1), dtype=np.float64).ravel()
        construction_expected = d_bar - w_row_sum
        # float32 的 L_bar 在高度數節點上累加會有 O(eps * d_bar) 的誤差，
        # 固定的 1e-6 絕對容差會把它誤判為「列和不為零」——
        # Elliptic 的 unsigned 對照組曾因此報出 46 個假陽性。容差隨絕對度數縮放。
        tol = np.maximum(1e-4, 1e-5 * np.maximum(d_bar, 1.0))
        constr_err = (float(np.max(np.abs(row_sum - construction_expected) / tol))
                      if n else 0.0)

        neg_mass = self._negative_mass(W)
        eq14_expected = 2.0 * neg_mass
        eq14_err = float(np.max(np.abs(row_sum - eq14_expected) / tol)) if n else 0.0
        eq14_holds = bool(eq14_err <= 1.0)
        n_nonzero_rowsum = int(np.sum(np.abs(row_sum) > tol))

        out["row_sum_identity"] = {
            "construction_check": {
                "expected": "(L_bar 1)_v = d_bar_v - sum_u W_vu",
                "max_error_in_tolerance_units": constr_err,
                "match": bool(constr_err <= 1.0),
            },
            "eq14_clean_form": {
                "expected": "(L_bar 1)_v = 2 * sum_{u: W_vu<0} |W_vu|",
                "precondition": "d_bar_v 必須等於 |W| 的列和（degree_mode=row，或 W 已對稱化）",
                "max_error_in_tolerance_units": eq14_err,
                "holds": eq14_holds,
            },
            "tolerance_rule": "max(1e-4, 1e-5 * max(d_bar_v, 1))",
            "match": bool(constr_err <= 1.0),
            "rows_with_nonvanishing_sum": n_nonzero_rowsum,
            "one_is_in_kernel": bool(n_nonzero_rowsum == 0),
            "note": ("列和不為零使 1 不在 L_bar 的核空間中。"
                     "『常數會被 Laplacian 消滅，所以中心點的選擇無關緊要』這個"
                     "在無號圖上成立的論證，在有號圖上嚴格無效 —— "
                     "中心常數 mu 必須被明確決定（§IV-D.5）。"),
        }
        if not out["row_sum_identity"]["construction_check"]["match"]:
            raise AssertionError(
                f"L_bar 組裝錯誤：列和與 d_bar - rowsum(W) 不符"
                f"（誤差 {constr_err:.3g} 個容差單位）。")
        if eq14_holds and int(np.sum(W.data < 0)) > 0 and n_nonzero_rowsum == 0:
            raise AssertionError(
                "存在負邊但所有列和皆為零：Eq.(14) 不可能同時成立，運算子組裝有誤。")

        # ---- 取消質量（Eq. 7）：signed 機制是否真的存在於資料中 ----
        n_contested = int(np.sum(kappa > 0.5))
        out["cancellation_mass"] = {
            "nodes_with_kappa_gt_0.5": n_contested,
            "nodes_with_kappa_gt_0": int(np.sum(kappa > 1e-9)),
            "max_kappa": float(kappa.max()) if n else 0.0,
            "mean_kappa_over_valid": float(kappa[valid].mean()) if n_valid else None,
            "signed_mechanism_is_active": bool(n_contested > 0),
            "note": ("kappa_v = 0 刻畫『鄰域眾口一詞』的節點。若 |{v: kappa_v > 0.5}| 近乎為零，"
                     "符號機制形同惰性，建構會退化為無號情形，"
                     "signed / unsigned 的 ablation 將毫無資訊量 —— "
                     "因此這是做任何效果宣稱**之前**必須先確認的事。"),
        }

        # ---- V_valid 上界（§IV-B.5 稱之為本建構中最具資訊量的診斷） ----
        dm = out["diagonal_identity"]["diagonal_mean_over_valid_nodes"]
        if dm:
            bound = e_tot / dm
            out["coverage_bound"] = {
                "diagonal_mean": dm,
                "E_tot": e_tot,
                "V_valid_upper_bound": bound,
                "observed_V_valid": n_valid,
                "fraction_of_nodes_outside_force_field": (n - n_valid) / max(n, 1),
                "derivation": "diag_mean * V_valid = sum_valid min(d_bar,1) <= sum_v d_bar_v = E_tot",
                "note": ("這個上界同時解釋了可達增益為何受有效覆蓋率封頂，"
                         "並指出最高槓桿的補救：把度數改為對稱定義 "
                         "d_v = 1/2 sum_u(|W_vu| + |W_uv|)（degree_mode=symmetric_degree）。"),
            }

        # ---- 最高度數節點的力分解（Eq. 13）：節點級稽核軌跡 ----
        out["profiled_node"] = self._profile_node(L_tilde, d_bar)

        # ---- 譜界 spec(L_tilde) ⊆ [0, 2]（Theorem 2） ----
        if cfg.power_iterations > 0 and L_tilde.nnz:
            sb = self._spectral_check(L_tilde, cfg.power_iterations)
            out["spectral_bound"] = sb
            if not sb["within_bound"]:
                sb["diagnosis"] = (
                    "Theorem 2 的證明前提是 W 對稱。degree_mode='row' 在有向圖上"
                    "使 L_tilde 明顯非對稱，其對稱部分的最大特徵值可以超過 2 —— "
                    "實測 DGraph-Fin 為 7.13、Elliptic 為 5.29。"
                    "後果不只是一個界不成立：spec ⊆ [0,2] 正是 §IV-E.3 得以"
                    "『一次校準 lambda_base、不必逐資料集重調』的唯一根據，"
                    "界失守之後拓撲項與監督項的相對量級就不再受控。"
                    "改用 degree_mode='symmetric_degree' 或 'symmetrize_w' 即可恢復。")
                if cfg.spectral_bound_action == "error":
                    raise AssertionError(
                        f"譜界違反：lambda_max = "
                        f"{sb['estimated_lambda_max_of_symmetric_part']:.4f} > 2。"
                        + sb["diagnosis"])
                print(f"      [警告] 譜界違反："
                      f"lambda_max = {sb['estimated_lambda_max_of_symmetric_part']:.4f} > 2")

        # ---- 有向性造成的斜對稱部分（§IV-B.5 第一項後果） ----
        out["skew_symmetry"] = self._skew_diagnostics(L_tilde)
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _negative_mass(W: sp.csr_matrix) -> np.ndarray:
        neg = np.where(W.data < 0, -W.data, 0.0).astype(np.float64)
        M = sp.csr_matrix((neg, W.indices, W.indptr), shape=W.shape)
        return np.asarray(M.sum(axis=1)).ravel()

    @staticmethod
    def _profile_node(L_tilde: sp.csr_matrix, d_bar: np.ndarray) -> Dict[str, Any]:
        """
        Eq. (13) 的三力分解。W_vu > 0 <=> L_tilde_vu < 0，故：
        對角 = 自我慣性，正的非對角 = 排斥，負的非對角 = 吸引。
        """
        if L_tilde.nnz == 0 or d_bar.size == 0:
            return {"status": "N/A"}
        v = int(np.argmax(d_bar))
        start, end = L_tilde.indptr[v], L_tilde.indptr[v + 1]
        cols = L_tilde.indices[start:end]
        vals = L_tilde.data[start:end]
        off = cols != v
        attract = vals[off & (vals < 0)]
        repel = vals[off & (vals > 0)]
        return {
            "node_id": v,
            "absolute_degree": float(d_bar[v]),
            "diagonal_self_inertia": float(vals[cols == v][0]) if np.any(cols == v) else 0.0,
            "attractive_edges": int(attract.size),
            "strongest_attraction": float(attract.min()) if attract.size else None,
            "repulsive_edges": int(repel.size),
            "strongest_repulsion": float(repel.max()) if repel.size else None,
            "row_sum": float(vals.sum()),
            "note": ("這條紀錄同時是模型的可解釋性介面：對任何被標記的帳戶，"
                     "都能列舉哪些鄰居把它的分數推上去、哪些拉下來，以及各自的量值。"),
        }

    @staticmethod
    def _spectral_check(L: sp.csr_matrix, iters: int) -> Dict[str, Any]:
        """
        以冪次迭代估計對稱部分的最大特徵值。Theorem 2 給出 spec(L_tilde) ⊆ [0,2]，
        且該界是 dimension-free —— 全部內容只是逐邊成立的
        2(z_u^2 + z_v^2) - (z_u - sigma z_v)^2 = (z_u + sigma z_v)^2 >= 0。
        這正是拓撲力場的量級可以「一次校準、不必逐資料集重調」的根據。
        """
        n = L.shape[0]
        rng = np.random.default_rng(0)
        x = rng.standard_normal(n).astype(np.float64)
        x /= np.linalg.norm(x)
        Lt = L.T.tocsr()
        lam = 0.0
        for _ in range(iters):
            y = 0.5 * (L @ x + Lt @ x)      # 對稱部分
            nrm = float(np.linalg.norm(y))
            if nrm == 0:
                break
            x = y / nrm
            lam = nrm
        # Rayleigh 商，確保是特徵值而非僅是範數
        rq = float(x @ (0.5 * (L @ x + Lt @ x)))
        return {
            "estimated_lambda_max_of_symmetric_part": lam,
            "rayleigh_quotient": rq,
            "theorem2_bound": 2.0,
            "within_bound": bool(lam <= 2.0 + 1e-3),
            "iterations": iters,
            "note": "界為 dimension-free：不涉及 N、邊數或度數分佈。",
        }

    @staticmethod
    def _skew_diagnostics(L: sp.csr_matrix) -> Dict[str, Any]:
        """
        §IV-B.5 第一項後果：對一般矩陣 grad(1/2 f^T A f) = 1/2 (A + A^T) f，
        而實作計算的是 A f。差額是斜對稱部分，它滿足 f^T A_skew f = 0，
        因此**不貢獻能量卻貢獻梯度** —— 在 logit 空間中是一個旋轉分量，
        會擾動下降方向而不改變對稱能量，使任何嚴格單調下降的保證失效。
        """
        skew = (L - L.T) * 0.5
        skew = skew.tocsr()
        skew.eliminate_zeros()
        # Gershgorin：斜對稱部分的譜範數以最大絕對列和為界
        if skew.nnz:
            row_abs = np.asarray(abs(skew).sum(axis=1)).ravel()
            gersh = float(row_abs.max())
        else:
            gersh = 0.0
        return {
            "is_symmetric": bool(skew.nnz == 0),
            "skew_nnz": int(skew.nnz),
            "max_abs_skew_entry": float(np.abs(skew.data).max()) if skew.nnz else 0.0,
            "gershgorin_bound_on_skew_spectral_norm": gersh,
            "consequence": ("斜對稱部分不貢獻能量卻貢獻梯度，"
                            "破壞嚴格單調下降的保證。三個機制在實務上吸收其影響："
                            "拓撲梯度裁剪、暖啟動排程（力場在模型穩定後才注入）、"
                            "以及使拓撲項相對監督項為一階小量的 lambda_base = 0.05。"),
        }


# ==========================================================================
def verify_energy_decomposition(W: sp.csr_matrix, L_bar: sp.csr_matrix,
                                f: np.ndarray) -> Dict[str, Any]:
    """
    Theorem 1 的數值驗證：

        f^T L_bar f = 1/2 sum_{u,v} |W_uv| (f_u - sgn(W_uv) f_v)^2

    正邊給出吸引項 (f_u - f_v)^2，負邊給出排斥項 (f_u + f_v)^2。
    恆等式僅在 W 對稱時嚴格成立（Theorem 1 的前提），因此非對稱輸入下
    回傳的差額本身就是 §IV-B.5 所述對稱性假設的代價之量化。
    """
    f = np.asarray(f, dtype=np.float64)
    lhs = float(f @ (L_bar @ f))
    coo = W.tocoo()
    w = coo.data.astype(np.float64)
    sgn = np.sign(w)
    rhs = float(0.5 * np.sum(np.abs(w) * (f[coo.row] - sgn * f[coo.col]) ** 2))
    denom = max(abs(lhs), abs(rhs), 1.0)
    return {
        "quadratic_form": lhs,
        "energy_decomposition": rhs,
        "absolute_error": abs(lhs - rhs),
        "relative_error": abs(lhs - rhs) / denom,
        "match": bool(abs(lhs - rhs) / denom < 1e-6),
        "note": "僅在 W 對稱時嚴格成立；非對稱輸入下的差額即對稱性假設的代價。",
    }


def build_unsigned_control(W: sp.csr_matrix, config: LaplacianConfig) -> SignedLaplacian:
    """
    w/o signs 對照組：以 |W| 重建同一個運算子。

    這必須是**一行**介入。若需要改動其他任何地方，代表分層沒做對 ——
    而該 arm 是全篇最重要的單一結果（它是唯一比完全不用圖更差的配置，
    證明符號語義是 Laplacian 的前提而非增強）。
    """
    absW = sp.csr_matrix((np.abs(W.data), W.indices.copy(), W.indptr.copy()), shape=W.shape)
    return SignedLaplacianOperator(config).build(absW)
