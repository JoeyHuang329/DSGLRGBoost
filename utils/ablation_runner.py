# utils/ablation_runner.py
#
# 異質性感知符號圖拉普拉斯正則化的對照實驗框架。
#
# 使用情境
# ─────────────────────────────────────────────────────────
#   from train_c2_v2 import (load_config, apply_v2_overrides, ...)
#   from utils.ablation_runner import LaplacianAblationRunner, AblationContext
#
#   # 1. 跑一次完整資料管線，建立共用 context
#   ctx = build_ablation_context(...)
#
#   # 2. 跑七組 ablation
#   runner = LaplacianAblationRunner(ctx, save_dir='runs/ablations')
#   df = runner.run_all()
#   print(df)
#
# 設計原則
# ─────────────────────────────────────────────────────────
#   每次 ablation 只改變 L_tilde（或 λ），其餘訓練/評估管線完全相同。
#   這隔離出該變因的貢獻，符合學術論文 ablation 的單因子可控原則。
# ─────────────────────────────────────────────────────────

import os
import time
import numpy as np
import scipy.sparse as sp
import pandas as pd
import xgboost as xgb
from dataclasses import dataclass
from typing import Dict, Any, Optional, List


# ══════════════════════════════════════════════════════════════════════════════
# Context：所有跨 ablation 共用的不變資產
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AblationContext:
    config:        Dict[str, Any]
    L_tilde_base:  sp.csr_matrix
    train_idx:     np.ndarray
    X_train_aug:   np.ndarray
    y_train:       np.ndarray
    X_val_aug:     np.ndarray
    y_val:         np.ndarray
    X_test_aug:    np.ndarray
    y_test:        np.ndarray
    X_global_aug:  np.ndarray
    total_nodes:   int


# ══════════════════════════════════════════════════════════════════════════════
# 七組 L_tilde 變換器（純函數，無副作用）
# ══════════════════════════════════════════════════════════════════════════════

class LaplacianMutator:
    """所有 L_tilde 變換邏輯集中於此，跨多個 ablation 復用。"""

    @staticmethod
    def _split_diag_off(L: sp.csr_matrix):
        """將 L 拆成 diag + off-diag 兩個 CSR。"""
        L_coo = L.tocoo()
        is_diag = (L_coo.row == L_coo.col)
        diag = sp.csr_matrix(
            (L_coo.data[is_diag], (L_coo.row[is_diag], L_coo.col[is_diag])),
            shape=L.shape, dtype=L.dtype
        )
        off = sp.csr_matrix(
            (L_coo.data[~is_diag], (L_coo.row[~is_diag], L_coo.col[~is_diag])),
            shape=L.shape, dtype=L.dtype
        )
        return diag, off

    @staticmethod
    def homophily_only(L: sp.csr_matrix) -> sp.csr_matrix:
        """
        只留同質吸引邊（\\bar{A}_ij > 0 → \\tilde{L}_ij < 0 的 off-diag 部分）。
        對角線完整保留（自身慣性不變）。
        """
        diag, off = LaplacianMutator._split_diag_off(L)
        coo = off.tocoo()
        mask = coo.data < 0   # off-diag < 0 對應 \bar{A}_ij > 0
        kept = sp.csr_matrix(
            (coo.data[mask], (coo.row[mask], coo.col[mask])),
            shape=L.shape, dtype=L.dtype
        )
        out = (diag + kept).tocsr()
        out.eliminate_zeros(); out.sort_indices()
        return out

    @staticmethod
    def heterophily_only(L: sp.csr_matrix) -> sp.csr_matrix:
        """只留異質排斥邊（\\bar{A}_ij < 0 → \\tilde{L}_ij > 0 的 off-diag 部分）。"""
        diag, off = LaplacianMutator._split_diag_off(L)
        coo = off.tocoo()
        mask = coo.data > 0
        kept = sp.csr_matrix(
            (coo.data[mask], (coo.row[mask], coo.col[mask])),
            shape=L.shape, dtype=L.dtype
        )
        out = (diag + kept).tocsr()
        out.eliminate_zeros(); out.sort_indices()
        return out

    @staticmethod
    def sign_shuffled(L: sp.csr_matrix, seed: int = 42) -> sp.csr_matrix:
        """隨機翻轉 off-diag 符號，保留絕對值與拓樸位置（破壞語意，保留結構）。"""
        rng = np.random.default_rng(seed)
        diag, off = LaplacianMutator._split_diag_off(L)
        coo = off.tocoo()
        new_signs = rng.choice([-1, 1], size=len(coo.data)).astype(L.dtype)
        new_data = np.abs(coo.data) * new_signs
        shuffled = sp.csr_matrix(
            (new_data, (coo.row, coo.col)),
            shape=L.shape, dtype=L.dtype
        )
        out = (diag + shuffled).tocsr()
        out.eliminate_zeros(); out.sort_indices()
        return out

    @staticmethod
    def node_permuted(L: sp.csr_matrix, seed: int = 42) -> sp.csr_matrix:
        """隨機重排節點 ID（O(NNZ)，不做矩陣乘法）。破壞「拓樸 ↔ 標籤」對應關係。"""
        rng = np.random.default_rng(seed)
        n = L.shape[0]
        perm = rng.permutation(n).astype(np.int64)
        coo = L.tocoo()
        return sp.csr_matrix(
            (coo.data.copy(), (perm[coo.row], perm[coo.col])),
            shape=L.shape, dtype=L.dtype
        )

    @staticmethod
    def identity_topo(L: sp.csr_matrix) -> sp.csr_matrix:
        """退化為 \\tilde{L}=I：拓樸懲罰 = (λ/2) ||f||²，等同 logits 的 L2。"""
        n = L.shape[0]
        return sp.eye(n, dtype=L.dtype, format='csr')


# ══════════════════════════════════════════════════════════════════════════════
# Runner
# ══════════════════════════════════════════════════════════════════════════════

class LaplacianAblationRunner:
    """
    模組化 ablation 執行器。每個 run 跑一次完整訓練 + 評估，
    彙總 CSV 報表存到 save_dir。
    """

    def __init__(self,
                 ctx: AblationContext,
                 save_dir: str = 'runs/ablations',
                 seed: int = 42):
        self.ctx = ctx
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.seed = seed
        self.results: List[Dict[str, Any]] = []

    # ─── 單次執行 ────────────────────────────────────────────────────────
    def _run_one(self,
                 name:            str,
                 L_tilde:         sp.csr_matrix,
                 lambda_override: Optional[float] = None) -> Dict[str, Any]:
        """
        跑一次訓練 + 評估。
        lambda_override=0.0 → 全程 λ=0（pure focal）
        lambda_override=None → 沿用 C2v2Tuning.LAMBDA_WARMUP['base_lambda']
        """
        from train_c2_v2 import train_c2_v2, C2v2Tuning
        from utils.metrics_extended import ExtendedMetricsEvaluator

        print("\n" + "█" * 78)
        print(f"█ ABLATION: {name}")
        print(f"█   L_tilde NNZ : {L_tilde.nnz:,}")
        print(f"█   L_tilde range: "
              f"[{L_tilde.data.min():.4f}, {L_tilde.data.max():.4f}]"
              if L_tilde.nnz > 0 else "█   L_tilde 空")
        print(f"█   λ override  : {lambda_override}")
        print("█" * 78)

        # 暫存 / 還原 λ
        original_lambda = C2v2Tuning.LAMBDA_WARMUP['base_lambda']
        if lambda_override is not None:
            C2v2Tuning.LAMBDA_WARMUP['base_lambda'] = float(lambda_override)

        t0 = time.perf_counter()
        try:
            ctx = self.ctx
            bst, _ = train_c2_v2(
                config       = ctx.config,
                X_train_aug  = ctx.X_train_aug, y_train = ctx.y_train,
                X_val_aug    = ctx.X_val_aug,   y_val   = ctx.y_val,
                X_global_aug = ctx.X_global_aug,
                train_idx    = ctx.train_idx,
                L_tilde      = L_tilde,
                total_nodes  = ctx.total_nodes,
            )
            best_n = bst.best_iteration + 1

            d_val  = xgb.DMatrix(ctx.X_val_aug)
            d_test = xgb.DMatrix(ctx.X_test_aug)
            val_logits  = bst.predict(d_val,  iteration_range=(0, best_n), output_margin=True)
            test_logits = bst.predict(d_test, iteration_range=(0, best_n), output_margin=True)
            val_prob    = 1.0 / (1.0 + np.exp(-val_logits))
            test_prob   = 1.0 / (1.0 + np.exp(-test_logits))

            ev = ExtendedMetricsEvaluator(seed=self.seed)
            ext = ev.evaluate(ctx.y_val, val_prob, ctx.y_test, test_prob)
            ev.print_report(ext, header=f"Ablation [{name}] Metrics")

            row = {
                'ablation':        name,
                'best_round':      best_n,
                'lambda_used':     C2v2Tuning.LAMBDA_WARMUP['base_lambda'],
                'L_tilde_nnz':     L_tilde.nnz,
                'threshold':       ext['threshold_value'],
                'val_AP':          ext['val']['AP'],
                'val_ROC_AUC':     ext['val']['ROC_AUC'],
                'val_F1':          ext['val']['F1'],
                'val_F1_lo':       ext['val']['F1_95CI_lo'],
                'val_F1_hi':       ext['val']['F1_95CI_hi'],
                'val_Precision':   ext['val']['Precision'],
                'val_Recall':      ext['val']['Recall'],
                'val_Recall@1%':   ext['val'].get('Recall@1%', 0.0),
                'val_Recall@5%':   ext['val'].get('Recall@5%', 0.0),
                'test_AP':         ext['test']['AP'],
                'test_ROC_AUC':    ext['test']['ROC_AUC'],
                'test_F1':         ext['test']['F1'],
                'test_F1_lo':      ext['test']['F1_95CI_lo'],
                'test_F1_hi':      ext['test']['F1_95CI_hi'],
                'test_Precision':  ext['test']['Precision'],
                'test_Recall':     ext['test']['Recall'],
                'test_Recall@1%':  ext['test'].get('Recall@1%', 0.0),
                'test_Recall@5%':  ext['test'].get('Recall@5%', 0.0),
                'wall_seconds':    round(time.perf_counter() - t0, 2),
            }
            self.results.append(row)
            return row

        finally:
            C2v2Tuning.LAMBDA_WARMUP['base_lambda'] = original_lambda

    # ─── 七組 ablation ───────────────────────────────────────────────────
    def run_all(self) -> pd.DataFrame:
        L_base = self.ctx.L_tilde_base
        M = LaplacianMutator

        runs = [
            ('A0_pure_focal',       L_base,                            0.0),
            ('A1_default',          L_base,                            None),
            ('A2_homophily_only',   M.homophily_only(L_base),          None),
            ('A3_heterophily_only', M.heterophily_only(L_base),        None),
            ('A4_sign_shuffled',    M.sign_shuffled(L_base, self.seed),None),
            ('A5_node_permuted',    M.node_permuted(L_base, self.seed),None),
            ('A6_identity_topo',    M.identity_topo(L_base),           None),
        ]

        for name, L_t, l_override in runs:
            self._run_one(name, L_t, l_override)

        df = pd.DataFrame(self.results)
        out_csv  = os.path.join(self.save_dir, 'ablation_results.csv')
        out_html = os.path.join(self.save_dir, 'ablation_results.html')
        df.to_csv(out_csv, index=False)
        df.to_html(out_html, index=False, float_format='%.4f')

        print("\n" + "▓" * 78)
        print("▓ ABLATION SUMMARY")
        print("▓" * 78)
        # 簡報摘要：只顯示關鍵欄位
        cols = ['ablation', 'best_round', 'val_AP', 'val_F1',
                'test_AP', 'test_F1', 'test_Recall@1%']
        print(df[cols].to_string(index=False))
        print(f"\n  ✓ 完整結果已存至 {out_csv}")
        print(f"  ✓ HTML 報表已存至 {out_html}")
        return df

    # ─── 自定義單一 ablation（用於微調 / debug） ───────────────────────
    def run_custom(self,
                   name: str,
                   L_tilde: sp.csr_matrix,
                   lambda_override: Optional[float] = None) -> Dict[str, Any]:
        return self._run_one(name, L_tilde, lambda_override)
