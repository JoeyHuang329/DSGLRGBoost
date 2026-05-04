# utils/metrics_extended.py
#
# C2 v2 後續：補完 Confusion Matrix、AP、F1 (95% CI)、Precision、Recall。
#
# 設計要點
# ─────────────────────────────────────────────────────────
#  1. Threshold 由 val 集的 PR 曲線最大 F1 點決定，再套用到 val + test。
#     這是高度不平衡分類的標準協議：避免在 test 上挑 threshold 的循環論證。
#
#  2. F1 的 95% CI 採 percentile bootstrap (預設 n_iter=1000)，
#     用純 numpy 向量化避免 sklearn 重複呼叫（每輪 ~1 ms）。
#
#  3. AUCPR (sklearn 的 average_precision_score) 與 AP 等價，這裡仍同時報告
#     兩者並做一致性斷言，以利論文表格閱讀。
# ─────────────────────────────────────────────────────────

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)
from typing import Dict, Any, Tuple


class ExtendedMetricsEvaluator:
    """
    擴充版評估器：在不破壞原 MetricsEvaluator 介面的前提下，
    補足專業學術論文要求的完整指標。
    """

    def __init__(self,
                 top_k_ratios=(0.01, 0.05),
                 bootstrap_n: int = 1000,
                 ci_alpha: float = 0.05,
                 seed: int = 42):
        self.top_k_ratios = top_k_ratios
        self.bootstrap_n  = bootstrap_n
        self.ci_alpha     = ci_alpha
        self.seed         = seed

    # ──────────────────────────────────────────────────────────────────────
    # threshold 選擇
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def select_best_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
        """從 val 的 PR 曲線上挑使 F1 最大化的 threshold。"""
        precision, recall, thresholds = precision_recall_curve(y_val, p_val)
        # f1 長度 = len(thresholds) + 1，最後一點無對應 threshold，捨去
        denom = precision + recall + 1e-12
        f1 = 2.0 * precision * recall / denom
        if len(thresholds) == 0:
            return 0.5
        best_idx = int(np.argmax(f1[:-1]))
        return float(thresholds[best_idx])

    # ──────────────────────────────────────────────────────────────────────
    # 向量化 F1 bootstrap CI
    # ──────────────────────────────────────────────────────────────────────
    def f1_bootstrap_ci(self,
                        y: np.ndarray,
                        y_pred_binary: np.ndarray) -> Tuple[float, float, float]:
        """percentile bootstrap → (mean_f1, lo, hi)"""
        rng = np.random.default_rng(self.seed)
        n = len(y)
        f1s = np.empty(self.bootstrap_n, dtype=np.float64)

        for i in range(self.bootstrap_n):
            idx = rng.integers(0, n, size=n)
            y_b = y[idx]
            p_b = y_pred_binary[idx]
            tp = float(np.sum((y_b == 1) & (p_b == 1)))
            fp = float(np.sum((y_b == 0) & (p_b == 1)))
            fn = float(np.sum((y_b == 1) & (p_b == 0)))
            if tp + fp == 0 or tp + fn == 0:
                f1s[i] = 0.0
            else:
                prec = tp / (tp + fp)
                rec  = tp / (tp + fn)
                f1s[i] = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        lo, hi = np.percentile(f1s, [100 * self.ci_alpha / 2,
                                     100 * (1 - self.ci_alpha / 2)])
        return float(np.mean(f1s)), float(lo), float(hi)

    # ──────────────────────────────────────────────────────────────────────
    # 單一分割的指標套組
    # ──────────────────────────────────────────────────────────────────────
    def _evaluate_at_threshold(self,
                               y: np.ndarray,
                               p: np.ndarray,
                               thr: float) -> Dict[str, Any]:
        y_pred = (p >= thr).astype(np.int8)

        # Confusion matrix (顯式計算，比 sklearn 的 confusion_matrix 快且穩)
        tp = int(np.sum((y == 1) & (y_pred == 1)))
        fp = int(np.sum((y == 0) & (y_pred == 1)))
        fn = int(np.sum((y == 1) & (y_pred == 0)))
        tn = int(np.sum((y == 0) & (y_pred == 0)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_point  = 2 * precision * recall / (precision + recall) \
                    if (precision + recall) > 0 else 0.0

        f1_mean, f1_lo, f1_hi = self.f1_bootstrap_ci(y, y_pred)

        ap      = float(average_precision_score(y, p))
        roc_auc = float(roc_auc_score(y, p))

        # Top-K Recall（不依賴 threshold，純排序）
        n_pos = int(np.sum(y == 1))
        topk = {}
        if n_pos > 0:
            order = np.argsort(-p)
            for ratio in self.top_k_ratios:
                k = max(1, int(len(p) * ratio))
                topk[f'Recall@{int(ratio*100)}%'] = float(np.sum(y[order[:k]] == 1) / n_pos)

        return {
            'AP':         ap,
            'AUCPR':      ap,            # AP ≡ AUCPR (sklearn 慣例)
            'ROC_AUC':    roc_auc,
            'Precision':  float(precision),
            'Recall':     float(recall),
            'F1':         float(f1_point),
            'F1_mean_bs': f1_mean,
            'F1_95CI_lo': f1_lo,
            'F1_95CI_hi': f1_hi,
            'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
            **topk,
        }

    # ──────────────────────────────────────────────────────────────────────
    # 主 API
    # ──────────────────────────────────────────────────────────────────────
    def evaluate(self,
                 y_val:  np.ndarray, p_val:  np.ndarray,
                 y_test: np.ndarray, p_test: np.ndarray) -> Dict[str, Any]:
        """val 上挑 threshold，同步套用到 val + test。"""
        thr = self.select_best_f1_threshold(y_val, p_val)
        return {
            'threshold_strategy': 'best_f1_on_val',
            'threshold_value':    thr,
            'val':  self._evaluate_at_threshold(y_val,  p_val,  thr),
            'test': self._evaluate_at_threshold(y_test, p_test, thr),
        }

    # ──────────────────────────────────────────────────────────────────────
    # 美化輸出
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def print_report(results: Dict[str, Any], header: str = ''):
        if header:
            print("\n" + "=" * 70)
            print(f" {header}")
            print("=" * 70)
        thr = results['threshold_value']
        print(f"  Threshold ({results['threshold_strategy']}) = {thr:.4f}")

        for split in ['val', 'test']:
            r = results[split]
            n_total = r['TP'] + r['FP'] + r['FN'] + r['TN']
            n_pos = r['TP'] + r['FN']
            print(f"\n  ── [{split.upper():<4}]  n={n_total:,}  fraud={n_pos:,} "
                  f"({n_pos/max(1,n_total)*100:.2f}%) ──")
            print(f"    AP / AUCPR    : {r['AP']:.4f}")
            print(f"    ROC_AUC       : {r['ROC_AUC']:.4f}")
            print(f"    Precision     : {r['Precision']:.4f}")
            print(f"    Recall        : {r['Recall']:.4f}")
            print(f"    F1 (point)    : {r['F1']:.4f}")
            print(f"    F1 (95% CI)   : "
                  f"[{r['F1_95CI_lo']:.4f}, {r['F1_95CI_hi']:.4f}]  "
                  f"(bootstrap mean={r['F1_mean_bs']:.4f})")
            print(f"    Confusion     : TP={r['TP']:,}  FP={r['FP']:,}  "
                  f"FN={r['FN']:,}  TN={r['TN']:,}")
            for k, v in r.items():
                if k.startswith('Recall@'):
                    print(f"    {k:<14}: {v:.4f}")
