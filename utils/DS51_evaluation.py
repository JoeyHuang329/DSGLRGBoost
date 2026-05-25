"""
DS51_evaluation.py — 完整評估指標與 LightGBM feval
====================================================
提供：
  - pr_auc_eval(preds, train_data) -> LightGBM 自定義 metric
  - evaluate_full(name, y_true, y_score, ...) -> 完整報表 dict
"""

import numpy as np
from typing import Optional, Dict, Any
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
)


def pr_auc_eval(preds: np.ndarray, train_data) -> tuple:
    """
    LightGBM feval：自定義 PR-AUC，配合 fobj 使用。

    Returns
    -------
    (eval_name, eval_result, is_higher_better)
    """
    labels = train_data.get_label()
    proba  = 1.0 / (1.0 + np.exp(-preds))
    score  = average_precision_score(labels, proba)
    return 'pr_auc', score, True


def evaluate_full(
    name: str,
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: Optional[float] = None,
    n_bootstrap: int = 200,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    完整評估報表（仿 ablation table 格式）。

    Parameters
    ----------
    name        : 報表標題（'train' / 'val' / 'test'）
    y_true      : 真實標籤
    y_score     : 預測機率（已 sigmoid）
    threshold   : 若 None，自動找 F1 最佳 threshold；否則用指定值
    n_bootstrap : F1 95% CI 的 bootstrap 重抽次數
    verbose     : 是否印報表

    Returns
    -------
    dict（完整 metric 集合）
    """
    y_true  = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)

    # ── 1) Threshold-free metrics ────────────────────────────────
    ap     = average_precision_score(y_true, y_score)
    rocauc = roc_auc_score(y_true, y_score)

    # ── 2) Recall@K% ─────────────────────────────────────────────
    def recall_at_top_pct(k: float) -> float:
        thr = np.percentile(y_score, 100 - k)
        return recall_score(y_true, (y_score >= thr).astype(int), zero_division=0)

    rec_at_1 = recall_at_top_pct(1)
    rec_at_5 = recall_at_top_pct(5)

    # ── 3) Threshold 選擇 ─────────────────────────────────────────
    if threshold is None:
        prec, rec, thr_arr = precision_recall_curve(y_true, y_score)
        f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        best_idx = np.argmax(f1s[:-1])
        threshold = float(thr_arr[best_idx])

    pred = (y_score >= threshold).astype(int)
    p_pt = precision_score(y_true, pred, zero_division=0)
    r_pt = recall_score(y_true, pred, zero_division=0)
    f_pt = f1_score(y_true, pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    # ── 4) F1 95% CI (bootstrap) ──────────────────────────────────
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_f1 = np.empty(n_bootstrap, dtype=np.float32)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        boot_f1[i] = f1_score(y_true[idx], pred[idx], zero_division=0)
    f1_lo, f1_hi = np.percentile(boot_f1, [2.5, 97.5])

    metrics = {
        'name': name,
        'AP': ap, 'ROC_AUC': rocauc,
        'Precision': p_pt, 'Recall': r_pt,
        'Recall@1%': rec_at_1, 'Recall@5%': rec_at_5,
        'F1_point': f_pt, 'F1_CI95_lo': float(f1_lo), 'F1_CI95_hi': float(f1_hi),
        'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
        'threshold': float(threshold),
    }

    if verbose:
        print(f"\n  ┌─ {name.upper():^10s} ─────────────────────────────────────")
        print(f"  │ AP / AUCPR  : {ap:.4f}        ROC_AUC    : {rocauc:.4f}")
        print(f"  │ Precision   : {p_pt:.4f}        Recall     : {r_pt:.4f}")
        print(f"  │ Recall@1%   : {rec_at_1:.4f}        Recall@5%  : {rec_at_5:.4f}")
        print(f"  │ F1 (point)  : {f_pt:.4f}        F1 95% CI  : [{f1_lo:.4f}, {f1_hi:.4f}]")
        print(f"  │ TP={tp:6d}    FP={fp:6d}    FN={fn:5d}    TN={tn:7d}")
        print(f"  │ threshold   : {threshold:.6f}")
        print(f"  └─────────────────────────────────────────────────────────")

    return metrics


def sigmoid(raw: np.ndarray) -> np.ndarray:
    """logit → 機率，供使用 fobj 後的 predict() 結果轉換用。"""
    return 1.0 / (1.0 + np.exp(-raw))
