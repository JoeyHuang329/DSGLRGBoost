"""
model/metrics.py
================
評估指標（方法文件 §V-A "Evaluation Metrics"）。

    AP (AUCPR)、ROC-AUC、Precision、Recall、Recall@1%、Recall@5%、F1-binary

刻意不用 sklearn
----------------
不是為了避免相依，是為了讓 **Recall@k% 的定義寫死在原始碼裡**。
這個定義有兩種讀法，會給出不同的數字：

    (i)  取分數最高的 k% **節點**
    (ii) 警示預算為固定張數，k% 只是換算基準

初步實驗的警示數（19,474 = 測試集的 12.3%）與 Recall@5% 同時出現，
只有讀法 (i) 能同時對得上。**本專案一律採 (i)**：

    Recall@k% = |{v : y_v = 1 且 rank(v) <= ceil(k% * N_eval)}| / |{v : y_v = 1}|

其中 rank 由分數遞減排序，N_eval 是**該次評估的節點數**（不是全圖節點數）。
平手時取穩定排序，使結果可重現。

任何要與本專案比較的 baseline，都必須用這裡的函式計算指標，
否則 Table III 的欄位不可比。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

#: Recall@k% 的 k 值，寫死在此以免各處各自指定
DEFAULT_RECALL_K_PERCENTS: tuple = (1.0, 5.0)
RECALL_AT_K_DEFINITION = (
    "Recall@k% = 取分數前 ceil(k% * N_eval) 個節點所涵蓋的真陽性比例；"
    "N_eval 為該次評估的節點數，平手以穩定排序處理。")


# --------------------------------------------------------------------------
def _validate(y: np.ndarray, s: np.ndarray) -> tuple:
    y = np.asarray(y).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    if y.shape[0] != s.shape[0]:
        raise ValueError(f"標籤 {y.shape[0]} 與分數 {s.shape[0]} 長度不符。")
    if not np.all(np.isfinite(s)):
        raise ValueError(f"分數含 {int(np.sum(~np.isfinite(s)))} 個非有限值。")
    uniq = np.unique(y)
    if not np.all(np.isin(uniq, (0, 1))):
        raise ValueError(f"評估只接受二元標籤 {{0,1}}，收到 {uniq.tolist()}。")
    return y.astype(np.int8), s


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """以秩和公式計算，對平手取平均秩（等價於梯形法 AUC）。"""
    y, s = _validate(y, s)
    n_pos = int(y.sum())
    n_neg = y.shape[0] - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    ranks = np.empty(s.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, s.shape[0] + 1, dtype=np.float64)
    # 平手取平均秩
    sorted_s = s[order]
    i = 0
    while i < sorted_s.shape[0]:
        j = i
        while j + 1 < sorted_s.shape[0] and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """
    AP = Σ_k (R_k − R_{k−1}) · P_k，即 precision-recall 曲線下的階梯面積。

    這是 sklearn `average_precision_score` 的定義（非內插），
    在極度不平衡的資料上比梯形內插保守，也是文獻慣例。
    """
    y, s = _validate(y, s)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    k = np.arange(1, y.shape[0] + 1, dtype=np.float64)
    precision = tp / k
    return float(np.sum(precision * y_sorted) / n_pos)


def recall_at_k_percent(y: np.ndarray, s: np.ndarray, k_percent: float) -> Dict[str, Any]:
    """讀法 (i)：取分數前 ceil(k% × N_eval) 個節點。"""
    y, s = _validate(y, s)
    n = y.shape[0]
    n_pos = int(y.sum())
    budget = int(np.ceil(k_percent / 100.0 * n))
    budget = max(1, min(budget, n))
    order = np.argsort(-s, kind="stable")
    hits = int(y[order[:budget]].sum())
    return {
        "k_percent": k_percent,
        "budget": budget,
        "hits": hits,
        "recall": (hits / n_pos) if n_pos else float("nan"),
        "precision": hits / budget,
    }


def binary_scores(y: np.ndarray, s: np.ndarray, threshold: float) -> Dict[str, Any]:
    y, s = _validate(y, s)
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"threshold": float(threshold), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": prec, "recall": rec, "f1": f1,
            "alerts": tp + fp, "alert_rate": (tp + fp) / max(y.shape[0], 1)}


def select_threshold_by_f1(y: np.ndarray, s: np.ndarray) -> Dict[str, Any]:
    """
    以 F1 最大化選門檻，單次 O(n log n) 掃描。

    舊版掃 2000 個分位數候選、每個候選 O(n)，在 160k 節點上是 3.2 億次比較。
    改為排序一次後沿著閾值累積 TP / FP：把每個相異分數都當成候選，
    既更精確也更快，且讓 bootstrap 信賴區間（每次重抽都要重選門檻）變得可行。

    門檻**必須**在驗證集上選定後套用到測試集；在測試集上選門檻再回報測試 F1
    是一種安靜的洩漏。呼叫端負責遵守，這裡只提供計算。
    """
    y, s = _validate(y, s)
    n = y.shape[0]
    n_pos = int(y.sum())
    if n_pos == 0:
        return binary_scores(y, s, float(s.max()) + 1.0)
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    k = np.arange(1, n + 1, dtype=np.float64)
    prec = tp / k
    rec = tp / n_pos
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    # 只在分數變化處取候選，避免把一段平手切成兩半
    valid = np.empty(n, dtype=bool)
    valid[:-1] = ss[:-1] != ss[1:]
    valid[-1] = True
    f1 = np.where(valid, f1, -1.0)
    best_i = int(np.argmax(f1))
    return binary_scores(y, s, float(ss[best_i]))


def bootstrap_ci(y: np.ndarray, s: np.ndarray,
                 metric: str = "AP", n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> Dict[str, Any]:
    """
    以有放回重抽估計指標的信賴區間。

    在小測試段上這不是選配。Elliptic OOT 的測試段只有 5,317 個節點、
    145 個正例；兩個 arm 之間 0.02 的 AP 差距很可能落在雜訊之內，
    而那正是目前最好的正面結果 —— 不能靠一個點估計支撐。
    """
    y, s = _validate(y, s)
    fn = {"AP": average_precision, "ROC_AUC": roc_auc}.get(metric)
    if fn is None:
        raise ValueError(f"未支援的 metric: {metric}")
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        vals.append(fn(yb, s[idx]))
    if not vals:
        return {"metric": metric, "point": float(fn(y, s)), "n_boot_effective": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "metric": metric,
        "point": float(fn(y, s)),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "ci_lower": float(np.quantile(arr, alpha / 2)),
        "ci_upper": float(np.quantile(arr, 1 - alpha / 2)),
        "alpha": alpha,
        "n_boot_effective": int(arr.size),
        "note": ("重抽的是評估節點。兩個 arm 的區間若重疊，"
                 "它們的差距就不足以支撐任何主張。"),
    }


# --------------------------------------------------------------------------
def evaluate(y: np.ndarray, s: np.ndarray,
             threshold: Optional[float] = None,
             k_percents: Sequence[float] = DEFAULT_RECALL_K_PERCENTS,
             select_threshold: bool = False) -> Dict[str, Any]:
    """
    完整的指標包。

    threshold=None 且 select_threshold=True → 在此資料上以 F1 選門檻（僅用於驗證集）。
    threshold 給定 → 直接套用（用於測試集，門檻來自驗證集）。
    """
    y, s = _validate(y, s)
    out: Dict[str, Any] = {
        "n": int(y.shape[0]),
        "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "AP": average_precision(y, s),
        "ROC_AUC": roc_auc(y, s),
        "recall_at_k_definition": RECALL_AT_K_DEFINITION,
    }
    for k in k_percents:
        r = recall_at_k_percent(y, s, k)
        out[f"Recall@{k:g}%"] = r["recall"]
        out[f"Recall@{k:g}%_detail"] = r

    if threshold is None and select_threshold:
        pt = select_threshold_by_f1(y, s)
        out["threshold_source"] = "selected_on_this_split_by_f1"
    elif threshold is not None:
        pt = binary_scores(y, s, threshold)
        out["threshold_source"] = "inherited"
    else:
        pt = binary_scores(y, s, 0.0)
        out["threshold_source"] = "logit_zero_default"
    out["point"] = pt
    out["Precision"] = pt["precision"]
    out["Recall"] = pt["recall"]
    out["F1"] = pt["f1"]
    out["alerts"] = pt["alerts"]
    out["alert_rate"] = pt["alert_rate"]
    return out


def compare_at_equal_precision(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Corollary 4 的證據在**操作點**而非排序指標上。

    w/o μ 的預測是：ROC-AUC 可能較高，但 AP、Recall@1% 較低，
    且在相同 precision 下 recall 顯著較低、警示數較少。
    因此比較表必須同時列出 precision、recall 與警示數。
    """
    return {
        "note": ("機制的證據在操作點：相同 precision 下的 recall 與警示總數，"
                 "比 AP / ROC-AUC 更能區分『整體排序變好』與『名單頭部變好』。"),
        "rows": {
            name: {
                "AP": r.get("AP"), "ROC_AUC": r.get("ROC_AUC"),
                "precision": r.get("Precision"), "recall": r.get("Recall"),
                "alerts": r.get("alerts"), "alert_rate": r.get("alert_rate"),
                "Recall@1%": r.get("Recall@1%"), "Recall@5%": r.get("Recall@5%"),
            } for name, r in runs.items()
        },
    }
