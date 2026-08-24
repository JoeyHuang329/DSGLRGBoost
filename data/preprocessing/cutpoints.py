"""
preprocessing/cutpoints.py
==========================
由資料本身導出 OOT 切分點，取代硬編碼的魔術數字。

問題
----
`(51, 395, 511, 821)` 與 `(0, 34, 39, 49)` 都是特定資料集上的常數。它們有兩個
無法接受的性質：一是沒有任何原則可以把它們搬到第三個資料集上；二是它們決定的
train/val/test 大小完全由時間軸的形狀決定，而不是由「我想要多少比例的監督樣本」
決定 —— Elliptic 上 `(0,34,39,49)` 給出 29,894 / 5,486 / 11,184，驗證集只有訓練集的
18%，而且詐騙率由 11.6% 掉到 5.7%，這種漂移是切分點的副產物而非資料的性質。

機制
----
把「要切多少比例」與「時間軸長什麼樣」分開：**比例由人指定（可與他人論文對齊），
切點由資料導出**。

    1. 暖機期 T_warm：最小的 t 使得 |E^(t)| / |E| >= warmup_edge_fraction。
       理由是暖機期的目的是讓圖累積到足以支撐拓撲統計的臨界質量；
       「累積了多少邊」是這件事的直接量度，「第 51 個時間步」不是。
       這與方法文件 §IV-E.3 的 NNZ 閘門是同一個想法，只是作用在切分而非排程上。

    2. T_train / T_val / T_test：在 b(v) > T_warm 的**可監督節點**上，
       取 birth time 的分位數，使三個 phase 的節點數比例逼近設定值（預設 70/15/15）。

    3. 時間步是離散的，同一個時間步的節點必須整批落在同一個 phase
       （否則 phase-end 快照的語義會破裂）。因此切點取「累積比例首次達標的時間步」，
       實際比例與目標比例的落差一律記入報告，不做任何修飾。

這個機制對 DGraph-Fin 與 Elliptic 完全相同，只有 `warmup_edge_fraction` 與
`ratios` 兩個具名參數，兩者都可以在 `configs/<dataset>.yaml` 中調整。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CutPointDerivation:
    cut_points: Tuple[int, int, int, int]
    method: str
    audit: Dict[str, Any] = field(default_factory=dict)


def derive_warmup(edge_time: np.ndarray, edge_fraction: float) -> Tuple[int, Dict[str, Any]]:
    """
    T_warm = 最小的 t 使得 |E^(t)| / |E| >= edge_fraction。

    edge_fraction = 0 時回傳 min(tau) - 1，即不設暖機期（所有節點都可監督）。
    """
    t_min = int(edge_time.min())
    if edge_fraction <= 0:
        return t_min - 1, {"rule": "disabled", "edge_fraction_target": 0.0}

    order = np.sort(edge_time)
    idx = int(np.ceil(edge_fraction * order.shape[0])) - 1
    idx = max(idx, 0)
    t_warm = int(order[idx])
    achieved = float(np.mean(edge_time <= t_warm))
    return t_warm, {
        "rule": "cumulative_edge_mass",
        "edge_fraction_target": edge_fraction,
        "edge_fraction_achieved": achieved,
        "edges_in_warmup": int(np.sum(edge_time <= t_warm)),
        "total_edges": int(edge_time.shape[0]),
        "note": ("暖機期以『累積了多少邊』定義而非以第幾個時間步定義，"
                 "因為前者才是『圖是否已有足以支撐拓撲統計的質量』的直接量度。"),
    }


def derive_cut_points(birth_time: np.ndarray,
                      supervisable: np.ndarray,
                      ratios: Sequence[float],
                      edge_time: Optional[np.ndarray] = None,
                      warmup_edge_fraction: float = 0.05,
                      t_warm_override: Optional[int] = None) -> CutPointDerivation:
    """
    回傳 (T_warm, T_train, T_val, T_test)。

    Parameters
    ----------
    birth_time    : 每個節點的 b(v)
    supervisable  : V^lab 的布林遮罩
    ratios        : (train, val, test)，對可監督且過了暖機期的節點而言的目標比例
    edge_time     : 用於導出暖機期；None 時退回以 birth_time 的分位數估計
    """
    r = np.asarray(ratios, dtype=np.float64)
    if r.shape != (3,) or abs(r.sum() - 1.0) > 1e-6 or np.any(r <= 0):
        raise ValueError(f"ratios 必須是三個為正且加總為 1 的比例，收到 {ratios}")

    if t_warm_override is not None:
        t_warm = int(t_warm_override)
        warm_audit = {"rule": "explicit_override", "value": t_warm}
    elif edge_time is not None and edge_time.size:
        t_warm, warm_audit = derive_warmup(edge_time, warmup_edge_fraction)
    else:
        t_warm = int(np.quantile(birth_time[supervisable], warmup_edge_fraction)) - 1
        warm_audit = {"rule": "birth_time_quantile_fallback",
                      "edge_fraction_target": warmup_edge_fraction}

    pool = supervisable & (birth_time > t_warm)
    b = birth_time[pool]
    if b.size == 0:
        raise ValueError(f"暖機期 T_warm={t_warm} 之後沒有任何可監督節點；"
                         f"請調低 warmup_edge_fraction。")

    steps, counts = np.unique(b, return_counts=True)
    cum = np.cumsum(counts) / b.size

    def first_step_reaching(target: float) -> int:
        idx = int(np.searchsorted(cum, target - 1e-12, side="left"))
        idx = min(idx, steps.shape[0] - 1)
        return int(steps[idx])

    t_train = first_step_reaching(r[0])
    t_val = first_step_reaching(r[0] + r[1])
    t_test = int(steps[-1])

    # 離散時間步可能使兩個切點落在同一步上；此時往後推一步以保證嚴格遞增，
    # 若已無時間步可推則直接拋錯，不做無聲的降級。
    if t_val <= t_train:
        later = steps[steps > t_train]
        if later.size == 0:
            raise ValueError(
                f"無法在 T_train={t_train} 之後找到可用的時間步。"
                f"可監督節點只分佈在 {steps.min()}..{steps.max()} 共 {steps.size} 個時間步上，"
                f"時間解析度不足以支撐 {tuple(ratios)} 的切分。")
        t_val = int(later[0])
    if t_test <= t_val:
        raise ValueError(f"T_test={t_test} 未大於 T_val={t_val}：測試段為空。")

    achieved = {
        "train": float(np.mean((b > t_warm) & (b <= t_train))),
        "val": float(np.mean((b > t_train) & (b <= t_val))),
        "test": float(np.mean((b > t_val) & (b <= t_test))),
    }
    return CutPointDerivation(
        cut_points=(int(t_warm), int(t_train), int(t_val), int(t_test)),
        method="labelled_node_quantile",
        audit={
            "warmup": warm_audit,
            "ratios_target": [float(x) for x in r],
            "ratios_achieved": achieved,
            "max_ratio_deviation": max(abs(achieved[k] - float(v))
                                       for k, v in zip(("train", "val", "test"), r)),
            "supervisable_nodes_total": int(supervisable.sum()),
            "supervisable_nodes_after_warmup": int(pool.sum()),
            "supervisable_nodes_in_warmup": int(supervisable.sum() - pool.sum()),
            "distinct_time_steps_in_pool": int(steps.size),
            "time_step_range_in_pool": [int(steps.min()), int(steps.max())],
            "note": ("目標比例與實際比例的落差來自時間步的離散性：同一個時間步的節點"
                     "必須整批落在同一個 phase，否則 phase-end 快照的語義會破裂。"
                     "落差一律照實記錄，不做修飾。"),
        },
    )


def label_drift(birth_time: np.ndarray, label: np.ndarray,
                cut_points: Sequence[int]) -> Dict[str, Any]:
    """
    報告三個 phase 的詐騙率，並量化時間漂移。

    切分點是否合理，最直接的證據就是漂移是否仍在「真實的、溫和的」範圍內。
    漂移過大代表切點落在了資料生成過程的斷點上 —— 那有可能正是想研究的現象
    （Elliptic 的市場關閉），也有可能只是切分的副產物，兩者必須分開討論。
    """
    t_warm, t_train, t_val, t_test = (int(x) for x in cut_points)
    out: Dict[str, Any] = {}
    bounds = {"train": (t_warm, t_train), "val": (t_train, t_val), "test": (t_val, t_test)}
    rates = {}
    for name, (lo, hi) in bounds.items():
        sel = (birth_time > lo) & (birth_time <= hi) & ((label == 0) | (label == 1))
        n = int(sel.sum())
        pos = int(np.sum(label[sel] == 1))
        rates[name] = (pos / n) if n else None
        out[name] = {"nodes": n, "fraud": pos, "fraud_rate": rates[name],
                     "time_window": [lo + 1, hi]}
    valid = [v for v in rates.values() if v]
    if len(valid) >= 2:
        out["drift"] = {
            "min_rate": min(valid), "max_rate": max(valid),
            "max_over_min": max(valid) / min(valid) if min(valid) > 0 else None,
            "train_to_test_ratio": ((rates["test"] / rates["train"])
                                    if rates.get("train") and rates.get("test") else None),
        }
    return out
