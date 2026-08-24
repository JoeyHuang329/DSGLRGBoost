"""
preprocessing/split.py
======================
Node Birth Time (Regulation §9 / Methodology Eq.2) 與 Split Protocol (§10)。

三件事在此發生，順序不可對調：

    1. b(v) = min{ tau(e) : e incident to v }
    2. OOT 切分：V_phi = { v in V^lab : T_{phi-1} < b(v) <= T_phi }
    3. prior 與 mu 只由 V_train 的標籤推導 (第五道洩漏閘門)

Methodology Eq.(2) 的註腳特別警告：一般的 fancy-indexing 指派只會保留
「最後一次寫入」而非最小值，會靜默破壞所有時間保證。本模組提供兩種實作：

    * `_birth_by_sorted_scatter` —— 先按時間**遞減**排序再散射，
      使最後一次寫入必為最小值；O(M log M) 但全向量化，
      在 4.3M 條邊上比 ufunc.at 快一到兩個數量級。
    * `_birth_by_ufunc_at`       —— np.minimum.at 的教科書實作，作為交叉驗證基準。

`compute_birth_time(verify=True)` 會同時跑兩者並斷言結果相同。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ..canonical.constants import (
    DTYPE_BIRTH,
    DTYPE_SPLIT,
    LABEL_FRAUD,
    SPLIT_MASKED,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    TEMPORAL_UNAVAILABLE,
    review,
)
from ..canonical.schema import CanonicalGraph

_INT_MAX = np.iinfo(np.int32).max


# ==========================================================================
# 1. Birth time
# ==========================================================================
def _birth_by_ufunc_at(n: int, src: np.ndarray, dst: np.ndarray,
                       t: np.ndarray) -> np.ndarray:
    b = np.full(n, _INT_MAX, dtype=np.int64)
    np.minimum.at(b, src, t)      # unbuffered in-place minimum reduction
    np.minimum.at(b, dst, t)
    return b


def _birth_by_sorted_scatter(n: int, src: np.ndarray, dst: np.ndarray,
                             t: np.ndarray) -> np.ndarray:
    b = np.full(n, _INT_MAX, dtype=np.int64)
    idx = np.concatenate([src, dst]).astype(np.int64, copy=False)
    tt = np.concatenate([t, t]).astype(np.int64, copy=False)
    order = np.argsort(tt, kind="stable")[::-1]   # 時間遞減：最後寫入者為最小值
    b[idx[order]] = tt[order]
    return b


@dataclass
class BirthTimeResult:
    birth_time: np.ndarray
    source: str
    audit: Dict[str, Any] = field(default_factory=dict)


def compute_birth_time(G: CanonicalGraph,
                       t_warm: int,
                       source: str = "auto",
                       verify: bool = False) -> Optional[BirthTimeResult]:
    """
    計算 b(v)。靜態資料集回傳 None (Regulation §15：不得虛構 birth time)。

    source
    ------
    'auto'      : 有 node_time 就用 node_time，否則用 edge_min
    'node_time' : 直接採用節點自帶時間 (Elliptic Time step)
    'edge_min'  : 嚴格套用 Methodology Eq.(2)
    """
    if G.temporal_capability == TEMPORAL_UNAVAILABLE:
        return None

    n = G.num_nodes
    has_edge_time = G.edge_time is not None and G.num_edges > 0
    edge_derived: Optional[np.ndarray] = None
    isolated: Optional[np.ndarray] = None

    if has_edge_time:
        edge_derived = _birth_by_sorted_scatter(n, G.edge_src, G.edge_dst, G.edge_time)
        if verify:
            ref = _birth_by_ufunc_at(n, G.edge_src, G.edge_dst, G.edge_time)
            if not np.array_equal(edge_derived, ref):
                raise AssertionError(
                    "sorted-scatter 與 np.minimum.at 的 birth time 不一致 —— "
                    "散射順序有誤，所有時間保證都不可信。")
        isolated = edge_derived == _INT_MAX

    if source == "auto":
        source = "node_time" if G.node_time is not None else "edge_min"

    audit: Dict[str, Any] = {"rule": source, "t_warm_placeholder": int(t_warm)}

    if source == "node_time":
        if G.node_time is None:
            raise ValueError("要求 node_time 作為 birth time，但資料集未提供。")
        birth = G.node_time.astype(np.int64, copy=True)
        if edge_derived is not None:
            comparable = ~isolated
            diff = birth[comparable] - edge_derived[comparable]
            audit["cross_check_vs_edge_min"] = {
                "comparable_nodes": int(comparable.sum()),
                "identical": int(np.sum(diff == 0)),
                "node_time_later_than_edge_min": int(np.sum(diff > 0)),
                "node_time_earlier_than_edge_min": int(np.sum(diff < 0)),
                "max_abs_diff": int(np.abs(diff).max()) if diff.size else 0,
            }
            audit["isolated_nodes_rescued_by_node_time"] = int(isolated.sum())
    elif source == "edge_min":
        if edge_derived is None:
            raise ValueError("資料集沒有 edge timestamp，無法以 Eq.(2) 導出 birth time。")
        birth = edge_derived.copy()
        birth[isolated] = t_warm       # 無任何 incident edge 者，見 Methodology Eq.(2) 註
        audit["isolated_nodes_assigned_t_warm"] = int(isolated.sum())
    else:
        raise ValueError(f"未知的 birth time source: {source}")

    # Regulation §9 的 audit
    if has_edge_time:
        tmin, tmax = int(G.edge_time.min()), int(G.edge_time.max())
        observed = birth[birth != _INT_MAX]
        audit["edge_timestamp_range"] = [tmin, tmax]
        audit["birth_time_range"] = [int(observed.min()), int(observed.max())] if observed.size else None
        below = int(np.sum(observed < min(tmin, t_warm)))
        above = int(np.sum(observed > tmax))
        audit["violations_below_min_edge_timestamp"] = below
        audit["violations_above_max_edge_timestamp"] = above
        if below or above:
            raise AssertionError(
                f"birth time 越界：{below} 個早於最小邊時間、{above} 個晚於最大邊時間。")

    return BirthTimeResult(birth_time=birth.astype(DTYPE_BIRTH, copy=False),
                           source=source, audit=audit)


# ==========================================================================
# 2. Split
# ==========================================================================
@dataclass
class SplitResult:
    split: np.ndarray
    protocol: str
    cut_points: Optional[Tuple[int, int, int, int]] = None
    stats: Dict[str, Any] = field(default_factory=dict)

    def as_meta(self) -> Dict[str, Any]:
        meta: Dict[str, Any] = {"protocol": self.protocol}
        if self.cut_points is not None:
            meta.update(dict(zip(("T_warm", "T_train", "T_val", "T_test"), self.cut_points)))
        return meta


def oot_split(G: CanonicalGraph, birth_time: np.ndarray,
              cut_points: Sequence[int]) -> SplitResult:
    """
    Methodology §III-B：依 birth time 對 V^lab 做互斥的時間切分。

        V_train = { v : T_warm  < b(v) <= T_train }
        V_val   = { v : T_train < b(v) <= T_val   }
        V_test  = { v : T_val   < b(v) <= T_test  }

    其餘節點 (含 warm-up 窗、背景節點、超出 T_test 者) 一律 masked，
    但仍完整保留於 topology。
    """
    t_warm, t_train, t_val, t_test = (int(x) for x in cut_points)
    if not (t_warm < t_train < t_val <= t_test):
        raise ValueError(f"切分點必須滿足 T_warm < T_train < T_val <= T_test，收到 {cut_points}")

    lab = G.supervisable_mask()
    split = np.full(G.num_nodes, SPLIT_MASKED, dtype=DTYPE_SPLIT)
    b = birth_time
    split[lab & (b > t_warm) & (b <= t_train)] = SPLIT_TRAIN
    split[lab & (b > t_train) & (b <= t_val)] = SPLIT_VAL
    split[lab & (b > t_val) & (b <= t_test)] = SPLIT_TEST

    return SplitResult(split=split, protocol="oot",
                       cut_points=(t_warm, t_train, t_val, t_test),
                       stats=split_stats(G, split, birth_time))


def random_split(G: CanonicalGraph, ratios: Sequence[float], seed: int,
                 stratify: bool = True) -> SplitResult:
    """
    靜態資料集 (Amazon / YelpChi / Credit Card) 的 random stratified split。

    Regulation §10 / §15：此結果**不得**與 DGraph-Fin 的 OOT 結果寫在同一 claim 下。
    """
    r_train, r_val, r_test = (float(x) for x in ratios)
    total = r_train + r_val + r_test
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"切分比例必須加總為 1，收到 {ratios} (= {total})")

    rng = np.random.default_rng(seed)
    lab_idx = np.flatnonzero(G.supervisable_mask())
    split = np.full(G.num_nodes, SPLIT_MASKED, dtype=DTYPE_SPLIT)

    groups = ([lab_idx[G.label[lab_idx] == c] for c in (0, 1)]
              if stratify else [lab_idx])
    for grp in groups:
        grp = grp.copy()
        rng.shuffle(grp)
        n = grp.shape[0]
        n_tr = int(round(n * r_train))
        n_va = int(round(n * r_val))
        split[grp[:n_tr]] = SPLIT_TRAIN
        split[grp[n_tr:n_tr + n_va]] = SPLIT_VAL
        split[grp[n_tr + n_va:]] = SPLIT_TEST

    res = SplitResult(split=split, protocol="random",
                      cut_points=None, stats=split_stats(G, split, None))
    res.stats["stratified"] = bool(stratify)
    res.stats["seed"] = int(seed)
    res.stats["ratios"] = [r_train, r_val, r_test]
    res.stats["warning"] = ("Regulation §15：random split 結果只能作為 static / "
                            "cross-dataset generalization 證據，不得與 OOT temporal "
                            "result 混為同一實驗設定。")
    return res


def split_stats(G: CanonicalGraph, split: np.ndarray,
                birth_time: Optional[np.ndarray]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, code in (("train", SPLIT_TRAIN), ("val", SPLIT_VAL), ("test", SPLIT_TEST)):
        sel = split == code
        n = int(sel.sum())
        n_fraud = int(np.sum(G.label[sel] == LABEL_FRAUD)) if n else 0
        entry: Dict[str, Any] = {
            "nodes": n,
            "fraud": n_fraud,
            "fraud_rate": (n_fraud / n) if n else None,
        }
        if birth_time is not None and n:
            entry["birth_time_range"] = [int(birth_time[sel].min()), int(birth_time[sel].max())]
        out[name] = entry
    out["masked_nodes"] = int(np.sum(split == SPLIT_MASKED))
    return out


# ==========================================================================
# 3. Prior / mu —— 第五道洩漏閘門 (Regulation §12 L5)
# ==========================================================================
def compute_prior(G: CanonicalGraph, split: np.ndarray) -> Dict[str, Any]:
    """
    class prior、base score、initial logit、mu 的**唯一**來源：training labels。

    Methodology §III-B 允許三種候選 (0.0134 / 全體 1.265% / 訓練 1.15%)，
    差異最多 |Δμ|≈0.15；此處一律回報訓練實測值，
    若要沿用初步實驗的 0.0134 請於模型層顯式覆寫並記錄。
    """
    train_sel = split == SPLIT_TRAIN
    n_train = int(train_sel.sum())
    if n_train == 0:
        raise AssertionError("training split 為空，無法推導 prior。")
    n_fraud = int(np.sum(G.label[train_sel] == LABEL_FRAUD))
    p = n_fraud / n_train
    p_clipped = float(np.clip(p, 1e-6, 1 - 1e-6))
    mu = float(np.log(p_clipped / (1.0 - p_clipped)))

    lab = G.supervisable_mask()
    p_all = float(np.sum(G.label[lab] == LABEL_FRAUD) / max(int(lab.sum()), 1))

    return {
        "source": "train_split_empirical",
        "p_prior_train": p,
        "mu_from_train": mu,
        "p_over_all_labelled_nodes_for_reference_only": p_all,
        "historical_reference_only": {
            "note": ("初步實驗的 p_prior = 0.0134 / mu = -4.299 僅作為歷史紀錄，"
                     "已裁決不再沿用：切分改變後，訓練集的實測先驗才是唯一合法來源。"
                     "mu 的算式本身不變。"),
            "p_prior": 0.0134, "mu": -4.299,
        },
        "delta_mu_vs_preliminary": mu - (-4.299),
        "rule": "L5 —— class prior / mu / base score / initial logit 只能由 training labels 推導。",
    }
