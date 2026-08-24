"""
validation/temporal_check.py
============================
Temporal capability 宣告、birth time 邊界、以及 PIT snapshot 的時間保證
(Regulation §8, §9, §11)。

Methodology §III-B 的一句話是本模組的設計動機：
「temporal defects do not raise exceptions, they raise metrics.」
時間性錯誤不會拋例外，只會讓指標變好看。因此每一條時間性質都必須有
一個對應的執行期斷言，而不是靠人眼看圖。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..canonical.constants import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    TEMPORAL_DERIVED,
    TEMPORAL_NATIVE,
    TEMPORAL_UNAVAILABLE,
)
from ..canonical.schema import CanonicalGraph
from ..preprocessing.snapshot import SNAPSHOT_STATIC_FULL, Snapshot, assert_monotone_filtration


def _result(name: str, status: str, **detail: Any) -> Dict[str, Any]:
    return {"check": name, "status": status, **detail}


def check_temporal(G: CanonicalGraph,
                   snapshots: Dict[str, Snapshot],
                   cut_points: Optional[Sequence[int]],
                   split_protocol: str) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    # --- capability 宣告 ---------------------------------------------------
    valid_caps = (TEMPORAL_NATIVE, TEMPORAL_DERIVED, TEMPORAL_UNAVAILABLE)
    checks.append(_result(
        "temporal capability declared",
        "PASS" if G.temporal_capability in valid_caps else "FAIL",
        declared=G.temporal_capability,
        has_edge_timestamp=G.edge_time is not None,
        has_node_time=G.node_time is not None,
    ))

    # --- 不得虛構時間 (Regulation §15 / Rule 1) -----------------------------
    fabricated = (G.temporal_capability == TEMPORAL_NATIVE
                  and G.edge_time is None and G.node_time is None)
    checks.append(_result(
        "no fabricated timestamp", "FAIL" if fabricated else "PASS",
        note="宣稱 native temporal 卻既無 edge timestamp 也無 node time = 虛構時間軸。",
    ))

    # --- split protocol 宣告 -----------------------------------------------
    ok_protocol = split_protocol in ("oot", "random", "random_stratified")
    if G.temporal_capability == TEMPORAL_UNAVAILABLE and split_protocol == "oot":
        ok_protocol = False
    checks.append(_result(
        "split protocol declared", "PASS" if ok_protocol else "FAIL",
        protocol=split_protocol, temporal_capability=G.temporal_capability,
        note=("Rule 2：只有真正具 temporal semantics 的資料集可用 OOT。"
              if not ok_protocol else None),
    ))

    if cut_points is None and split_protocol == "oot":
        # 這條路徑曾經是靜默的：OOT 卻沒有切點，代表快照沒有依時間截斷，
        # 而所有時間性檢查都會因為「沒有切點可比」而回報 N/A。
        checks.append(_result(
            "PIT snapshot guarantees", "FAIL",
            reason=("宣告為 OOT 協定卻沒有切分點：快照未依時間截斷，"
                    "訓練節點看得到未來拓撲。這不是 N/A，是未來洩漏。"),
            protocol=split_protocol))
        return {"passed": False, "checks": checks}

    if G.temporal_capability == TEMPORAL_UNAVAILABLE or cut_points is None:
        checks.append(_result("PIT snapshot guarantees", "N/A",
                              reason=("無時間語義或採 transductive 協定：三個 phase 共用完整圖。"
                                      "此時未來隔離不適用，其結果不得與 OOT 並列。"),
                              protocol=split_protocol))
        return {"passed": all(c["status"] in ("PASS", "N/A") for c in checks),
                "checks": checks}

    t_warm, t_train, t_val, t_test = (int(x) for x in cut_points)

    # --- birth time 邊界 (Regulation §9) ------------------------------------
    if G.birth_time is not None and G.edge_time is not None and G.num_edges:
        b = G.birth_time
        tmin, tmax = int(G.edge_time.min()), int(G.edge_time.max())
        lo = int(np.sum(b < min(tmin, t_warm)))
        hi = int(np.sum(b > tmax))
        checks.append(_result("birth_time within edge timestamp range",
                              "PASS" if lo == 0 and hi == 0 else "FAIL",
                              below=lo, above=hi, edge_timestamp_range=[tmin, tmax]))

    # --- L2 訓練快照的未來隔離 ---------------------------------------------
    tr = snapshots.get("train")
    if tr is not None and tr.kind != SNAPSHOT_STATIC_FULL:
        max_t = tr.stats.get("max_timestamp_in_snapshot")
        checks.append(_result(
            "max(timestamp(E_train)) <= T_train",
            "PASS" if (max_t is None or max_t <= t_train) else "FAIL",
            max_timestamp=max_t, T_train=t_train,
            note="防的是把截斷條件寫成非嚴格不等式又忘了 +1 的 off-by-one。",
        ))
    for phase, cut in (("val", t_val), ("test", t_test)):
        s = snapshots.get(phase)
        if s is None or s.kind == SNAPSHOT_STATIC_FULL:
            continue
        mt = s.stats.get("max_timestamp_in_snapshot")
        checks.append(_result(f"max(timestamp(E_{phase})) <= T_{phase}",
                              "PASS" if (mt is None or mt <= cut) else "FAIL",
                              max_timestamp=mt, cutoff=cut))

    # --- monotonic filtration ----------------------------------------------
    try:
        filt = assert_monotone_filtration(snapshots)
        checks.append(_result("monotonic filtration E_train ⊆ E_val ⊆ E_test",
                              "PASS", detail=filt))
    except AssertionError as e:
        checks.append(_result("monotonic filtration E_train ⊆ E_val ⊆ E_test",
                              "FAIL", error=str(e)))

    # --- containment：訓練節點在訓練快照中不應全數孤立 -----------------------
    if G.split is not None and tr is not None:
        for phase, code in (("train", SPLIT_TRAIN), ("val", SPLIT_VAL), ("test", SPLIT_TEST)):
            s = snapshots[phase]
            idx = np.flatnonzero(G.split == code)
            if idx.size == 0:
                continue
            deg_out = np.diff(s.csr.indptr)[idx]
            indeg = np.bincount(s.csr.indices, minlength=G.num_nodes)[idx]
            touched = int(np.sum((deg_out + indeg) > 0))
            frac = touched / idx.size
            checks.append(_result(
                f"containment: {phase} nodes have incident edges in own snapshot",
                "PASS" if touched > 0 else "FAIL",
                nodes=int(idx.size), nodes_with_incident_edge=touched,
                fraction=frac,
                note=("此檢查即 Methodology §III-B 記載的『descriptor 全為零』"
                      "靜默失敗的守門員；fraction 若異常低請立刻停手。"),
            ))

    return {"passed": all(c["status"] in ("PASS", "N/A") for c in checks),
            "checks": checks}
