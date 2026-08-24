"""
validation/leakage_check.py
===========================
LeakageAudit：五道閘門，所有資料集共用同一套 (Regulation §12)。

    L1  Node Disjointness            V_train ∩ V_val ∩ V_test = ∅
    L2  Training Future Isolation    max(tau(E_train)) <= T_train
    L3  Unlabelled Shielding         background / warm-up 節點不進 supervised loss
    L4  Label Propagation Leakage    label-based descriptor 只能讀 V_train 的 label
    L5  Prior / Calibration Leakage  prior、mu、base score 只能由 training labels 推導

L4 在 ingestion 階段能做的事有兩件，兩件都做了：
  (a) 保證 ingestion 輸出的特徵矩陣中沒有任何 label-derived 欄位；
  (b) 產生唯一合法的 m_train 遮罩並寫入 splits.npz，
      並在報告中把「三個 snapshot 必須共用同一個 m_train」寫成介面契約，
      供 graph layer 的 phi_7 (Methodology Eq.15) 遵循。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..canonical.constants import (
    LABEL_EXCLUDED,
    SPLIT_MASKED,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
)
from ..canonical.schema import CanonicalGraph
from ..preprocessing.snapshot import SNAPSHOT_STATIC_FULL, Snapshot


def _result(channel: str, name: str, status: str, **detail: Any) -> Dict[str, Any]:
    return {"channel": channel, "check": name, "status": status, **detail}


def run_leakage_audit(G: CanonicalGraph,
                      snapshots: Dict[str, Snapshot],
                      cut_points: Optional[Sequence[int]],
                      feature_provenance: List[str],
                      feature_names: List[str],
                      prior: Dict[str, Any]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    split = G.split
    if split is None:
        raise ValueError("尚未產生 split，無法執行 leakage audit。")

    tr = np.flatnonzero(split == SPLIT_TRAIN)
    va = np.flatnonzero(split == SPLIT_VAL)
    te = np.flatnonzero(split == SPLIT_TEST)

    # ---------------- L1 ----------------
    i_tv = np.intersect1d(tr, va, assume_unique=True).size
    i_tt = np.intersect1d(tr, te, assume_unique=True).size
    i_vt = np.intersect1d(va, te, assume_unique=True).size
    checks.append(_result(
        "L1", "node disjointness", "PASS" if (i_tv == i_tt == i_vt == 0) else "FAIL",
        train_val=int(i_tv), train_test=int(i_tt), val_test=int(i_vt),
        sizes={"train": int(tr.size), "val": int(va.size), "test": int(te.size)}))

    # ---------------- L2 ----------------
    tr_snap = snapshots.get("train")
    if tr_snap is None or tr_snap.kind == SNAPSHOT_STATIC_FULL or cut_points is None:
        checks.append(_result("L2", "training future isolation", "N/A",
                              reason="靜態資料集無時間軸，未來隔離不適用；"
                                     "其 static 結果不得與 OOT 結果並列 (Regulation §15)。"))
    else:
        t_train = int(cut_points[1])
        mx = tr_snap.stats.get("max_timestamp_in_snapshot")
        checks.append(_result("L2", "training future isolation",
                              "PASS" if (mx is None or mx <= t_train) else "FAIL",
                              max_timestamp_in_train_snapshot=mx, T_train=t_train))

    # ---------------- L3 ----------------
    sup = G.supervisable_mask()
    supervised = split != SPLIT_MASKED
    violating = int(np.sum(supervised & ~sup))
    detail: Dict[str, Any] = {
        "supervised_nodes": int(supervised.sum()),
        "unsupervisable_nodes_in_supervised_set": violating,
        "excluded_nodes_total": int(np.sum(G.label == LABEL_EXCLUDED)),
    }
    if cut_points is not None and G.birth_time is not None:
        t_warm = int(cut_points[0])
        detail["warmup_nodes_in_supervised_set"] = int(
            np.sum(supervised & (G.birth_time <= t_warm)))
        detail["warmup_nodes_retained_in_topology"] = int(np.sum(G.birth_time <= t_warm))
    ok_l3 = violating == 0 and detail.get("warmup_nodes_in_supervised_set", 0) == 0
    checks.append(_result("L3", "unlabelled shielding", "PASS" if ok_l3 else "FAIL",
                          note="『不能監督』不等於『從 graph 中刪掉』——"
                               "這些節點仍完整參與 topology。", **detail))

    # ---------------- L4 ----------------
    from ..preprocessing.feature import PROVENANCE_ENCODED, PROVENANCE_RAW
    bad_cols = [n for n, p in zip(feature_names, feature_provenance)
                if p not in (PROVENANCE_RAW, PROVENANCE_ENCODED)]
    m_train = split == SPLIT_TRAIN
    checks.append(_result(
        "L4", "label propagation leakage", "PASS" if not bad_cols else "FAIL",
        label_derived_feature_columns=bad_cols,
        m_train_available=True,
        m_train_size=int(m_train.sum()),
        interface_contract=(
            "graph layer 的 phi_7 = B^T (y ⊙ m_train) ⊘ B^T m_train，"
            "且**同一個** m_train 必須套用於 train/val/test 三個 snapshot "
            "(Methodology Eq.15)；Methodology §IV-A 的判別維度剖析 Delta_j "
            "同樣只能吃 X[V_train] 與 y[V_train]。"),
        note="ingestion 輸出的 X 中不含任何 label-derived 欄位。"))

    # ---------------- L5 ----------------
    p_train = prior.get("p_prior_train")
    # 獨立重算一次，確保報告中的 prior 真的只由 training labels 得出
    recomputed = (float(np.sum(G.label[tr] == 1) / tr.size) if tr.size else None)
    ok_l5 = (recomputed is not None and p_train is not None
             and abs(recomputed - p_train) < 1e-12)
    checks.append(_result("L5", "prior / calibration leakage",
                          "PASS" if ok_l5 else "FAIL",
                          p_prior_reported=p_train,
                          p_prior_recomputed_from_train_only=recomputed,
                          mu=prior.get("mu_from_train"),
                          note="class prior / mu / base score / initial logit / "
                               "class weighting 只能來自 training labels。"))

    passed = all(c["status"] in ("PASS", "N/A") for c in checks)
    return {"passed": passed, "checks": checks,
            "summary": {c["channel"]: c["status"] for c in checks}}
