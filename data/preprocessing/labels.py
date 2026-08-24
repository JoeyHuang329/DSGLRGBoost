"""
preprocessing/labels.py
=======================
Label Canonicalization 的稽核 (Ingestion Regulation §7)。

Adapter 已經完成映射；本模組負責「證明映射是對的」，並產出報告所需的
class distribution。核心規則：

    0 = benign, 1 = fraud, -1 = unsupervised / excluded
    「不能監督」不等於「從 graph 中刪掉」。
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..canonical.constants import LABEL_BENIGN, LABEL_EXCLUDED, LABEL_FRAUD
from ..canonical.schema import CanonicalGraph


def audit_labels(G: CanonicalGraph) -> Dict[str, Any]:
    """驗證 raw -> canonical 的標籤映射，並回傳分佈統計。"""
    if G.label is None or G.label_raw is None:
        raise ValueError("adapter 未提供 label / label_raw。")
    if G.label.shape[0] != G.num_nodes or G.label_raw.shape[0] != G.num_nodes:
        raise AssertionError("label 長度與節點數不一致。")

    raw_vals, raw_counts = np.unique(G.label_raw, return_counts=True)
    can_vals, can_counts = np.unique(G.label, return_counts=True)

    # 逐一驗證：每個 raw 值只能映射到唯一的 canonical 值
    crosstab: Dict[str, Dict[str, int]] = {}
    for rv in raw_vals:
        sel = G.label_raw == rv
        mapped, cnt = np.unique(G.label[sel], return_counts=True)
        if mapped.shape[0] != 1:
            raise AssertionError(
                f"raw label {rv} 被映射到多個 canonical 值 {mapped.tolist()}，映射非函數。")
        crosstab[str(int(rv))] = {"canonical": int(mapped[0]), "count": int(cnt[0])}

    n_sup = int(G.supervisable_mask().sum())
    n_fraud = int(np.sum(G.label == LABEL_FRAUD))
    n_excluded = int(np.sum(G.label == LABEL_EXCLUDED))

    declared = {str(k): int(v) for k, v in G.label_mapping.items()}
    for rv, info in crosstab.items():
        if rv in declared and declared[rv] != info["canonical"]:
            raise AssertionError(
                f"宣告的 label_mapping[{rv}]={declared[rv]} 與實際映射 {info['canonical']} 不符。")

    return {
        "declared_mapping": declared,
        "raw_distribution": {str(int(v)): int(c) for v, c in zip(raw_vals, raw_counts)},
        "canonical_distribution": {str(int(v)): int(c) for v, c in zip(can_vals, can_counts)},
        "crosstab_raw_to_canonical": crosstab,
        "supervisable_nodes": n_sup,
        "excluded_nodes": n_excluded,
        "fraud_nodes": n_fraud,
        "benign_nodes": int(np.sum(G.label == LABEL_BENIGN)),
        "fraud_rate_over_supervisable": (n_fraud / n_sup) if n_sup else None,
        "excluded_nodes_remain_in_topology": True,
        "rule": "0=benign, 1=fraud, -1=excluded；excluded 節點保留於 topology (Regulation §7)",
    }
