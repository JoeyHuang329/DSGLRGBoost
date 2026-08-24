"""
validation/schema_check.py
==========================
Node ID Canonicalization 與 Feature/Label 對齊的稽核 (Regulation §5, §6, §17)。

檢查項目全部是「可機械驗證的必要條件」；每一項失敗都會回傳 FAIL 而非拋例外，
由 sanity_gate 統一裁決是否阻擋 (strict 模式下才 raise)。
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..canonical.constants import LABEL_BENIGN, LABEL_EXCLUDED, LABEL_FRAUD
from ..canonical.schema import CanonicalGraph

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore


def _result(name: str, ok: bool, **detail: Any) -> Dict[str, Any]:
    return {"check": name, "status": "PASS" if ok else "FAIL", **detail}


def check_schema(G: CanonicalGraph, allow_nan_features: bool = True) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    n = G.num_nodes

    # --- node id 連續性 ---------------------------------------------------
    checks.append(_result(
        "node ID continuous", n > 0,
        num_nodes=n,
        canonical_range=[0, n - 1] if n else None,
        note="canonical id 由建構方式保證為 0..N-1；此處驗證 N>0 與各陣列長度一致。",
    ))

    # --- original id 唯一性 -----------------------------------------------
    if G.original_node_id is not None:
        uniq = int(np.unique(G.original_node_id).shape[0])
        checks.append(_result("original node ID unique", uniq == n,
                              unique=uniq, expected=n))

    # --- 對齊 -------------------------------------------------------------
    f_rows = int(G.features.shape[0]) if G.features is not None else -1
    l_rows = int(G.label.shape[0]) if G.label is not None else -1
    checks.append(_result("feature/label/node alignment",
                          f_rows == n and l_rows == n,
                          feature_rows=f_rows, label_rows=l_rows, num_nodes=n))

    # --- 邊端點合法性 ------------------------------------------------------
    if G.num_edges:
        s, d = G.edge_src, G.edge_dst
        neg = int(np.sum((s < 0) | (d < 0)))
        oob = int(np.sum((s >= n) | (d >= n)))
        checks.append(_result("all edge endpoints valid", neg == 0 and oob == 0,
                              negative_ids=neg, out_of_range=oob,
                              num_edges=G.num_edges))
        if G.edge_time is not None:
            checks.append(_result("edge timestamp aligned",
                                  G.edge_time.shape[0] == G.num_edges,
                                  edge_time_len=int(G.edge_time.shape[0])))
        if G.edge_type is not None:
            r = G.num_relations
            bad = int(np.sum((G.edge_type < 0) | (G.edge_type >= max(r, 1))))
            checks.append(_result("relation count verified", bad == 0,
                                  declared_relations=G.relation_names,
                                  edges_with_invalid_relation_id=bad))
    else:
        checks.append(_result("all edge endpoints valid", True, num_edges=0,
                              note="邊表為空。"))
        checks.append(_result("relation count verified", G.num_relations == 0,
                              declared_relations=G.relation_names))

    # --- NaN / Inf --------------------------------------------------------
    if G.features is not None:
        if pd is not None and isinstance(G.features, pd.DataFrame):
            num = G.features.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        else:
            num = np.asarray(G.features, dtype=np.float64)
        n_nan = int(np.isnan(num).sum())
        n_inf = int(np.isinf(num).sum())
        ok = (n_inf == 0) and (allow_nan_features or n_nan == 0)
        checks.append(_result("no NaN/Inf", ok, nan_count=n_nan, inf_count=n_inf,
                              nan_allowed=allow_nan_features,
                              note=("樹模型可原生處理 NaN，但 graph layer 的 cosine "
                                    "similarity 不行；若 nan_count>0，"
                                    "graph layer 必須顯式宣告填補策略。")))

    # --- label 值域 -------------------------------------------------------
    if G.label is not None:
        vals = np.unique(G.label)
        ok = bool(np.all(np.isin(vals, [LABEL_BENIGN, LABEL_FRAUD, LABEL_EXCLUDED])))
        checks.append(_result("label mapping verified", ok,
                              observed_values=vals.tolist(),
                              declared_mapping=G.label_mapping))

    # --- dtype 規範 (Regulation §13) ---------------------------------------
    dtypes = {
        "edge_src": str(G.edge_src.dtype) if G.edge_src is not None else None,
        "edge_dst": str(G.edge_dst.dtype) if G.edge_dst is not None else None,
        "edge_type": str(G.edge_type.dtype) if G.edge_type is not None else None,
        "edge_time": str(G.edge_time.dtype) if G.edge_time is not None else None,
        "edge_weight": str(G.edge_weight.dtype) if G.edge_weight is not None else None,
        "label": str(G.label.dtype) if G.label is not None else None,
    }
    expected = {"edge_src": "int32", "edge_dst": "int32", "edge_type": "int16",
                "edge_time": "int32", "edge_weight": "float32", "label": "int8"}
    mismatch = {k: (dtypes[k], v) for k, v in expected.items()
                if dtypes[k] is not None and dtypes[k] != v}
    checks.append(_result("sparse representation verified", not mismatch,
                          dtypes=dtypes, mismatch=mismatch,
                          note="Regulation §13 的 SoA dtype 規範。"))

    passed = all(c["status"] == "PASS" for c in checks)
    return {"passed": passed, "checks": checks}
