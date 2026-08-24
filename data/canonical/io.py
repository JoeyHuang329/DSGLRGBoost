"""
canonical/io.py
===============
把 CanonicalGraph 與其衍生物 (split / snapshot / report) 落地到磁碟。

輸出佈局 (Ingestion Regulation §18)::

    data/processed/<dataset>/
    ├── canonical_nodes.parquet      (無 pyarrow 時退化為 canonical_nodes.npz)
    ├── canonical_edges.parquet      (同上；SoA 版本 canonical_edges.npz 永遠會寫)
    ├── features.npz
    ├── labels.npy
    ├── splits.npz
    ├── snapshots/{train,val,test}.npz
    └── ingestion_report.json

刻意的偏離
----------
規範寫的是 parquet，但 DGraph-Fin 的 4.3M 邊與 Amazon 的 18.3M 邊若只有 parquet
一種形式，下游每次都得付一次 dataframe 反序列化與 dtype 還原的代價，而
Methodology §III-C 明確要求 structure-of-arrays。因此 `canonical_edges.npz`
(SoA, int32/int16/float32) 是**權威格式**，parquet 為可選的人類可讀鏡像。
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from .constants import PHASES
from .schema import CanonicalGraph

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore

try:
    import pyarrow  # noqa: F401
    _HAS_PARQUET = True
except ImportError:  # pragma: no cover
    _HAS_PARQUET = False


# --------------------------------------------------------------------------
# JSON 序列化
# --------------------------------------------------------------------------
def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def write_json(obj: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


# --------------------------------------------------------------------------
# 主要輸出
# --------------------------------------------------------------------------
def dataset_dir(out_root: str, dataset: str, protocol: str = "") -> str:
    """
    輸出佈局：data/processed/<dataset>/<protocol>/

    切分協定進入路徑，是因為同一個資料集在 oot 與 random 兩種協定下產生的
    splits、snapshots、prior 全都不同，混在同一個目錄裡會讓下游無從分辨
    自己讀到的是哪一種 —— 而兩者的差異正是實驗要比較的東西。
    """
    d = os.path.join(out_root, dataset, protocol) if protocol else os.path.join(out_root, dataset)
    os.makedirs(os.path.join(d, "snapshots"), exist_ok=True)
    return d


def write_nodes(G: CanonicalGraph, out_dir: str, write_parquet: bool = True) -> str:
    """canonical_nodes：canonical id、原始 id、標籤、birth time、split。"""
    n = G.num_nodes
    cols = {
        "canonical_node_id": np.arange(n, dtype=np.int64),
        "original_node_id": (G.original_node_id if G.original_node_id is not None
                             else np.arange(n, dtype=np.int64)),
        "label": G.label if G.label is not None else np.full(n, -1, dtype=np.int8),
        "label_raw": G.label_raw if G.label_raw is not None else np.full(n, -1, dtype=np.int64),
        "is_supervisable": G.supervisable_mask(),
    }
    if G.birth_time is not None:
        cols["birth_time"] = G.birth_time
    if G.node_time is not None:
        cols["node_time"] = G.node_time
    if G.split is not None:
        cols["split"] = G.split

    npz_path = os.path.join(out_dir, "canonical_nodes.npz")
    np.savez_compressed(npz_path, **cols)

    if write_parquet and _HAS_PARQUET and pd is not None:
        pq_path = os.path.join(out_dir, "canonical_nodes.parquet")
        pd.DataFrame(cols).to_parquet(pq_path, index=False)
        return pq_path
    return npz_path


def write_edges(G: CanonicalGraph, out_dir: str, write_parquet: bool = True,
                parquet_max_rows: int = 25_000_000) -> str:
    """canonical_edges：structure-of-arrays 為權威格式。"""
    m = G.num_edges
    cols: Dict[str, np.ndarray] = {
        "edge_src": G.edge_src if m else np.zeros(0, dtype=np.int32),
        "edge_dst": G.edge_dst if m else np.zeros(0, dtype=np.int32),
        "edge_type": G.edge_type if m else np.zeros(0, dtype=np.int16),
        "edge_weight": G.edge_weight if m else np.zeros(0, dtype=np.float32),
    }
    if G.edge_time is not None:
        cols["edge_time"] = G.edge_time

    npz_path = os.path.join(out_dir, "canonical_edges.npz")
    np.savez(npz_path, **cols)  # 邊表不壓縮：下游以 mmap 讀取的機會較高

    if write_parquet and _HAS_PARQUET and pd is not None and m <= parquet_max_rows:
        pq_path = os.path.join(out_dir, "canonical_edges.parquet")
        frame = dict(cols)
        frame["edge_id"] = np.arange(m, dtype=np.int64)
        pd.DataFrame(frame).to_parquet(pq_path, index=False)
        return pq_path
    return npz_path


def write_features(G: CanonicalGraph, out_dir: str,
                   feature_names: List[str], feature_kinds: List[str],
                   provenance: List[str]) -> str:
    path = os.path.join(out_dir, "features.npz")
    np.savez_compressed(
        path,
        X=G.feature_array(),
        feature_names=np.array(feature_names, dtype=object),
        feature_kinds=np.array(feature_kinds, dtype=object),
        feature_provenance=np.array(provenance, dtype=object),
    )
    return path


def write_labels(G: CanonicalGraph, out_dir: str) -> str:
    path = os.path.join(out_dir, "labels.npy")
    np.save(path, G.label)
    return path


def write_splits(G: CanonicalGraph, out_dir: str, split_meta: Dict[str, Any]) -> str:
    """
    splits.npz 同時輸出 split 陣列與 m_train。
    m_train 是 Methodology §III-B 第四道洩漏閘門 (label propagation leakage) 的
    唯一合法來源；graph layer 的 phi_7 與 IV-A 的判別特徵剖析都必須讀它。
    """
    path = os.path.join(out_dir, "splits.npz")
    payload: Dict[str, Any] = {
        "split": G.split,
        "m_train": (G.split == 0),
        "split_protocol": np.array(split_meta.get("protocol", "unknown"), dtype=object),
    }
    if G.birth_time is not None:
        payload["birth_time"] = G.birth_time
    for k in ("T_warm", "T_train", "T_val", "T_test"):
        if split_meta.get(k) is not None:
            payload[k] = np.array(split_meta[k])
    if "official_split_indices" in G.extra:
        for name, idx in G.extra["official_split_indices"].items():
            payload[f"official_{name}"] = idx
    np.savez_compressed(path, **payload)
    return path


def write_snapshot(snapshot, out_dir: str) -> str:
    """單一 phase 的 PIT snapshot (CSR + csr_to_edge)。"""
    path = os.path.join(out_dir, "snapshots", f"{snapshot.phase}.npz")
    payload = {
        "indptr": snapshot.csr.indptr,
        "indices": snapshot.csr.indices,
        "data": snapshot.csr.data,
        "shape": np.array(snapshot.csr.shape, dtype=np.int64),
        "csr_to_edge": snapshot.csr_to_edge,
        "multiplicity": snapshot.multiplicity,
        "phase": np.array(snapshot.phase, dtype=object),
        "cutoff": np.array(-1 if snapshot.cutoff is None else snapshot.cutoff),
        "kind": np.array(snapshot.kind, dtype=object),
        "edge_ids": snapshot.edge_ids,
    }
    for rel_name, csr in (snapshot.per_relation or {}).items():
        safe = rel_name.replace("/", "_")
        payload[f"rel::{safe}::indptr"] = csr.indptr
        payload[f"rel::{safe}::indices"] = csr.indices
        payload[f"rel::{safe}::data"] = csr.data
    np.savez_compressed(path, **payload)
    return path


def load_snapshot_csr(path: str):
    """讀回 snapshot 的 union CSR (graph layer 的入口)。"""
    import scipy.sparse as sp
    z = np.load(path, allow_pickle=True)
    shape = tuple(int(x) for x in z["shape"])
    csr = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
    return csr, z


# --------------------------------------------------------------------------
# 一次寫出全部
# --------------------------------------------------------------------------
def write_all(G: CanonicalGraph,
              snapshots: Dict[str, Any],
              report: Dict[str, Any],
              out_root: str,
              feature_names: List[str],
              feature_kinds: List[str],
              feature_provenance: List[str],
              split_meta: Dict[str, Any],
              write_parquet: bool = True) -> Dict[str, str]:
    d = dataset_dir(out_root, report["dataset"], report.get("split", {}).get("protocol", ""))
    paths = {
        "nodes": write_nodes(G, d, write_parquet),
        "edges": write_edges(G, d, write_parquet),
        "features": write_features(G, d, feature_names, feature_kinds, feature_provenance),
        "labels": write_labels(G, d),
        "splits": write_splits(G, d, split_meta),
    }
    for phase in PHASES:
        if phase in snapshots:
            paths[f"snapshot_{phase}"] = write_snapshot(snapshots[phase], d)
    report["artifacts"] = paths
    report_path = os.path.join(d, "ingestion_report.json")
    write_json(report, report_path)
    paths["report"] = report_path
    return paths
