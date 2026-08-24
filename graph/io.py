"""
graph/io.py
===========
Graph layer 與 ingestion 層之間的唯一介面。

契約（由 ingestion_report.json 的 graph_layer_interface 欄位定義）：

* 讀 features.npz:X、labels.npy、splits.npz:{split, m_train}、snapshots/<phase>.npz
* snapshot CSR 的 data 全為 1.0，本層負責寫入 signed weight
* m_train 是 label-derived 資訊的唯一合法來源，且同一個遮罩套用於三個 phase
* L_tilde 只由 operator_phase（預設 train）的快照建立，全程 read-only
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import scipy.sparse as sp

from data.canonical.io import write_json  # noqa: F401  (統一 JSON 序列化)


@dataclass
class IngestionArtifacts:
    dataset: str
    X: np.ndarray
    feature_names: List[str]
    labels: np.ndarray
    split: np.ndarray
    m_train: np.ndarray
    snapshots: Dict[str, sp.csr_matrix]
    snapshot_meta: Dict[str, Dict[str, Any]]
    report: Dict[str, Any]
    protocol: str = ""

    @property
    def num_nodes(self) -> int:
        return int(self.X.shape[0])


def load_ingestion(processed_root: str, dataset: str,
                   phases: tuple = ("train", "val", "test"),
                   protocol: str = "") -> IngestionArtifacts:
    d = os.path.join(processed_root, dataset, protocol) if protocol \
        else os.path.join(processed_root, dataset)
    if not os.path.isdir(d):
        raise FileNotFoundError(
            f"找不到 ingestion 產物目錄 {d}。請先執行：\n"
            f"  python -m data.run_ingestion --dataset {dataset} "
            f"--split-protocol {protocol or 'oot'}")

    fz = np.load(os.path.join(d, "features.npz"), allow_pickle=True)
    X = fz["X"]
    feature_names = [str(s) for s in fz["feature_names"]]

    labels = np.load(os.path.join(d, "labels.npy"))

    sz = np.load(os.path.join(d, "splits.npz"), allow_pickle=True)
    split = sz["split"]
    if "m_train" in sz.files:
        m_train = sz["m_train"].astype(bool)
    else:  # 舊版產物的相容路徑
        m_train = split == 0
    # 這條斷言守的是第四道洩漏閘門：graph layer 不得自行重算 split
    if not np.array_equal(m_train, split == 0):
        raise AssertionError("splits.npz 的 m_train 與 split==train 不一致，"
                             "label-derived 資訊的來源已不可信。")

    snapshots: Dict[str, sp.csr_matrix] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    for phase in phases:
        p = os.path.join(d, "snapshots", f"{phase}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        shape = tuple(int(v) for v in z["shape"])
        csr = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
        csr.sort_indices()
        if csr.nnz and not np.all(csr.data == 1.0):
            raise AssertionError(
                f"{phase} 快照的權重不全為 1.0：ingestion 契約被破壞，"
                f"signed weight 可能已被寫入兩次。")
        snapshots[phase] = csr
        meta[phase] = {
            "kind": str(z["kind"]),
            "cutoff": int(z["cutoff"]),
            "nnz": int(csr.nnz),
            "edges_in_snapshot": int(z["edge_ids"].size),
            "has_per_relation": any(k.startswith("rel::") for k in z.files),
        }

    report_path = os.path.join(d, "ingestion_report.json")
    report = {}
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

    if X.shape[0] != labels.shape[0]:
        raise AssertionError("features 與 labels 列數不一致。")

    return IngestionArtifacts(dataset=dataset, X=X, feature_names=feature_names,
                              labels=labels, split=split, m_train=m_train,
                              snapshots=snapshots, snapshot_meta=meta, report=report,
                              protocol=protocol)


# --------------------------------------------------------------------------
def graph_dir(out_root: str, dataset: str, protocol: str = "") -> str:
    d = os.path.join(out_root, dataset, protocol) if protocol else os.path.join(out_root, dataset)
    os.makedirs(os.path.join(d, "descriptors"), exist_ok=True)
    os.makedirs(os.path.join(d, "signed"), exist_ok=True)
    return d


def write_signed_weights(sw, out_dir: str) -> str:
    """
    只存 data 與 expert mask：indices / indptr 與 ingestion 的快照完全共用，
    重複儲存會產生兩份可能不同步的結構真相。
    """
    path = os.path.join(out_dir, "signed", f"{sw.phase}.npz")
    np.savez_compressed(
        path,
        weights=sw.weights,
        expert_mask=sw.expert_mask,
        phase=np.array(sw.phase, dtype=object),
        nnz=np.array(sw.nnz),
        structure_source=np.array(f"snapshots/{sw.phase}.npz", dtype=object),
    )
    return path


def write_operator(op, out_dir: str, name: str = "operator",
                   fingerprint: str = "") -> str:
    """
    name='operator' 為 signed 運算子；name='operator_unsigned' 為 |W| 對照組。
    對照組必須落地，否則 w/o signs 這個 arm 在 Phase 4 會被迫在模型層重建，
    而那就不再是「一行介入」了。
    """
    L = op.L_tilde
    path = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(
        path,
        indptr=L.indptr, indices=L.indices, data=L.data,
        shape=np.array(L.shape, dtype=np.int64),
        d_bar=op.d_bar.astype(np.float32),
        s=op.s.astype(np.float32),
        kappa=op.kappa.astype(np.float32),
        fingerprint=np.array(fingerprint, dtype=object),
    )
    return path


def load_operator(path: str):
    z = np.load(path, allow_pickle=True)
    shape = tuple(int(v) for v in z["shape"])
    L = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
    meta = {"d_bar": z["d_bar"], "s": z["s"], "kappa": z["kappa"],
            "fingerprint": str(z["fingerprint"]) if "fingerprint" in z.files else ""}
    return L, meta


# --------------------------------------------------------------------------
# Phase 3：描述子
# --------------------------------------------------------------------------
def write_descriptors(desc, out_dir: str) -> str:
    path = os.path.join(out_dir, "descriptors", f"{desc.phase}.npz")
    np.savez_compressed(
        path,
        Phi=desc.Phi,
        names=np.array(list(desc.names), dtype=object),
        phase=np.array(desc.phase, dtype=object),
    )
    return path


def load_descriptors(graph_root: str, dataset: str, protocol: str, phase: str):
    path = os.path.join(graph_root, dataset, protocol, "descriptors", f"{phase}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到描述子 {path}。請先執行：\n"
            f"  python -m graph.run_descriptors --dataset {dataset} --protocol {protocol}")
    z = np.load(path, allow_pickle=True)
    return z["Phi"], [str(s) for s in z["names"]]


def load_signed_snapshot(processed_root: str, graph_root: str, dataset: str,
                         protocol: str, phase: str):
    """
    把 ingestion 的結構與 graph layer 的權重接回一個 CSR。

    結構與權重分開儲存是刻意的：signed/<phase>.npz 只存 data，
    indices / indptr 一律引用 ingestion 的快照，避免出現兩份可能不同步的結構真相。
    """
    sp_path = os.path.join(processed_root, dataset, protocol, "snapshots", f"{phase}.npz")
    w_path = os.path.join(graph_root, dataset, protocol, "signed", f"{phase}.npz")
    zs = np.load(sp_path, allow_pickle=True)
    zw = np.load(w_path, allow_pickle=True)
    shape = tuple(int(v) for v in zs["shape"])
    weights = zw["weights"]
    if weights.shape[0] != zs["indices"].shape[0]:
        raise AssertionError(
            f"{phase}: signed 權重長度 {weights.shape[0]} 與快照結構 "
            f"{zs['indices'].shape[0]} 不符 —— 兩者已經不同步，請重跑 graph layer。")
    W = sp.csr_matrix((weights, zs["indices"], zs["indptr"]), shape=shape)
    meta = {"edge_ids": zs["edge_ids"], "csr_to_edge": zs["csr_to_edge"],
            "kind": str(zs["kind"]), "cutoff": int(zs["cutoff"])}
    return W, meta


def load_canonical_edges(processed_root: str, dataset: str, protocol: str):
    """讀回 SoA 邊表（供關係型別稽核使用）。"""
    path = os.path.join(processed_root, dataset, protocol, "canonical_edges.npz")
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}
