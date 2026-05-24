# 檔案位置：./models/gnn_temporal_datamodule.py
#
# ════════════════════════════════════════════════════════════════════════════════
#  GNN Temporal DataModule — 把 train_v3 的 OOT/PIT 紀律「原封不動」搬給 GNN baseline
# ════════════════════════════════════════════════════════════════════════════════
#
#  本模組是 GCN / GraphSAGE 與既有 DSGLRGBoost 管線之間的「資料一致性橋樑」。
#  它確保 GNN baseline 看到的是與 train_c1 / train_v3 **位元級相同** 的：
#     1. 節點切分  V_train / V_val / V_test（依 node birth time，§3.2.2）
#     2. PIT 快照  G^(T_train) ⊆ G^(T_val) ⊆ G^(T_test)（phase-end cutoff，§3.2.3）
#
#  兩種訊息傳遞 regime（以 setting 參數切換）
#  ─────────────────────────────────────────────────────────────────
#    setting='pit_inductive'（預設，與我方主方法對齊、零穿越）
#       train 前傳 → G^(T_train)；val 前傳 → G^(T_val)；test 前傳 → G^(T_test)。
#       任一階段的 message passing 都只看「該階段合法的歷史邊」，未來邊被物理截斷。
#
#    setting='transductive'（消融：重現原論文「全圖可見」的洩漏風險）
#       三階段一律在 full graph G^(T_test) 上前傳；節點標籤切分仍為時序。
#       這正是「天真套用原論文 transductive 設定」會發生的事 → 訊息會沿未來邊回流，
#       對 val/test 節點構成結構性穿越。提供此模式是為了「量化洩漏帶來多少虛高」，
#       作為支持本研究 PIT 紀律之必要性的對照證據。
#
#  特徵標準化
#  ─────────────────────────────────────────────────────────────────
#    z-score 的 mean/std 僅由 **train 節點** 估計（防止 val/test 分佈洩漏），
#    再套用到全體節點；NaN 以 train 欄位均值補（標準化後等價於 0）。
# ════════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import time
from typing import Dict, Any, Optional, Tuple

import numpy as np
import torch

from models.gnn_baselines import build_normalized_adjacency


# ──────────────────────────────────────────────────────────────────────────────
# 與 train_c1 對齊的資料載入 / 切分（優先重用；無 xgboost 環境則用內建等價實作）
# ──────────────────────────────────────────────────────────────────────────────

def _import_train_c1():
    """
    嘗試重用 train_c1 的 load_config / load_raw_data / build_oot_splits，保證與主管線
    完全一致。train_c1 於模組頂層 import xgboost；若該環境未安裝 xgboost（例如只想跑
    GNN baseline 的機器），則退回本檔案的內建等價實作（邏輯逐行對齊）。
    """
    try:
        from train_c1 import load_config, load_raw_data, build_oot_splits
        return load_config, load_raw_data, build_oot_splits, "train_c1"
    except Exception as e:  # noqa: BLE001  (xgboost / utils.DSL5 缺失皆走 fallback)
        print(f"[DataModule] 無法 import train_c1（{type(e).__name__}: {e}）；改用內建等價載入器。")
        return _load_config_builtin, _load_raw_data_builtin, _build_oot_splits_builtin, "builtin"


def _load_config_builtin(config_path: str) -> dict:
    import os
    import yaml
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _derive_node_birth_times_builtin(src_arr, dst_arr, edge_ts, total_nodes, warmup_placeholder):
    """等價於 train_c1._derive_node_birth_times。"""
    nbt = np.full(total_nodes, np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(nbt, src_arr, edge_ts)
    np.minimum.at(nbt, dst_arr, edge_ts)
    nbt[nbt == np.iinfo(np.int32).max] = warmup_placeholder
    return nbt.astype(np.int32)


def _load_raw_data_builtin(config: dict):
    """等價於 train_c1.load_raw_data，回傳 (X, y, node_birth_times, src, dst, edge_ts)。"""
    npz_path = config["dataset"]["raw_data_path"]
    total_nodes = config["dataset"]["total_nodes"]
    warmup_end = config["temporal_splits"]["warmup_end"]
    with np.load(npz_path) as data:
        X_raw = data["x"].astype(np.float32)
        y_raw = data["y"]
        edge_index_raw = data["edge_index"]
        edge_ts_raw = data["edge_timestamp"].astype(np.int32)
    if edge_index_raw.shape[0] == 2:
        src_arr = edge_index_raw[0].astype(np.int32)
        dst_arr = edge_index_raw[1].astype(np.int32)
    else:
        src_arr = edge_index_raw[:, 0].astype(np.int32)
        dst_arr = edge_index_raw[:, 1].astype(np.int32)
    nbt = _derive_node_birth_times_builtin(src_arr, dst_arr, edge_ts_raw, total_nodes, warmup_end)
    return X_raw, y_raw, nbt, src_arr, dst_arr, edge_ts_raw


def _build_oot_splits_builtin(config, y_global, node_birth_times):
    """等價於 train_c1.build_oot_splits。"""
    warmup_end = config["temporal_splits"]["warmup_end"]
    train_end = config["temporal_splits"]["train_end"]
    val_end = config["temporal_splits"]["val_end"]
    test_end = config["temporal_splits"]["test_end"]
    is_labeled = np.isin(y_global, [0, 1])
    train_mask = is_labeled & (node_birth_times > warmup_end) & (node_birth_times <= train_end)
    val_mask = is_labeled & (node_birth_times > train_end) & (node_birth_times <= val_end)
    test_mask = is_labeled & (node_birth_times > val_end) & (node_birth_times <= test_end)
    return np.where(train_mask)[0], np.where(val_mask)[0], np.where(test_mask)[0]


# ──────────────────────────────────────────────────────────────────────────────
# DataModule
# ──────────────────────────────────────────────────────────────────────────────

class TemporalGraphDataModule:
    """
    封裝 GNN baseline 所需的全部張量：
      x            : (N, F) float32，標準化後的節點特徵（device）。
      y            : (N,) long，原始標籤（0/1 為目標、2/3 為背景；loss 只在 mask 內計算）。
      masks        : {'train','val','test'} → 各為節點 ID 的 long 索引張量（device）。
      phase 快照   : 透過 build_phase_adjacency(phase, ...) 產生對應 PIT 階段的正規化稀疏鄰接。
    """

    PHASES = ("train", "val", "test")

    def __init__(
        self,
        X_global: np.ndarray,
        y_global: np.ndarray,
        node_birth_times: np.ndarray,
        src_arr: np.ndarray,
        dst_arr: np.ndarray,
        edge_ts: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        test_idx: np.ndarray,
        config: dict,
        setting: str = "pit_inductive",
        make_undirected: bool = True,
        binarize: bool = True,
        feature_clip: Optional[float] = None,
        device: Optional[torch.device] = None,
    ):
        assert setting in ("pit_inductive", "transductive"), f"未知 setting: {setting}"
        self.config = config
        self.setting = setting
        self.make_undirected = make_undirected
        self.binarize = binarize
        self.device = device or torch.device("cpu")
        self.total_nodes = int(config["dataset"]["total_nodes"])
        self.num_features = int(X_global.shape[1])

        ts = config["temporal_splits"]
        self._phase_end = {
            "train": int(ts["train_end"]),
            "val": int(ts["val_end"]),
            "test": int(ts["test_end"]),
        }

        # ── 特徵標準化（mean/std 僅由 train 節點估計）─────────────────────────
        self.x = self._standardize_features(X_global, train_idx, feature_clip).to(self.device)

        # ── 標籤與 mask ──────────────────────────────────────────────────────
        self.y = torch.from_numpy(np.asarray(y_global)).long().to(self.device)
        self.masks = {
            "train": torch.from_numpy(train_idx.astype(np.int64)).to(self.device),
            "val": torch.from_numpy(val_idx.astype(np.int64)).to(self.device),
            "test": torch.from_numpy(test_idx.astype(np.int64)).to(self.device),
        }

        # ── 邊（CPU 上持有；建鄰接時搬上 device）────────────────────────────
        self._src = torch.from_numpy(src_arr.astype(np.int64))
        self._dst = torch.from_numpy(dst_arr.astype(np.int64))
        self._ets = torch.from_numpy(edge_ts.astype(np.int64))

        self._report(train_idx, val_idx, test_idx)

    # ── 標準化 ────────────────────────────────────────────────────────────────
    def _standardize_features(self, X, train_idx, clip):
        X = np.asarray(X, dtype=np.float32)
        Xtr = X[train_idx]
        mean = np.nanmean(Xtr, axis=0)
        std = np.nanstd(Xtr, axis=0)
        std[std < 1e-8] = 1.0
        Xs = (X - mean) / std
        Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)  # NaN → 等價以 train 均值補
        if clip is not None:
            Xs = np.clip(Xs, -float(clip), float(clip))
        return torch.from_numpy(Xs.astype(np.float32))

    # ── PIT 快照邊（依 setting 切換 inductive / transductive）──────────────────
    def _phase_edge_index(self, phase: str) -> torch.Tensor:
        """回傳該階段 message passing 應使用之 edge_index (2, E)。"""
        if self.setting == "transductive":
            cutoff = self._phase_end["test"]            # 全圖 G^(T_test) → 結構性洩漏（消融用）
        else:
            cutoff = self._phase_end[phase]             # phase-end PIT cutoff（零穿越）
        mask = self._ets <= cutoff                       # τ(e) ≤ T_phase（含目標節點之全部歷史邊）
        ei = torch.stack([self._src[mask], self._dst[mask]], dim=0)
        return ei

    def build_phase_temporal_finder(self, phase: str, uniform: bool = False):
        """
        建立該 PIT 階段的時序鄰居查找器（TGAT 用）。與 build_phase_neighbor_store 共用同一套
        PIT 邊選取 (_phase_edge_index)，故 TGAT 所見之時序鄰域與 GCN/SAGE/CARE/PC-GNN 之
        快照「位元級對齊」。
          * 節點 ID 一律 +1（0 槽保留為 TGAT padding）；故 total_nodes+1 個槽。
          * 邊 ID 由 1 起編（0 槽為 padding 邊特徵零向量）。
          * make_undirected 在 build_neighbor_finder_from_edges 內以雙向插入實現（TGAT 原生無向）。
        回傳 (finder, num_edges)；num_edges 供建構零邊特徵矩陣 (E+1, F)。
        """
        from models.tgat import build_neighbor_finder_from_edges
        assert phase in self.PHASES
        ei = self._phase_edge_index(phase)                 # (2, E)，已依 setting 切 PIT
        src = ei[0].numpy().astype(np.int64) + 1           # +1 padding 偏移
        dst = ei[1].numpy().astype(np.int64) + 1
        E = src.shape[0]
        # 取該階段邊之時間戳（_phase_edge_index 之 mask 與此一致）
        if self.setting == "transductive":
            cutoff = self._phase_end["test"]
        else:
            cutoff = self._phase_end[phase]
        ets_mask = (self._ets <= cutoff).numpy()
        ts = self._ets.numpy()[ets_mask].astype(np.int64)
        assert ts.shape[0] == E, "邊時間戳與 phase 邊數不一致"
        eidx = np.arange(1, E + 1, dtype=np.int64)         # 邊 ID 由 1 起（0=padding）
        finder = build_neighbor_finder_from_edges(
            src, dst, ts, eidx, num_nodes_padded=self.total_nodes + 1, uniform=uniform
        )
        n_iso = self.total_nodes - len(np.unique(np.concatenate([src, dst]))) if E > 0 else self.total_nodes
        print(f"   [TGATFinder] phase={phase:<5} setting={self.setting:<13} "
              f"E={E:,} undirected_deg_entries={2*E:,} cut={cutoff} | padding_offset=+1")
        return finder, E

    def build_phase_neighbor_store(self, phase: str) -> "NeighborStore":
        """
        建立並回傳該 PIT 階段的「鄰接清單」(CSR) — 供 CARE-GNN 之鄰居取樣 / top-p 過濾使用。

        與 build_phase_adjacency 共用同一套 PIT 快照邊選取 (_phase_edge_index)，因此 CARE-GNN
        所見之 G^(T_phase) 與 GCN/GraphSAGE baseline、以及主方法 DSGLRGBoost **位元級一致**。
          * setting='pit_inductive' → 邊 τ≤T_phase（零穿越）
          * setting='transductive'  → 邊 τ≤T_test（全圖，消融洩漏對照）
        make_undirected / binarize 沿用建構參數；CSR 之每列鄰居自動去重且排序
        （scipy tocsr 會合併重複邊），等價於原 CARE-GNN 的 `set(adj_list[node])`。
        """
        assert phase in self.PHASES
        import scipy.sparse as sp
        t0 = time.perf_counter()
        ei = self._phase_edge_index(phase)
        row = ei[0].numpy()
        col = ei[1].numpy()
        if self.make_undirected:
            row, col = np.concatenate([row, col]), np.concatenate([col, row])
        N = self.total_nodes
        data = np.ones(row.shape[0], dtype=np.float32)
        # tocsr 會自動 sum_duplicates → 每列得到「去重且排序」之鄰居索引（與 set 語義一致）
        csr = sp.coo_matrix((data, (row, col)), shape=(N, N)).tocsr()
        store = NeighborStore(csr.indptr.astype(np.int64), csr.indices.astype(np.int64), N)
        dt = (time.perf_counter() - t0) * 1000
        nnz = int(csr.indices.shape[0])
        n_iso = int((np.diff(csr.indptr) == 0).sum())
        print(f"   [NbrStore] phase={phase:<5} setting={self.setting:<13} "
              f"raw_E={ei.size(1):,} undirected_nnz={nnz:,} 孤立節點={n_iso:,} "
              f"| {dt:.1f} ms")
        return store

    def build_phase_adjacency(self, phase: str, norm: str, add_self_loops: bool) -> torch.Tensor:
        """
        建立並回傳該 PIT 階段的正規化稀疏鄰接（已在 self.device 上）。
        norm / add_self_loops 由呼叫端依模型型別（model.expects_norm / expects_self_loops）給定。
        """
        assert phase in self.PHASES
        t0 = time.perf_counter()
        ei = self._phase_edge_index(phase)
        A = build_normalized_adjacency(
            ei,
            num_nodes=self.total_nodes,
            norm=norm,
            add_self_loops=add_self_loops,
            make_undirected=self.make_undirected,
            binarize=self.binarize,
            device=self.device,
        )
        dt = (time.perf_counter() - t0) * 1000
        print(f"   [Adj] phase={phase:<5} setting={self.setting:<13} "
              f"raw_E={ei.size(1):,} nnz={A._nnz():,} norm={norm} self_loops={add_self_loops} "
              f"| {dt:.1f} ms")
        return A

    # ── 報告 ──────────────────────────────────────────────────────────────────
    def _report(self, tr, va, te):
        def frac(idx):
            yy = np.asarray(self.y.cpu())[idx]
            n = len(idx)
            f = int((yy == 1).sum())
            return n, f, (f / n * 100 if n else 0.0)
        print("\n" + "=" * 70)
        print(f" [GNN DataModule] setting={self.setting} | undirected={self.make_undirected} | "
              f"binarize={self.binarize}")
        print("=" * 70)
        print(f"  * |V|={self.total_nodes:,} | F={self.num_features} | device={self.device}")
        for name, idx in [("Train", tr), ("Val", va), ("Test", te)]:
            n, f, r = frac(idx)
            ce = self._phase_end[name.lower()]
            print(f"  * {name:<5}: {n:>9,} 節點 | 詐騙 {f:>6,} ({r:.2f}%) | "
                  f"快照 G^({ce}) τ≤{ce}")
        print("=" * 70)

    @property
    def train_labels(self) -> torch.Tensor:
        """train 節點標籤（long, on device），供 class weight / focal 計算。"""
        return self.y[self.masks["train"]]

    # ── 便捷建構：直接從 config 建立（重用 train_c1 之載入與切分）──────────────
    @classmethod
    def from_config(
        cls,
        config_path: str,
        setting: str = "pit_inductive",
        make_undirected: bool = True,
        binarize: bool = True,
        feature_clip: Optional[float] = None,
        device: Optional[torch.device] = None,
    ) -> "TemporalGraphDataModule":
        load_config, load_raw_data, build_oot_splits, src = _import_train_c1()
        print(f"[DataModule] 切分 / 載入來源：{src}")
        config = load_config(config_path)
        X, y, nbt, s, d, ets = load_raw_data(config)
        tr, va, te = build_oot_splits(config, y, nbt)
        return cls(
            X_global=X, y_global=y, node_birth_times=nbt,
            src_arr=s, dst_arr=d, edge_ts=ets,
            train_idx=tr, val_idx=va, test_idx=te,
            config=config, setting=setting,
            make_undirected=make_undirected, binarize=binarize,
            feature_clip=feature_clip, device=device,
        )


# ──────────────────────────────────────────────────────────────────────────────
# NeighborStore — 輕量 CSR 鄰接清單（供 CARE-GNN 鄰居取樣）
# ──────────────────────────────────────────────────────────────────────────────

class NeighborStore:
    """
    以 CSR (indptr, indices) 表示之單關係鄰接清單，記憶體效率遠優於 dict-of-sets，
    於 370 萬節點規模下仍可常駐。介面對齊原 CARE-GNN 對 adj_lists 的使用方式：
        store[node]            → np.ndarray，該節點之鄰居 ID（已去重排序）
        store.neighbors(node)  → 同上
    對孤立節點回傳空陣列（CARE-GNN 層會將其鄰居嵌入以零向量處理）。
    """

    __slots__ = ("indptr", "indices", "num_nodes")

    def __init__(self, indptr: np.ndarray, indices: np.ndarray, num_nodes: int):
        self.indptr = indptr
        self.indices = indices
        self.num_nodes = int(num_nodes)

    def __getitem__(self, node: int) -> np.ndarray:
        s, e = self.indptr[node], self.indptr[node + 1]
        return self.indices[s:e]

    def neighbors(self, node: int) -> np.ndarray:
        return self.__getitem__(node)

    def degree(self, node: int) -> int:
        return int(self.indptr[node + 1] - self.indptr[node])

    def normalized_col_norm_sq(self, nodes: np.ndarray) -> np.ndarray:
        """
        PC-GNN 論文 Eq.(1) 的連通度項 ‖Â(:,v)‖²（Â = D^{-1/2} A D^{-1/2} 對稱正規化）。
        對二元無向 A：‖Â(:,v)‖² = Σ_{u∈N(v)} 1 / (deg(u)·deg(v))。
        回傳給定 nodes 之該值（孤立節點 → 0）。向量化計算，供 pick_step 使用。
        """
        deg_all = np.diff(self.indptr).astype(np.float64)          # (N,) 各節點度數
        deg_all_safe = np.where(deg_all > 0, deg_all, 1.0)
        out = np.zeros(len(nodes), dtype=np.float64)
        for i, v in enumerate(nodes):
            v = int(v)
            s, e = self.indptr[v], self.indptr[v + 1]
            dv = deg_all[v]
            if dv <= 0:
                continue
            nbr = self.indices[s:e]
            # Σ_u 1/(deg(u)·deg(v))；重複鄰居於建構時已合併，故每鄰居計一次
            out[i] = np.sum(1.0 / (deg_all_safe[nbr] * dv))
        return out
