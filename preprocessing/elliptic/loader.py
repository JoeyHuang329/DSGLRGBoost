"""
preprocessing/elliptic/loader.py — Elliptic (Bitcoin) 資料集載入器
======================================================
第二資料集（CLAUDE.md §15 Phase 4 / §18）。原位於 data_loaders/elliptic_loader.py，
2026-07-12 移入 preprocessing/elliptic/（見 CLAUDE.md §18.12）。
與 DGraphFinLoader 同一契約（BaseTemporalGraphLoader），
使 TemporalDataSplitter / DS50 / DS6x-9x 全部直接重用。

資料格式（data/raw/elliptic/）：
    elliptic_txs_features.csv   無 header；col0=txId, col1=time_step(1~49),
                                之後 165 維（前 93 維 local + 後 72 維 aggregated）
    elliptic_txs_classes.csv    header: txId,class；'1'=illicit, '2'=licit, 'unknown'
    elliptic_txs_edgelist.csv   header: txId1,txId2（付款流向，同 time step 內）

標籤映射（對齊 DGraph 慣例，讓 DS32/DS71 的 isin([0,1]) 直接可用）：
    illicit ('1')  → 1（詐騙）
    licit   ('2')  → 0（正常）
    unknown        → -1（無標籤，切分時被忽略，但參與圖結構與鄰居特徵）

時間語意：
    節點誕生時間 = 該交易的 time_step（1~49，每步約兩週）。
    節點按誕生時間重排（與 DGraph 相同的單調 id 佈局），邊時間 = 兩端 time_step 取 max。
    注意 time_step 本身「不」放進特徵（OOT 設定下會讓模型直接記住時間）。
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Any

from data_loaders.base_loader import BaseTemporalGraphLoader

N_LOCAL_FEATURES = 93   # 前 93 維為 local features（不含 time_step）


class EllipticLoader(BaseTemporalGraphLoader):
    """Elliptic Bitcoin 交易圖載入器。"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.raw_data_dir = (
            self.config.get('raw_data_dir')
            or self.config.get('dataset', {}).get('raw_data_dir')
            or 'data/raw/elliptic'
        )
        self._raw_nodes = pd.DataFrame()
        self._raw_edges = pd.DataFrame()
        self._node_birth_times: np.ndarray = np.array([])

    # ── 契約 1：載入 ─────────────────────────────────────────────────
    def load_raw_data(self) -> None:
        print(f"\n[Elliptic] 載入原始資料: {self.raw_data_dir}")
        f_feat  = os.path.join(self.raw_data_dir, 'elliptic_txs_features.csv')
        f_cls   = os.path.join(self.raw_data_dir, 'elliptic_txs_classes.csv')
        f_edge  = os.path.join(self.raw_data_dir, 'elliptic_txs_edgelist.csv')
        for f in (f_feat, f_cls, f_edge):
            if not os.path.exists(f):
                raise FileNotFoundError(f"找不到檔案：{f}")

        n_feat_total = 165
        col_names = ['txId', 'time_step'] + [f'feat_{i}' for i in range(n_feat_total)]
        feats = pd.read_csv(f_feat, header=None, names=col_names,
                            dtype={0: np.int64, 1: np.int16})
        # 特徵降階 float32
        for c in col_names[2:]:
            feats[c] = feats[c].astype(np.float32)

        classes = pd.read_csv(f_cls, dtype={'txId': np.int64, 'class': str})
        label_map = {'1': 1, '2': 0, 'unknown': -1}
        classes['label'] = classes['class'].map(label_map)
        if classes['label'].isna().any():
            bad = classes.loc[classes['label'].isna(), 'class'].unique()
            raise ValueError(f"classes.csv 出現未知類別值：{bad}")
        classes['label'] = classes['label'].astype(np.int8)

        self._raw_nodes = feats.merge(
            classes[['txId', 'label']], on='txId', how='left'
        )
        self._raw_nodes['label'] = self._raw_nodes['label'].fillna(-1).astype(np.int8)

        self._raw_edges = pd.read_csv(f_edge, dtype=np.int64)
        self._raw_edges.columns = ['txId1', 'txId2']

        print(f"  節點: {len(self._raw_nodes):,}  邊: {len(self._raw_edges):,}")
        lab = self._raw_nodes['label']
        n_pos, n_neg = int((lab == 1).sum()), int((lab == 0).sum())
        print(f"  illicit: {n_pos:,}  licit: {n_neg:,}  unknown: {int((lab == -1).sum()):,}"
              f"  (labeled 詐騙率 {n_pos / max(n_pos + n_neg, 1):.2%})")

    # ── 契約 2：時序單調排序 + 重映射 ───────────────────────────────
    def enforce_time_sorting(self) -> None:
        print("[Elliptic] 節點時序重排 + 邊重映射...")
        # 按 time_step 穩定排序（與 DGraph 相同佈局：node id 隨時間單調）
        self._raw_nodes = self._raw_nodes.sort_values(
            'time_step', kind='mergesort'
        ).reset_index(drop=True)

        num_nodes = len(self._raw_nodes)
        self.config.setdefault('dataset', {})['total_nodes'] = num_nodes

        # txId → new id 映射
        id_map = pd.Series(
            np.arange(num_nodes, dtype=np.int64),
            index=self._raw_nodes['txId'].values,
        )
        src = self._raw_edges['txId1'].map(id_map)
        dst = self._raw_edges['txId2'].map(id_map)
        if src.isna().any() or dst.isna().any():
            n_bad = int(src.isna().sum() + dst.isna().sum())
            raise ValueError(f"edgelist 有 {n_bad} 個 txId 不在 features 中，資料不完整")

        birth = self._raw_nodes['time_step'].values.astype(np.int32)
        self._node_birth_times = birth
        if not np.all(np.diff(self._node_birth_times) >= 0):
            raise ValueError("嚴重錯誤：重排後節點誕生時間非單調遞增！")

        # 邊時間 = 兩端誕生時間取 max（Elliptic 中兩端同 step，max 僅為保險）
        src = src.values.astype(np.int32)
        dst = dst.values.astype(np.int32)
        edge_ts = np.maximum(birth[src], birth[dst])

        self._raw_edges = pd.DataFrame({
            'source': src, 'target': dst, 'timestamp': edge_ts,
        }).sort_values('timestamp', kind='mergesort').reset_index(drop=True)

        # 孤立節點紀錄（無任何邊的交易）
        orphan_mask = np.ones(num_nodes, dtype=bool)
        orphan_mask[np.unique(np.concatenate([src, dst]))] = False
        self._raw_nodes['is_orphan'] = orphan_mask
        print(f"  孤立節點佔比: {orphan_mask.mean():.2%}"
              f"  時間跨度: step {birth.min()} ~ {birth.max()}")

    # ── 契約 3~5：getters ────────────────────────────────────────────
    def get_node_features(self) -> pd.DataFrame:
        """165 維特徵；txId / time_step / label / is_orphan 皆不進特徵。"""
        drop_cols = [c for c in ('txId', 'time_step', 'label', 'is_orphan')
                     if c in self._raw_nodes.columns]
        return self._raw_nodes.drop(columns=drop_cols)

    def get_temporal_edges(self) -> pd.DataFrame:
        return self._raw_edges

    def get_labels(self) -> pd.Series:
        return self._raw_nodes['label']

    def get_edges(self):
        """與 DGraphFinLoader 相同介面：rows, cols, 全 +1 權重。"""
        edge_rows    = self._raw_edges['source'].values.astype(np.int32)
        edge_cols    = self._raw_edges['target'].values.astype(np.int32)
        edge_weights = np.ones(len(edge_rows), dtype=np.float32)
        return edge_rows, edge_cols, edge_weights
