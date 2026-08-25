"""
experiments/data_pipeline.py — 一次性資料準備管線
==================================================
所有 experiments 共用的資料載入 + 特徵工程 + OOT 切分。
回傳一個 DataPipeline 物件，所有後續實驗從同一份資料起跑。

關鍵設計：X_raw_for_edges 在鄰居特徵擴增「之前」就先抓住，
給 FeatureCosineInferrer 用（避免擴增特徵跟邊結構形成迴圈）。
"""

import yaml
import numpy as np
import pandas as pd
from typing import Optional

from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DS32_data_splitter import TemporalDataSplitter
from utils.DS50_neighbor_features import build_neighbor_features


class DataPipeline:
    """
    一次性資料準備。
    呼叫 .load() 後屬性可用：
        X_train / y_train / X_val / y_val / X_test / y_test
        train_mask / val_mask / test_mask  (pd.Series of bool)
        train_node_indices                 (np.ndarray of global indices)
        edge_rows / edge_cols
        X_raw_for_edges                    (原始 17 維，給邊推斷用)
        labels                             (y, pd.Series)
        node_birth_times                   (np.ndarray)
        num_nodes                          (int)
        config                             (dict, 從 yaml 載入)
    """

    def __init__(self, config_path: str = 'configs/dgraph_fin.yaml') -> None:
        self.config_path = config_path
        self._loaded = False

    def load(self) -> 'DataPipeline':
        if self._loaded:
            return self
        print("啟動資料載入管線...")
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # ── 載入原始資料 ────────────────────────────────────────────
        loader = DGraphFinLoader(self.config)
        loader.execute_pipeline()

        X = loader.get_node_features()
        y = loader.get_labels()
        node_birth_times = loader._node_birth_times
        X = X.replace(-1, np.nan)
        print(f"NaN 比例（轉換後）: {X.isna().mean().mean():.2%}")

        edge_rows, edge_cols, _ = loader.get_edges()
        num_nodes = len(y)

        # ── 切分遮罩（在特徵工程前，因 label propagation 需要） ────
        print("計算 OOT 切分遮罩...")
        splitter = TemporalDataSplitter(self.config)
        split_mask = splitter.generate_split_mask(
            labels=y, node_birth_times=node_birth_times
        )
        train_mask_for_features = (split_mask == 0).values

        # ── 抓 raw 特徵（in fillna form）給邊推斷用 ────────────────
        X_raw_for_edges = X.fillna(0).values.astype(np.float32).copy()

        # ── 鄰居特徵擴增 ────────────────────────────────────────────
        X = build_neighbor_features(
            X, edge_rows, edge_cols, num_nodes,
            train_mask=train_mask_for_features,
            y=y,
        )

        # ── 三集切片 ────────────────────────────────────────────────
        train_mask = split_mask == 0
        val_mask   = split_mask == 1
        test_mask  = split_mask == 2

        self.X_train = X[train_mask]; self.y_train = y[train_mask]
        self.X_val   = X[val_mask];   self.y_val   = y[val_mask]
        self.X_test  = X[test_mask];  self.y_test  = y[test_mask]

        self.train_mask = train_mask
        self.val_mask   = val_mask
        self.test_mask  = test_mask
        self.train_node_indices = np.where(train_mask)[0]

        # 對外暴露
        self.X_full           = X
        self.X_raw_for_edges  = X_raw_for_edges
        self.labels           = y
        self.node_birth_times = node_birth_times
        self.edge_rows        = edge_rows
        self.edge_cols        = edge_cols
        self.num_nodes        = num_nodes
        self.split_mask       = split_mask

        # ── 健康檢查 ────────────────────────────────────────────────
        self._sanity_check()
        self._loaded = True
        return self

    def _sanity_check(self) -> None:
        print(f"\n✅ 資料準備完成")
        print(f"  Train: {len(self.y_train):,} | "
              f"Val: {len(self.y_val):,} | "
              f"Test: {len(self.y_test):,}")
        print(f"  詐騙率 Train: {self.y_train.mean()*100:.3f}%  "
              f"Val: {self.y_val.mean()*100:.3f}%  "
              f"Test: {self.y_test.mean()*100:.3f}%")
        if self.y_test.mean() < 0.001:
            raise RuntimeError(
                f"測試集詐騙率極低 ({self.y_test.mean()*100:.4f}%)，"
                f"請檢查 TemporalDataSplitter 切分邏輯。"
            )
