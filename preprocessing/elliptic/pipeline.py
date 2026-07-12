"""
preprocessing/elliptic/pipeline.py — Elliptic 資料準備管線
================================================================
原位於 experiments/data_pipeline_elliptic.py，2026-07-12 移入
preprocessing/elliptic/（見 CLAUDE.md §18.12）。
與 experiments/data_pipeline.py (DGraph) 暴露完全相同的屬性介面，
讓 DS6x-9x 引擎/objective/trainer 與 run_elliptic.py 直接重用：

    X_train / y_train / X_val / y_val / X_test / y_test
    train_mask / val_mask / test_mask / split_mask
    train_node_indices / edge_rows / edge_cols
    X_raw_for_edges / labels / node_birth_times / num_nodes / config

差異點（相對 DGraph pipeline）：
  1. Elliptic 特徵無缺失值、已標準化（有正有負）
     → cosine 可以出現「真正的負值」，FeatureCosineInferrer 在這裡
       才第一次被真正測試（DGraph 非負特徵使 cosine ∈ [0,1]，見 CLAUDE.md §4.1）。
  2. 鄰居特徵擴增只作用在前 93 維 local features（後 72 維官方已聚合過）。
  3. 無 -1 → NaN 轉換需求。
"""

import yaml
import numpy as np

from utils.DS32_data_splitter import TemporalDataSplitter
from utils.DS50_neighbor_features import build_neighbor_features
import pandas as pd

from .loader import EllipticLoader, N_LOCAL_FEATURES


class EllipticDataPipeline:
    """一次性資料準備（Elliptic）。呼叫 .load() 後屬性可用。"""

    def __init__(self, config_path: str = 'configs/elliptic.yaml') -> None:
        self.config_path = config_path
        self._loaded = False

    def load(self) -> 'EllipticDataPipeline':
        if self._loaded:
            return self
        print("啟動 Elliptic 資料載入管線...")
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # ── 載入原始資料（base 模板方法：load → sort → getters → audit） ──
        loader = EllipticLoader(self.config)
        loader.execute_pipeline()

        X = loader.get_node_features()
        y = loader.get_labels()
        node_birth_times = loader._node_birth_times
        edge_rows, edge_cols, _ = loader.get_edges()
        num_nodes = len(y)

        # ── 切分遮罩（label propagation 需要先算 train_mask） ──────
        print("計算 OOT 切分遮罩...")
        splitter = TemporalDataSplitter(self.config)
        split_mask = splitter.generate_split_mask(
            labels=y, node_birth_times=node_birth_times
        )
        train_mask_for_features = (split_mask == 0).values

        # ── raw 特徵給邊推斷（全 165 維，標準化特徵 → cosine 有真負值） ──
        X_raw_for_edges = X.values.astype(np.float32).copy()

        # ── 鄰居特徵擴增：只聚合前 93 維 local features ─────────────
        X_local = X.iloc[:, :N_LOCAL_FEATURES]
        X_aug_local = build_neighbor_features(
            X_local, edge_rows, edge_cols, num_nodes,
            train_mask=train_mask_for_features,
            y=y,
        )
        nbr_only = X_aug_local.iloc[:, N_LOCAL_FEATURES:]   # 只取擴增出來的欄位
        X = pd.concat([X, nbr_only], axis=1)
        print(f"  最終特徵維度: {X.shape[1]} (165 官方 + {nbr_only.shape[1]} 鄰居擴增)")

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

        self.X_full           = X
        self.X_raw_for_edges  = X_raw_for_edges
        self.labels           = y
        self.node_birth_times = node_birth_times
        self.edge_rows        = edge_rows
        self.edge_cols        = edge_cols
        self.num_nodes        = num_nodes
        self.split_mask       = split_mask

        self._sanity_check()
        self._loaded = True
        return self

    def _sanity_check(self) -> None:
        print(f"\n✅ Elliptic 資料準備完成")
        print(f"  Train: {len(self.y_train):,} | "
              f"Val: {len(self.y_val):,} | "
              f"Test: {len(self.y_test):,}")
        print(f"  詐騙率 Train: {self.y_train.mean()*100:.2f}%  "
              f"Val: {self.y_val.mean()*100:.2f}%  "
              f"Test: {self.y_test.mean()*100:.2f}%")
        if len(self.y_train) == 0 or len(self.y_val) == 0 or len(self.y_test) == 0:
            raise RuntimeError("有切分為空，請檢查 configs/elliptic.yaml 的 temporal_splits")
        if self.y_test.sum() == 0:
            raise RuntimeError("測試集沒有任何詐騙樣本，請檢查切分邏輯。")
