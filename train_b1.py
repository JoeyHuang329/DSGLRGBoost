# 檔案位置：./train_b1.py  (專案根目錄)
#
# ════════════════════════════════════════════════════════════════════════════════
# B1：OOT + PIT 圖快照 + 歷史度數特徵增強之 XGBoost
# (XGBoost with OOT Splits, PIT Graph Snapshots & Historical Degree Features)
# ════════════════════════════════════════════════════════════════════════════════
#
# 研究定位 (Research Positioning)
# ──────────────────────────────
# 此腳本是 DSLRGBoost 的第一個 bottom-up 建構里程碑，定位在：
#
#   tabular_xgboost.py (Baseline A)                     ← 純 17 維孤立特徵
#         ↓ 本腳本增加的三個 feature 層
#   train_b1.py (Milestone B1)                          ← 本腳本
#     ├── [3.1.1] 嚴格 OOT 切分 (與 DSL3 整合驗證)
#     ├── [3.1.2] PIT 圖快照 + 稀疏矩陣遮罩 (DSL4 管線)
#     ├── [3.1.3] Burn-in 期動態拓樸閘門 (DSL4.4)
#     └── [3.2.1~3.2.3] 歷史度數特徵擴增 (in/out/total degree 3維)
#         → 最終輸入維度：17 + 3 = 20 維
#
#   未來的 train_b2.py (Milestone B2)                   ← 下一步
#     └── 加入 Signed Graph Laplacian 正則化損失函數 (DSL5, DSL6, DSL7, DSL8)
#
# 核心工程設計
# ──────────────────────────────
# 1. 圖感知特徵引入策略 (Graph-Aware Feature Injection)：
#    不修改 XGBoost 的損失函數，而是將 PIT 快照下計算出的歷史度數特徵
#    (hist_in_degree, hist_out_degree, hist_total_degree) append 到 X 矩陣。
#    這樣 GBDT 的 Sparsity-Aware Split Finder 能自動挖掘度數的非線性決策邊界。
#
# 2. 嚴格 PIT 防穿越設計：
#    - 訓練集：使用 T <= train_end 的歷史快照計算度數
#    - 驗證集：使用 T <= train_end 的相同快照（訓練期結束時的靜態觀點）
#    - 測試集：使用 T <= val_end 的快照（驗證期結束時的靜態觀點）
#    確保每個集合在特徵計算時都不使用未來的邊界資訊。
#
# 3. Burn-in 閘門行為：
#    對於出生在 burn-in 期（T <= warmup_end）內的節點，其度數特徵填 0
#    而非用全局快照計算（因此不會發生拓樸提前洩漏）。
#
# 4. 評估對齊：
#    使用與 tabular_xgboost.py 完全相同的 MetricsEvaluator，
#    確保 AUCPR、AUROC、Recall@K 數值可以直接橫向比較。
#
# 消融學術意義
# ──────────────────────────────
# B1 的 AUCPR(Test) - Baseline A 的 AUCPR(Test)
#   → 量化「PIT 歷史度數特徵」相對於「純 17 維孤立特徵」的增益
#   → 此增益屬於 ablation 研究中的「w/o Laplacian Regularization」比較點
#
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
import time
import os
import sys
from typing import Tuple, Dict, Optional

# ─── 路徑設定（確保從專案根目錄或任意子目錄執行皆正確）───────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ─── 從 DSL3 引入嚴格 OOT 切分與稽核工具 ──────────────────────────────────────
from utils.DSL3_oot_split import (
    TemporalDataSplitter,
    TemporalGraphBuilder,
    TopologicalFeatureExtractor,
    DataLeakageAuditor,
)

# ─── 從 DSL4 引入 PIT 快照管線 ─────────────────────────────────────────────────
from utils.DSL4_pit_csr import (
    TemporalCOOBuilder,
    ZeroCopyPITSlicer,
    DynamicCSRConstructor,
    TopologicalGatingFunction,
)

# ─── 共用評估工具 ───────────────────────────────────────────────────────────────
from utils.metrics import MetricsEvaluator, HardwareProfiler


# ══════════════════════════════════════════════════════════════════════════════
# Section 0：設定檔載入
# ══════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════════════════════
# Section 1：原始資料載入（與 tabular_xgboost.py 對齊）
# ══════════════════════════════════════════════════════════════════════════════

def _derive_node_birth_times(
        src_arr:            np.ndarray,
        dst_arr:            np.ndarray,
        edge_timestamps:    np.ndarray,
        total_nodes:        int,
        warmup_placeholder: int = -1) -> np.ndarray:
    """
    從邊界時間戳記推算每個節點的 birth time（首次出現在任意邊的時間戳）。
    邏輯與 tabular_xgboost.py 完全一致，保證 OOT 切分結果可重現。
    """
    print(f"\n-> [Node Birth Time] 從 {len(edge_timestamps):,} 條邊推算節點 birth time...")
    t_start = time.perf_counter()

    node_birth_times = np.full(total_nodes, np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(node_birth_times, src_arr, edge_timestamps)
    np.minimum.at(node_birth_times, dst_arr, edge_timestamps)

    isolated_mask = (node_birth_times == np.iinfo(np.int32).max)
    node_birth_times[isolated_mask] = warmup_placeholder
    node_birth_times = node_birth_times.astype(np.int32)

    elapsed = (time.perf_counter() - t_start) * 1000
    print(f"   * 耗時: {elapsed:.2f} ms | 孤立節點: {np.sum(isolated_mask):,} | "
          f"有效節點: {np.sum(~isolated_mask):,}")
    return node_birth_times


def load_raw_data(config: dict):
    """
    載入原始 NPZ 資料，並建構供後續管線使用的基礎資料結構。

    回傳
    ────
    X_global        : (N, 17) float32 特徵矩陣（寫入鎖定）
    y_global        : (N,) int64 標籤向量（寫入鎖定）
    node_birth_times: (N,) int32 節點誕生時間向量
    src_arr         : (E,) int32 邊界來源節點陣列
    dst_arr         : (E,) int32 邊界目標節點陣列
    edge_timestamps : (E,) int32 邊界時間戳記陣列
    edges_df        : pd.DataFrame，欄位為 [source, target, timestamp]，已依時間排序
    """
    npz_path    = config.get('dataset', {}).get('raw_data_path', 'data/raw/dgraphfin.npz')
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)
    warmup_end  = config['temporal_splits']['warmup_end']

    print(f"\n-> [Memory] 載入原始資料：{npz_path}")
    t0 = time.perf_counter()
    with np.load(npz_path) as data:
        X_raw               = data['x'].astype(np.float32)
        y_raw               = data['y'].copy()
        edge_index_raw      = data['edge_index']
        edge_timestamps_raw = data['edge_timestamp'].astype(np.int32)
    print(f"   * 載入耗時: {time.perf_counter() - t0:.2f} 秒")
    print(f"   * X 形狀: {X_raw.shape} | y 形狀: {y_raw.shape}")

    # 邊界方向正規化
    if edge_index_raw.shape[0] == 2:
        src_arr = edge_index_raw[0].astype(np.int32)
        dst_arr = edge_index_raw[1].astype(np.int32)
    else:
        src_arr = edge_index_raw[:, 0].astype(np.int32)
        dst_arr = edge_index_raw[:, 1].astype(np.int32)

    # 推算節點誕生時間（孤立節點 → warmup_end，確保被 OOT 過濾）
    node_birth_times = _derive_node_birth_times(
        src_arr, dst_arr, edge_timestamps_raw, total_nodes,
        warmup_placeholder=warmup_end
    )

    # 建構時序邊界 DataFrame（DSL3/DSL4 管線所需）
    print("\n-> [Edges] 建構時序排序邊界 DataFrame...")
    t_df = time.perf_counter()
    edges_df = pd.DataFrame({
        'source':    src_arr,
        'target':    dst_arr,
        'timestamp': edge_timestamps_raw,
    })
    # ZeroCopyPITSlicer 要求 timestamp 嚴格單調遞增
    edges_df = edges_df.sort_values('timestamp').reset_index(drop=True)
    print(f"   * 邊界總數: {len(edges_df):,} | 時間範圍: "
          f"[{edges_df['timestamp'].min()}, {edges_df['timestamp'].max()}] | "
          f"耗時: {(time.perf_counter()-t_df)*1000:.1f} ms")

    # 寫入鎖定防呆（任何後續模組的誤操作將引發 ValueError）
    X_raw.flags.writeable = False
    y_raw.flags.writeable = False

    return X_raw, y_raw, node_birth_times, src_arr, dst_arr, edge_timestamps_raw, edges_df


# ══════════════════════════════════════════════════════════════════════════════
# Section 2：OOT 切分（3.1.1）
# 使用 DSL3.TemporalDataSplitter 並以 DataLeakageAuditor 驗證
# ══════════════════════════════════════════════════════════════════════════════

def build_oot_splits(
        config:           dict,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray,
        train_edges:      pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    [3.1.1] 嚴格 OOT 切分。

    流程
    ────
    1. TemporalDataSplitter 產生 split_mask（0=Train, 1=Val, 2=Test, -1=Ignore）
    2. DataLeakageAuditor 執行三項安全斷言
    3. 將 mask 轉換為節點索引陣列

    切分定義（與 tabular_xgboost.py 完全對齊）
    ──────────────────────────────────────────
    Train : warmup_end < birth_time <= train_end  且 label ∈ {0, 1}
    Val   : train_end  < birth_time <= val_end    且 label ∈ {0, 1}
    Test  : val_end    < birth_time              且 label ∈ {0, 1}
    """
    print("\n" + "=" * 70)
    print("[3.1.1] 嚴格 Out-of-Time (OOT) 切分")
    print("=" * 70)

    labels_series = pd.Series(y_global)

    # Step 1：TemporalDataSplitter 向量化切分
    splitter = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(labels_series, node_birth_times)

    # Step 2：DataLeakageAuditor 安全斷言
    auditor = DataLeakageAuditor(config)
    auditor.execute_audit(split_mask, train_edges)

    # Step 3：轉換為節點索引
    train_idx = np.where(split_mask.values == 0)[0]
    val_idx   = np.where(split_mask.values == 1)[0]
    test_idx  = np.where(split_mask.values == 2)[0]

    return train_idx, val_idx, test_idx


def print_split_summary(
        y_global:  np.ndarray,
        train_idx: np.ndarray,
        val_idx:   np.ndarray,
        test_idx:  np.ndarray) -> None:
    """印出 Train / Val / Test 的節點數量與詐騙比例。"""
    def _fmt(name, idx):
        y = y_global[idx]
        n_fraud = int(np.sum(y == 1))
        ratio   = n_fraud / len(idx) * 100 if len(idx) > 0 else 0.0
        print(f"   * {name:<6}: {len(idx):>9,} 節點 | 詐騙: {n_fraud:>6,} ({ratio:.2f}%)")

    print("\n-> [Split Summary] OOT 切分結果：")
    _fmt("Train", train_idx)
    _fmt("Val",   val_idx)
    _fmt("Test",  test_idx)


# ══════════════════════════════════════════════════════════════════════════════
# Section 3：PIT 圖快照 + 歷史度數特徵萃取（3.1.2, 3.1.3, 3.2.1~3.2.3）
# ══════════════════════════════════════════════════════════════════════════════

def _build_pit_snapshot(
        config:   dict,
        edges_df: pd.DataFrame,
        phase:    str,
        cutoff_t: int) -> pd.DataFrame:
    """
    [3.1.2] 建立 T <= cutoff_t 的 PIT 圖快照。

    使用 TemporalGraphBuilder.extract_snapshot 進行物理邊界截斷，
    確保不使用任何未來連線。

    參數
    ────
    phase    : 'train' / 'val' / 'test'，用於日誌標示
    cutoff_t : 截斷時間點（包含）

    回傳
    ────
    snapshot_edges : 截斷後的邊界 DataFrame
    """
    # TemporalGraphBuilder 使用 config 中的 temporal_splits，
    # 但我們這裡直接用時間過濾，與 extract_snapshot 邏輯等效
    print(f"\n-> [3.1.2] PIT 圖快照建立 | 階段: {phase.upper()} | 截斷點: T<={cutoff_t}")
    t0 = time.perf_counter()

    snapshot = edges_df[edges_df['timestamp'] <= cutoff_t].copy()
    dropped  = len(edges_df) - len(snapshot)

    print(f"   * 快照邊數: {len(snapshot):,} | 剔除未來邊: {dropped:,} "
          f"({dropped/len(edges_df)*100:.2f}%)")
    print(f"   * 建立耗時: {(time.perf_counter()-t0)*1000:.1f} ms")

    # 防呆斷言：確保快照內絕無未來邊
    assert snapshot['timestamp'].max() <= cutoff_t, \
        f"[CRITICAL] PIT 快照中殘留未來邊！max_ts={snapshot['timestamp'].max()} > {cutoff_t}"

    return snapshot.reset_index(drop=True)


def _check_topological_gating(
        config:   dict,
        snapshot: pd.DataFrame) -> Tuple[bool, float]:
    """
    [3.1.3] Burn-in 期動態拓樸閘門評估。

    使用 DSL4.TopologicalGatingFunction 的閾值邏輯判斷快照是否足夠成熟。
    若邊數 < burn_in_min_edges，則視為「拓樸雜訊期」，應抑制圖特徵注入。

    回傳
    ────
    is_active  : True 表示圖特徵可用，False 表示 burn-in 期應關閉
    lambda_t   : 動態正則化係數（b1 暫不使用，為 b2 預留介面）
    """
    import scipy.sparse as sp

    burn_in_min_edges = config.get('regularization_gating', {}).get('burn_in_min_edges', 10000)
    current_edges     = len(snapshot)

    is_active = current_edges >= burn_in_min_edges
    lambda_t  = config.get('regularization_gating', {}).get('base_lambda', 0.1) if is_active else 0.0

    status = "ON  (穩態拓樸期)" if is_active else "OFF (雜訊預熱期，圖特徵填 0)"
    print(f"\n-> [3.1.3] 拓樸閘門評估 | 當前邊數: {current_edges:,} | "
          f"閾值: {burn_in_min_edges:,} | 狀態: {status}")

    return is_active, lambda_t


def extract_degree_features(
        config:        dict,
        snapshot:      pd.DataFrame,
        total_nodes:   int,
        phase:         str,
        is_gating_on:  bool) -> np.ndarray:
    """
    [3.2.1~3.2.3] 從 PIT 快照計算歷史度數特徵。

    使用 DSL3.TopologicalFeatureExtractor 計算每個節點在快照時刻的：
    - hist_out_degree : 節點作為 source 的出邊數
    - hist_in_degree  : 節點作為 target 的入邊數
    - hist_total_degree : 出度 + 入度

    工程設計
    ────────
    - 若 Burn-in 閘門關閉（is_gating_on=False），全部回傳 0（避免雜訊拓樸污染）
    - 度數以 int32 計算後轉 float32，與 X_global 的 float32 保持型別一致
    - 對齊 total_nodes 個節點（未出現在邊界的節點填 0）

    回傳
    ────
    degree_features : (total_nodes, 3) float32 陣列
    """
    print(f"\n-> [3.2.1~3.2.3] 歷史度數特徵萃取 | 快照: {phase.upper()}")

    if not is_gating_on:
        print("   * 閘門關閉：回傳全零度數特徵（拓樸預熱期保護）")
        return np.zeros((total_nodes, 3), dtype=np.float32)

    extractor = TopologicalFeatureExtractor(config, total_nodes)
    degree_df = extractor.compute_historical_degrees(snapshot, phase)

    # 確保欄位順序固定：out → in → total
    out_col   = f'hist_out_degree_{phase}'
    in_col    = f'hist_in_degree_{phase}'
    total_col = f'hist_total_degree_{phase}'

    degree_arr = np.stack([
        degree_df[out_col].values,
        degree_df[in_col].values,
        degree_df[total_col].values,
    ], axis=1).astype(np.float32)   # (total_nodes, 3)

    print(f"   * 最終度數特徵形狀: {degree_arr.shape} | dtype: {degree_arr.dtype}")
    print(f"   * 出度 max={degree_arr[:,0].max():.0f} | "
          f"入度 max={degree_arr[:,1].max():.0f} | "
          f"總度 max={degree_arr[:,2].max():.0f}")

    return degree_arr


def build_augmented_features(
        config:          dict,
        X_global:        np.ndarray,
        edges_df:        pd.DataFrame,
        node_birth_times: np.ndarray) -> Dict[str, np.ndarray]:
    """
    建立三個 PIT 時間點下的增強特徵矩陣。

    PIT 快照策略（防穿越）
    ──────────────────────
    訓練集特徵：T <= train_end  快照（訓練時能看到的最新拓樸）
    驗證集特徵：T <= train_end  快照（驗證時沿用訓練期結束時的靜態拓樸觀點）
    測試集特徵：T <= val_end    快照（測試時沿用驗證期結束時的靜態拓樸觀點）

    設計理由
    ────────
    驗證集使用 train_end 快照（而非 val_end），是因為模型在線上部署時，
    只能使用截至「訓練截止日」的歷史圖資訊做特徵，不能偷看驗證期的邊界。
    這是真實金融場景的物理邊界。

    回傳
    ────
    {
      'X_aug_train' : (N, 20) float32  ← 訓練集 17 + 3 維增強特徵
      'X_aug_val'   : (N, 20) float32  ← 驗證集 17 + 3 維增強特徵
      'X_aug_test'  : (N, 20) float32  ← 測試集  17 + 3 維增強特徵
    }
    """
    print("\n" + "=" * 70)
    print("[3.1.2 / 3.1.3 / 3.2.x] PIT 快照建立與特徵擴增管線")
    print("=" * 70)

    total_nodes = config.get('dataset', {}).get('total_nodes', len(X_global))
    train_end   = config['temporal_splits']['train_end']
    val_end     = config['temporal_splits']['val_end']

    results = {}

    for phase, cutoff_t in [('train', train_end), ('val', train_end), ('test', val_end)]:
        print(f"\n{'─'*60}")
        print(f" 處理階段: {phase.upper()} | 使用快照截點: T<={cutoff_t}")
        print(f"{'─'*60}")

        # [3.1.2] PIT 快照
        snapshot = _build_pit_snapshot(config, edges_df, phase, cutoff_t)

        # [3.1.3] Burn-in 閘門
        is_active, lambda_t = _check_topological_gating(config, snapshot)

        # [3.2.x] 計算度數特徵（全局 N 個節點）
        degree_arr = extract_degree_features(
            config, snapshot, total_nodes, phase, is_active
        )

        # 拼接原始 17 維 + 3 維度數特徵 → 20 維
        X_aug = np.concatenate([X_global, degree_arr], axis=1)  # (N, 20)
        results[f'X_aug_{phase}'] = X_aug

        print(f"   * 增強後特徵矩陣維度: {X_aug.shape} (原始 17 + 度數 3)")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Section 4：XGBoost 訓練（沿用 tabular_xgboost.py 架構，僅換入 20 維特徵）
# ══════════════════════════════════════════════════════════════════════════════

def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    if n_pos == 0:
        raise ValueError("訓練集中詐騙節點數為 0，無法計算 scale_pos_weight。")
    spw = n_neg / n_pos
    print(f"   * 負類 (正常): {n_neg:,} | 正類 (詐騙): {n_pos:,}")
    print(f"   * scale_pos_weight = {spw:.2f}")
    return spw


def train_b1(
        config:    dict,
        X_aug_map: Dict[str, np.ndarray],
        y_global:  np.ndarray,
        train_idx: np.ndarray,
        val_idx:   np.ndarray) -> xgb.Booster:
    """
    訓練 B1 模型：純原生 XGBoost binary:logistic + 20 維增強特徵。

    與 tabular_xgboost.py 的差異
    ─────────────────────────────
    - 輸入特徵：17 維 → 20 維（增加 in/out/total degree）
    - 驗證特徵：使用 X_aug_val（train_end 快照，防穿越）
    - 目標函數：仍為 binary:logistic（不引入 Laplacian 正則化）

    目標函數說明
    ─────────────
    b1 故意保留原生 binary:logistic，不掛載 DSL7 的 LaplacianObjectiveWrapper。
    這樣可以純淨地量化「特徵增益」vs「損失函數增益」各自的貢獻。
    """
    print("\n" + "=" * 70)
    print("[B1 Train] XGBoost + PIT 歷史度數特徵 訓練啟動")
    print("=" * 70)

    X_train = X_aug_map['X_aug_train'][train_idx]
    X_val   = X_aug_map['X_aug_val'][val_idx]
    y_train = y_global[train_idx].astype(np.float32)
    y_val   = y_global[val_idx].astype(np.float32)

    print(f"\n-> [Data] 訓練集: X={X_train.shape}, y={y_train.shape}")
    print(f"-> [Data] 驗證集: X={X_val.shape}, y={y_val.shape}")
    print(f"-> [Feature] 特徵維度: {X_train.shape[1]} "
          f"(原始 17 + 度數特徵 {X_train.shape[1]-17})")

    # 特徵名稱（方便 XGBoost Feature Importance 解讀）
    feat_names = [f'feat_{i}' for i in range(17)] + \
                 ['hist_out_degree', 'hist_in_degree', 'hist_total_degree']

    print(f"\n-> [Class Balance] 計算 scale_pos_weight...")
    spw = compute_scale_pos_weight(y_train)

    # DMatrix
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feat_names)
    dval   = xgb.DMatrix(X_val,   label=y_val,   feature_names=feat_names)

    # 超參數（沿用 baseline 設定；若 yaml 有 b1_xgboost 段則優先使用）
    model_cfg  = config.get('model', {})
    b1_cfg     = config.get('b1_xgboost', {})

    params = {
        'tree_method':        'hist',
        'max_depth':          b1_cfg.get('max_depth',         model_cfg.get('max_depth', 6)),
        'learning_rate':      b1_cfg.get('learning_rate',     model_cfg.get('learning_rate', 0.05)),
        'subsample':          b1_cfg.get('subsample',         model_cfg.get('subsample', 0.8)),
        'colsample_bytree':   b1_cfg.get('colsample_bytree',  model_cfg.get('colsample_bytree', 0.8)),
        'min_child_weight':   b1_cfg.get('min_child_weight',  model_cfg.get('min_child_weight', 5)),
        'reg_alpha':          b1_cfg.get('reg_alpha',         model_cfg.get('reg_alpha', 0.1)),
        'reg_lambda':         b1_cfg.get('reg_lambda',        1.0),
        'objective':          'binary:logistic',   # [設計決策] 不使用客製化 obj，留給 b2
        'eval_metric':        'aucpr',
        'scale_pos_weight':   spw,
        'verbosity':          0,
        'seed':               42,
    }

    num_boost_round       = b1_cfg.get('num_boost_round',       500)
    early_stopping_rounds = b1_cfg.get('early_stopping_rounds',  30)

    print(f"\n-> [Params]")
    for k, v in params.items():
        if k == 'scale_pos_weight':
            print(f"   * {k:<22}: {v:.2f}")
        else:
            print(f"   * {k:<22}: {v}")
    print(f"   * {'num_boost_round':<22}: {num_boost_round}")
    print(f"   * {'early_stopping_rounds':<22}: {early_stopping_rounds}")

    # 訓練
    print(f"\n-> [Training] 啟動訓練（最多 {num_boost_round} 棵樹）...")
    t_train = time.perf_counter()

    evals_result = {}
    bst = xgb.train(
        params                = params,
        dtrain                = dtrain,
        num_boost_round       = num_boost_round,
        evals                 = [(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds = early_stopping_rounds,
        evals_result          = evals_result,
        verbose_eval          = 50,
    )

    train_elapsed   = time.perf_counter() - t_train
    best_round      = bst.best_iteration + 1
    best_val_aucpr  = evals_result['val']['aucpr'][bst.best_iteration]

    print(f"\n-> [Training Done] 耗時: {train_elapsed:.2f} 秒")
    print(f"   * 最佳迭代輪數: {best_round}")
    print(f"   * 最佳 Val AUCPR (XGBoost 原生): {best_val_aucpr:.4f}")

    # Feature Importance 前 10
    print(f"\n-> [Feature Importance] Top 10 特徵重要度 (weight):")
    importance = bst.get_score(importance_type='gain')
    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
    for rank, (fname, score) in enumerate(sorted_imp, 1):
        print(f"   {rank:>2}. {fname:<22}: {score:.4f}")

    return bst


# ══════════════════════════════════════════════════════════════════════════════
# Section 5：評估（與 tabular_xgboost.py 完全對齊）
# ══════════════════════════════════════════════════════════════════════════════

# 修正摘要
# ────────
# 1. 修正 NameError：`y_val` / `y_test` → `y_val_true` / `y_test_true`
#    (原本第 625 行直接使用未定義的裸名稱，應從 y_global 切片取得)
#
# 2. 修正提前 return 造成後段程式碼（硬體報告、增量比較）永遠不執行的問題。
#    原本 `return ext_results` 放在 print_report 之後，把後面所有邏輯全部截斷。
#
# 3. 回傳結構統一為 ExtendedMetricsEvaluator.evaluate() 的格式：
#    {
#      'threshold_strategy': str,
#      'threshold_value':    float,
#      'val':  { 'AP', 'AUCPR', 'ROC_AUC', 'Precision', 'Recall',
#                'F1', 'F1_mean_bs', 'F1_95CI_lo', 'F1_95CI_hi',
#                'TP', 'FP', 'FN', 'TN',
#                'Recall@1%', 'Recall@5%' },
#      'test': { … 同上 … },
#      'hw':   { … HardwareProfiler 輸出 … },
#    }
#    其中 'AP' ≡ 'AUCPR'（sklearn average_precision_score 慣例）。
# ══════════════════════════════════════════════════════════════════════════════
 
def evaluate_b1(
        config:           dict,
        bst:              "xgb.Booster",
        X_aug_map:        "Dict[str, np.ndarray]",
        y_global:         "np.ndarray",
        val_idx:          "np.ndarray",
        test_idx:         "np.ndarray",
        baseline_results: "Optional[Dict]" = None) -> "Dict":
    """
    使用 ExtendedMetricsEvaluator 計算完整評估指標。
 
    指標涵蓋
    ────────
    AP / AUCPR, ROC_AUC, Precision, Recall, F1 (point + 95% CI bootstrap),
    Confusion Matrix (TP/FP/FN/TN), Recall@1%, Recall@5%
 
    Threshold 策略
    ─────────────
    在 val 的 PR 曲線上尋找使 F1 最大化的 threshold，
    再同步套用到 val + test（避免在 test 上挑 threshold 的循環論證）。
 
    增量比較
    ────────
    若傳入 baseline_results（Baseline A 的輸出），
    額外印出 AUCPR 增益量（delta），方便直接判讀圖特徵的貢獻度。
    baseline_results 需符合 ExtendedMetricsEvaluator.evaluate() 的回傳結構，
    即 baseline_results['val']['AP'] 與 baseline_results['test']['AP'] 可讀取。
    """
    import numpy as np
    import xgboost as xgb
    from utils.metrics_extended import ExtendedMetricsEvaluator
    from utils.metrics import HardwareProfiler
 
    print("\n" + "=" * 70)
    print("[B1 Eval] XGBoost + PIT 歷史度數特徵 評估啟動")
    print("=" * 70)
 
    # ── 取出切片標籤（修正：原始碼直接使用 y_val/y_test 裸名稱，造成 NameError）──
    y_val_true  = y_global[val_idx]
    y_test_true = y_global[test_idx]
 
    feat_names = (
        [f'feat_{i}' for i in range(17)]
        + ['hist_out_degree', 'hist_in_degree', 'hist_total_degree']
    )
 
    # ── 推論（驗證集 / 測試集分別使用對應快照的增強特徵）────────────────────────
    d_val  = xgb.DMatrix(X_aug_map['X_aug_val'][val_idx],   feature_names=feat_names)
    d_test = xgb.DMatrix(X_aug_map['X_aug_test'][test_idx], feature_names=feat_names)
 
    print(f"\n-> [Inference] 啟動硬體探針，執行推論...")
    profiler = HardwareProfiler()
    profiler.start()
 
    best_ntree = bst.best_iteration + 1
    val_prob   = bst.predict(d_val,  iteration_range=(0, best_ntree))
    test_prob  = bst.predict(d_test, iteration_range=(0, best_ntree))
 
    metrics_hw = profiler.stop()
 
    # ── ExtendedMetricsEvaluator：val 挑 threshold → 同步套用到 val + test ───────
    ext_eval = ExtendedMetricsEvaluator(
        top_k_ratios=(0.01, 0.05),
        bootstrap_n=1000,
        ci_alpha=0.05,
        seed=42,
    )
    ext_results = ext_eval.evaluate(
        y_val=y_val_true, p_val=val_prob,
        y_test=y_test_true, p_test=test_prob,
    )
    ext_eval.print_report(ext_results, header="B1 Extended Metrics")
 
    # ── 硬體資源報告 ────────────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print(" # 硬體資源吃載報告 (Hardware Profiling)")
    print("-" * 60)
    for k, v in metrics_hw.items():
        print(f"  * {k:<18}: {v:.2f} MB")
 
    # ── 增量比較（B1 vs Baseline A）─────────────────────────────────────────────
    # 注意：baseline_results 須為 ExtendedMetricsEvaluator.evaluate() 的回傳結構，
    #       使用 baseline_results[split]['AP'] 存取 AUCPR（AP ≡ AUCPR）。
    if baseline_results is not None:
        print("\n" + "=" * 70)
        print(" # 增量比較 (B1 vs Baseline A)  ← 量化 PIT 歷史度數特徵的獨立增益")
        print("=" * 70)
        for split in ['val', 'test']:
            b1_aucpr   = ext_results[split]['AP']
            base_aucpr = baseline_results.get(split, {}).get('AP', None)
            if base_aucpr is not None:
                delta = b1_aucpr - base_aucpr
                sign  = "+" if delta >= 0 else ""
                badge = "↑ 度數特徵有效！" if delta > 0 else "↓ 需複查快照邏輯" if delta < 0 else "→ 持平"
                print(f"  [{split.upper()}] AUCPR: Baseline={base_aucpr:.4f} | "
                      f"B1={b1_aucpr:.4f} | Delta={sign}{delta:.4f}  {badge}")
 
    # ── 學術意義標注 ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" [學術定位] B1 消融點：")
    print(f"   AP/AUCPR(Val)  = {ext_results['val']['AP']:.4f}")
    print(f"   AP/AUCPR(Test) = {ext_results['test']['AP']:.4f}")
    print(f"   F1(Test)       = {ext_results['test']['F1']:.4f}  "
          f"[95% CI: {ext_results['test']['F1_95CI_lo']:.4f}, "
          f"{ext_results['test']['F1_95CI_hi']:.4f}]")
    print(" [設計說明] B1 = Pure XGBoost + PIT Degree Features（無 Laplacian 正則化）")
    print(" [下一步] B2 將在 B1 基礎上掛載 DSL5 Signed Graph Features，")
    print("          若 B2.AUCPR > B1.AUCPR，即可論證符號圖特徵的獨立增益。")
    print("=" * 70)
 
    # ── 回傳（整合 hw 到 ext_results，保持頂層字典扁平易存取）───────────────────
    ext_results['hw'] = metrics_hw
    return ext_results


# ══════════════════════════════════════════════════════════════════════════════
# Section 6：主程式入口
# ══════════════════════════════════════════════════════════════════════════════

def run_b1(
        config_path: str = 'configs/dgraph_fin.yaml',
        baseline_results: Optional[Dict] = None) -> Dict:
    """
    完整執行 B1 實驗並回傳評估結果字典。

    可被外部呼叫：
        from train_b1 import run_b1
        results = run_b1(baseline_results=run_baseline())
    """
    config = load_config(config_path)

    print("\n" + "=" * 70)
    print(" B1：XGBoost + OOT + PIT Degree Features")
    print(" 定位：量化「PIT 歷史度數特徵」相對純表格的增益")
    print("=" * 70)

    # ── 資料載入 ───────────────────────────────────────────────────────────────
    (X_global, y_global,
     node_birth_times,
     src_arr, dst_arr,
     edge_timestamps,
     edges_df) = load_raw_data(config)

    # ── 訓練邊界快照（用於 leakage audit）──────────────────────────────────────
    train_end    = config['temporal_splits']['train_end']
    train_edges  = edges_df[edges_df['timestamp'] <= train_end].copy()

    # ── [3.1.1] OOT 切分 + 稽核 ────────────────────────────────────────────────
    train_idx, val_idx, test_idx = build_oot_splits(
        config, y_global, node_birth_times, train_edges
    )
    print_split_summary(y_global, train_idx, val_idx, test_idx)

    # ── [3.1.2 / 3.1.3 / 3.2.x] PIT 快照 + 特徵擴增 ───────────────────────────
    X_aug_map = build_augmented_features(
        config, X_global, edges_df, node_birth_times
    )

    # ── 訓練 ────────────────────────────────────────────────────────────────────
    bst = train_b1(config, X_aug_map, y_global, train_idx, val_idx)

    # ── 評估 ────────────────────────────────────────────────────────────────────
    results = evaluate_b1(
        config, bst, X_aug_map, y_global,
        val_idx, test_idx,
        baseline_results=baseline_results
    )

    return results


if __name__ == '__main__':
    config_candidates = [
        'configs/dgraph_fin.yaml',
        os.path.join(_PROJECT_ROOT, 'configs', 'dgraph_fin.yaml'),
    ]
    cfg_path = next((p for p in config_candidates if os.path.exists(p)), None)
    if cfg_path is None:
        print("!! 找不到 configs/dgraph_fin.yaml，請從專案根目錄執行。")
        sys.exit(1)

    run_b1(config_path=cfg_path)
