# 檔案位置：./train_b2.py  (專案根目錄)
#
# ════════════════════════════════════════════════════════════════════════════════
# B2：OOT + PIT 圖快照 + 歷史度數 + 動態符號鄰接矩陣特徵之 XGBoost
# (XGBoost with OOT Splits, PIT Snapshots, Unsigned Degree & Signed Graph Features)
# ════════════════════════════════════════════════════════════════════════════════
#
# 研究定位 (Research Positioning)
# ──────────────────────────────
# 此腳本是 DSLRGBoost 的第二個 bottom-up 建構里程碑，定位在：
#
#   train_b1.py (Milestone B1)                          ← 上一步
#     ├── [3.1.1] 嚴格 OOT 切分
#     ├── [3.1.2] PIT 圖快照 + 稀疏矩陣遮罩
#     ├── [3.1.3] Burn-in 期動態拓樸閘門
#     └── [3.2.1~3.2.3] 無符號歷史度數特徵 (in/out/total degree, 3維)
#         → 最終輸入維度：17 + 3 = 20 維
#         ↓ 本腳本在 B1 的基礎上新增的三個 DSL5 層
#
#   train_b2.py (Milestone B2)                          ← 本腳本
#     ├── [繼承 B1 全部模組]
#     ├── [3.2.1] 邊緣屬性感知的連續符號基準初始化
#     │     └── PITFeatureAligner + UnsupervisedSignInitializer
#     │         → 餘弦相似度映射 W_base ∈ [-1, 1]
#     ├── [3.2.2] 業務領域驅動的啟發式符號賦值
#     │     ├── FeatureDivergenceProfiler   → 自動找出 Top-K 鑑別特徵
#     │     ├── DomainKnowledgeOverwriter   → 同質共犯強制覆寫 (+1.0)
#     │     ├── MultiDimensionalHeteroOverwriter → 異質偽裝強制覆寫 (-1.0)
#     │     ├── WeightTemperatureScaler     → Tanh 溫度校準
#     │     └── SignedGraphAuditor          → 論文級別分佈統計
#     └── [3.2.3] 高效稀疏矩陣管線與 CSR 記憶體壓縮
#           ├── TemporalCOOBuilder + ZeroCopyPITSlicer (繼承自 DSL4)
#           ├── DynamicCSRUpdater           → O(1) 指標替換寫入 Signed Weights
#           └── 從 Signed CSR 萃取 6 維符號特徵
#                 (signed_out/in_strength × 2, pos/neg_out/in_count × 4)
#         → 最終輸入維度：17 + 3 + 6 = 26 維
#
#   未來的 train_b3.py (Milestone B3)                   ← 下一步
#     └── 加入 Signed Graph Laplacian 正則化損失函數 (DSL6, DSL7, DSL8)
#
# 核心工程設計
# ──────────────────────────────
# 1. Signed Weight 計算流程 (DSL5 五段式管線)：
#    [COO 特徵對齊] → [餘弦基礎初始化] → [同質覆寫] → [異質覆寫]
#      → [溫度縮放] → [全域稽核] → [O(1) CSR 熱更新]
#
# 2. 6 維符號特徵語意：
#    - signed_out_strength : Σ W(i→j)，正值表示節點 i 傾向與「相似者」連線
#    - signed_in_strength  : Σ W(j→i)，負值表示節點 i 被「異質節點」指向
#    - pos_out_count       : 同質出邊數（共犯群聚結構指標）
#    - neg_out_count       : 異質出邊數（異質偽裝邊指標）
#    - pos_in_count        : 同質入邊數
#    - neg_in_count        : 異質入邊數（被偽裝偵測到的代理指標）
#
# 3. 嚴格 PIT 防穿越策略（與 B1 完全對齊）：
#    Train : T <= train_end 快照計算符號特徵
#    Val   : T <= train_end 快照（沿用訓練截止時的靜態拓樸觀點）
#    Test  : T <= val_end   快照（沿用驗證截止時的靜態拓樸觀點）
#
# 4. 閘門行為：
#    Burn-in 期（邊數 < burn_in_min_edges）: 符號特徵全填 0，防拓樸雜訊
#
# 消融學術意義
# ──────────────────────────────
# B2 的 AUCPR(Test) - B1 的 AUCPR(Test)
#   → 量化「符號鄰接矩陣特徵（DSL5）」相對於「純無符號度數特徵（B1）」的獨立增益
#   → 此增益屬於 ablation 研究中的「w/o Laplacian Regularization」比較點（含符號圖）
#
# B3 的 AUCPR(Test) - B2 的 AUCPR(Test)
#   → 量化「Laplacian 正則化損失函數（DSL6/DSL7）」的純粹增益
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

# ─── 從 DSL4 引入 PIT 快照管線與 COO 建構器 ────────────────────────────────────
from utils.DSL4_pit_csr import (
    TemporalCOOBuilder,
    ZeroCopyPITSlicer,
    DynamicCSRConstructor,
    TopologicalGatingFunction,
)

# ─── 從 DSL5 引入動態符號鄰接矩陣管線（本版本新增核心）─────────────────────────
from utils.DSL5_signed_graph import (
    PITFeatureAligner,
    UnsupervisedSignInitializer,
    DomainKnowledgeOverwriter,
    FeatureDivergenceProfiler,
    MultiDimensionalHeteroOverwriter,
    WeightTemperatureScaler,
    SignedGraphAuditor,
    DynamicCSRUpdater,
)

# ─── 共用評估工具 ───────────────────────────────────────────────────────────────
from utils.metrics import MetricsEvaluator, HardwareProfiler


# ══════════════════════════════════════════════════════════════════════════════
# 常數定義
# ══════════════════════════════════════════════════════════════════════════════

# B2 在 B1 的 3 維無符號度數特徵之外，額外追加的 6 維符號圖特徵
_SIGNED_FEAT_NAMES = [
    'signed_out_strength',  # Σ W(i→j)：出邊符號強度
    'signed_in_strength',   # Σ W(j→i)：入邊符號強度
    'pos_out_count',        # 正向出邊數（同質吸引邊）
    'neg_out_count',        # 負向出邊數（異質排斥邊）
    'pos_in_count',         # 正向入邊數
    'neg_in_count',         # 負向入邊數（被異質節點指向的指標）
]

_UNSIGNED_FEAT_NAMES = ['hist_out_degree', 'hist_in_degree', 'hist_total_degree']

# B2 的完整特徵名稱列表（供 XGBoost Feature Importance 解讀）
B2_FEAT_NAMES = (
    [f'feat_{i}' for i in range(17)]
    + _UNSIGNED_FEAT_NAMES
    + _SIGNED_FEAT_NAMES
)  # 長度 = 26


# ══════════════════════════════════════════════════════════════════════════════
# Section 0：設定檔載入
# ══════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════════════════════
# Section 1：原始資料載入（與 train_b1.py 完全對齊）
# ══════════════════════════════════════════════════════════════════════════════

def _derive_node_birth_times(
        src_arr:            np.ndarray,
        dst_arr:            np.ndarray,
        edge_timestamps:    np.ndarray,
        total_nodes:        int,
        warmup_placeholder: int = -1) -> np.ndarray:
    """
    從邊界時間戳記推算每個節點的 birth time（首次出現在任意邊的時間戳）。
    邏輯與 train_b1.py 完全一致，保證 OOT 切分結果可重現。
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

    if edge_index_raw.shape[0] == 2:
        src_arr = edge_index_raw[0].astype(np.int32)
        dst_arr = edge_index_raw[1].astype(np.int32)
    else:
        src_arr = edge_index_raw[:, 0].astype(np.int32)
        dst_arr = edge_index_raw[:, 1].astype(np.int32)

    node_birth_times = _derive_node_birth_times(
        src_arr, dst_arr, edge_timestamps_raw, total_nodes,
        warmup_placeholder=warmup_end
    )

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

    X_raw.flags.writeable = False
    y_raw.flags.writeable = False

    return X_raw, y_raw, node_birth_times, src_arr, dst_arr, edge_timestamps_raw, edges_df


# ══════════════════════════════════════════════════════════════════════════════
# Section 2：OOT 切分（與 train_b1.py 完全對齊）
# ══════════════════════════════════════════════════════════════════════════════

def build_oot_splits(
        config:           dict,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray,
        train_edges:      pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    [3.1.1] 嚴格 OOT 切分，邏輯與 train_b1.py 完全一致。
    """
    print("\n" + "=" * 70)
    print("[3.1.1] 嚴格 Out-of-Time (OOT) 切分")
    print("=" * 70)

    labels_series = pd.Series(y_global)

    splitter   = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(labels_series, node_birth_times)

    auditor = DataLeakageAuditor(config)
    auditor.execute_audit(split_mask, train_edges)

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
# Section 3：PIT 快照建立與拓樸閘門評估（繼承自 train_b1.py）
# ══════════════════════════════════════════════════════════════════════════════

def _build_pit_snapshot(
        edges_df: pd.DataFrame,
        phase:    str,
        cutoff_t: int) -> pd.DataFrame:
    """
    [3.1.2] 建立 T <= cutoff_t 的 PIT 圖快照。
    """
    print(f"\n-> [3.1.2] PIT 圖快照建立 | 階段: {phase.upper()} | 截斷點: T<={cutoff_t}")
    t0 = time.perf_counter()

    snapshot = edges_df[edges_df['timestamp'] <= cutoff_t].copy()
    dropped  = len(edges_df) - len(snapshot)

    print(f"   * 快照邊數: {len(snapshot):,} | 剔除未來邊: {dropped:,} "
          f"({dropped/len(edges_df)*100:.2f}%)")
    print(f"   * 建立耗時: {(time.perf_counter()-t0)*1000:.1f} ms")

    assert snapshot['timestamp'].max() <= cutoff_t, \
        f"[CRITICAL] PIT 快照中殘留未來邊！max_ts={snapshot['timestamp'].max()} > {cutoff_t}"

    return snapshot.reset_index(drop=True)


def _check_topological_gating(config: dict, snapshot: pd.DataFrame) -> Tuple[bool, float]:
    """
    [3.1.3] Burn-in 期動態拓樸閘門評估。
    """
    burn_in_min_edges = config.get('regularization_gating', {}).get('burn_in_min_edges', 10000)
    current_edges     = len(snapshot)

    is_active = current_edges >= burn_in_min_edges
    lambda_t  = config.get('regularization_gating', {}).get('base_lambda', 0.1) if is_active else 0.0

    status = "ON  (穩態拓樸期)" if is_active else "OFF (雜訊預熱期，圖特徵填 0)"
    print(f"\n-> [3.1.3] 拓樸閘門評估 | 當前邊數: {current_edges:,} | "
          f"閾值: {burn_in_min_edges:,} | 狀態: {status}")

    return is_active, lambda_t


def _extract_unsigned_degrees(
        config:       dict,
        snapshot:     pd.DataFrame,
        total_nodes:  int,
        phase:        str,
        is_gating_on: bool) -> np.ndarray:
    """
    [3.2.1~3.2.3 B1 部分] 從 PIT 快照計算無符號歷史度數特徵。
    回傳 (total_nodes, 3) float32 陣列 [out, in, total]。
    """
    print(f"\n-> [Unsigned Degree] 歷史度數萃取 | 快照: {phase.upper()}")

    if not is_gating_on:
        print("   * 閘門關閉：回傳全零度數特徵")
        return np.zeros((total_nodes, 3), dtype=np.float32)

    extractor = TopologicalFeatureExtractor(config, total_nodes)
    degree_df = extractor.compute_historical_degrees(snapshot, phase)

    out_col   = f'hist_out_degree_{phase}'
    in_col    = f'hist_in_degree_{phase}'
    total_col = f'hist_total_degree_{phase}'

    degree_arr = np.stack([
        degree_df[out_col].values,
        degree_df[in_col].values,
        degree_df[total_col].values,
    ], axis=1).astype(np.float32)

    print(f"   * 形狀: {degree_arr.shape} | "
          f"out_max={degree_arr[:,0].max():.0f} | "
          f"in_max={degree_arr[:,1].max():.0f}")
    return degree_arr


# ══════════════════════════════════════════════════════════════════════════════
# Section 4：動態符號鄰接矩陣建構（DSL5 核心，本版本新增）
# ══════════════════════════════════════════════════════════════════════════════

def _build_coo_arrays(config: dict, snapshot: pd.DataFrame) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    [3.2.3] 利用 DSL4.TemporalCOOBuilder 將 snapshot DataFrame 轉為平行 1D 陣列。
    回傳: (row_indices, col_indices, edge_weights_init, edge_times)
    edge_weights_init 初始全為 1.0，等待 DSL5 賦予符號。
    """
    builder = TemporalCOOBuilder(config)
    # TemporalCOOBuilder.build_from_dataframe 回傳 4 元組
    row_indices, col_indices, edge_weights, edge_times = \
        builder.build_from_dataframe(snapshot, phase="signed_init")
    return row_indices, col_indices, edge_weights, edge_times


def _run_dsl5_sign_pipeline(
        config:      dict,
        X_global:    np.ndarray,
        y_global:    np.ndarray,
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        total_nodes: int,
        phase:       str) -> np.ndarray:
    """
    [3.2.1 + 3.2.2] 執行 DSL5 五段式符號賦值管線，回傳最終符號權重陣列 W_final。

    管線順序
    ────────
    步驟 1  [3.2.1] PITFeatureAligner       → 提取每條邊兩端節點特徵
    步驟 2  [3.2.1] UnsupervisedSignInitializer → 餘弦相似度基礎初始化
    步驟 3  [3.2.2] FeatureDivergenceProfiler   → 自動找出 Top-K 鑑別特徵
    步驟 4  [3.2.2] DomainKnowledgeOverwriter   → 同質共犯強制覆寫 (+1.0)
    步驟 5  [3.2.2] MultiDimensionalHeteroOverwriter → 異質偽裝強制覆寫 (-1.0)
    步驟 6  [3.2.2] WeightTemperatureScaler     → Tanh 溫度校準
    步驟 7  [3.2.2] SignedGraphAuditor          → 全域符號圖體檢

    參數
    ────
    X_global    : 全局節點特徵矩陣 (N, 17)
    y_global    : 全局標籤 (N,) — 僅供 DivergenceProfiler 使用（不會洩漏到邊特徵）
    row_indices : COO 來源節點索引陣列 (|E|,)
    col_indices : COO 目標節點索引陣列 (|E|,)
    phase       : 日誌標識字串

    回傳
    ────
    W_final : (|E|,) float32 符號權重陣列，所有值 ∈ [-1, 1]
    """
    print(f"\n{'─'*60}")
    print(f" [DSL5] 符號賦值管線 | 階段: {phase.upper()} | |E|={len(row_indices):,}")
    print(f"{'─'*60}")

    # ── 步驟 1：特徵空間對齊 ─────────────────────────────────────────────────
    print("\n-> [DSL5 Step 1 / 3.2.1] PITFeatureAligner：邊特徵空間對齊")
    aligner         = PITFeatureAligner(config)
    X_src, X_dst, align_metrics = aligner.align_edge_features(
        X_global, row_indices, col_indices
    )
    print(f"   * X_src 形狀: {X_src.shape} | X_dst 形狀: {X_dst.shape}")
    print(f"   * 記憶體消耗: {align_metrics['total_mem_mb']:.2f} MB | "
          f"耗時: {align_metrics['elapsed_ms']:.2f} ms")

    # ── 步驟 2：無監督餘弦相似度基礎初始化 ──────────────────────────────────
    print("\n-> [DSL5 Step 2 / 3.2.1] UnsupervisedSignInitializer：餘弦相似度基礎初始化")
    sign_init    = UnsupervisedSignInitializer(config)
    W_base, init_metrics = sign_init.compute_base_weights(X_src, X_dst)
    print(f"   * 正向邊比例: {init_metrics['pos_ratio']:.4f} | "
          f"負向邊比例: {init_metrics['neg_ratio']:.4f}")
    print(f"   * W_base 均值: {init_metrics['mean_weight']:.4f} | "
          f"標準差: {init_metrics['std_weight']:.4f} | "
          f"耗時: {init_metrics['elapsed_ms']:.2f} ms")

    # ── 步驟 3：自動發散度盤點（Data-Driven Top-K 特徵）────────────────────
    print("\n-> [DSL5 Step 3 / 3.2.2] FeatureDivergenceProfiler：自動鑑別特徵盤點")
    divergence_profiler = FeatureDivergenceProfiler(config)
    top_k_indices, div_metrics = divergence_profiler.profile_features(X_global, y_global)
    if top_k_indices:
        print(f"   * Top-{len(top_k_indices)} 鑑別特徵索引: {top_k_indices}")
        for key, val in div_metrics.get('feature_stats', {}).items():
            print(f"   * {key}: divergence={val['divergence']:.4f} "
                  f"(normal={val['mean_normal']:.4f}, fraud={val['mean_fraud']:.4f})")
    else:
        print("   * FeatureDivergenceProfiler 已關閉，跳過自動盤點")

    # ── 步驟 4：同質共犯強制覆寫（+1.0）─────────────────────────────────────
    print("\n-> [DSL5 Step 4 / 3.2.2] DomainKnowledgeOverwriter：同質共犯強制覆寫")
    homo_overwriter   = DomainKnowledgeOverwriter(config)
    W_homo, homo_metrics = homo_overwriter.apply_homophilic_rules(W_base, X_src, X_dst)
    print(f"   * 同質覆寫邊數: {homo_metrics['overwritten_edges']:,} "
          f"({homo_metrics['overwrite_ratio']:.4f}) | "
          f"耗時: {homo_metrics['elapsed_ms']:.2f} ms")

    # ── 步驟 5：多維度異質偽裝強制覆寫（-1.0）──────────────────────────────
    print("\n-> [DSL5 Step 5 / 3.2.2] MultiDimensionalHeteroOverwriter：異質偽裝強制覆寫")
    hetero_overwriter = MultiDimensionalHeteroOverwriter(config)
    W_hetero, hetero_metrics = hetero_overwriter.apply_heterophilic_rules(
        W_homo, X_src, X_dst
    )
    print(f"   * 異質覆寫邊數: {hetero_metrics['overwritten_edges']:,} "
          f"({hetero_metrics['overwrite_ratio']:.4f}) | "
          f"掃描特徵: {hetero_metrics.get('features_scanned', [])} | "
          f"耗時: {hetero_metrics['elapsed_ms']:.2f} ms")

    # ── 步驟 6：溫度縮放校準 ─────────────────────────────────────────────────
    print("\n-> [DSL5 Step 6 / 3.2.2] WeightTemperatureScaler：Tanh 溫度校準")
    temp_scaler = WeightTemperatureScaler(config)
    W_calibrated, temp_metrics = temp_scaler.calibrate_weights(W_hetero)
    print(f"   * τ (Temperature): {temp_metrics['tau']:.4f} | "
          f"專家邊保留: {temp_metrics['expert_edges_preserved']:,} | "
          f"數學邊縮放: {temp_metrics['math_edges_scaled']:,} | "
          f"校準後均值: {temp_metrics['calibrated_mean']:.4f} | "
          f"耗時: {temp_metrics['elapsed_ms']:.2f} ms")

    # ── 步驟 7：全域符號圖體檢 ─────────────────────────────────────────────
    print("\n-> [DSL5 Step 7 / 3.2.2] SignedGraphAuditor：全域符號圖體檢")
    auditor    = SignedGraphAuditor(config)
    audit_info = auditor.audit_final_weights(W_calibrated)
    if audit_info.get('total_edges', 0) > 0:
        dist = audit_info['distribution']
        expert = audit_info['expert_intervention']
        stats  = audit_info['statistics']
        print(f"   * 分佈 → 正向: {dist['positive']:,} | 負向: {dist['negative']:,} | 零: {dist['zero']:,}")
        print(f"   * 專家干預比例: {expert['intervention_ratio']:.4f} "
              f"(+1.0: {expert['expert_positive']:,}, -1.0: {expert['expert_negative']:,})")
        print(f"   * 統計 → 均值: {stats['mean']:.4f} | 方差: {stats['variance']:.4f} | "
              f"總能量: {stats['total_energy']:.2f} | 耗時: {audit_info['elapsed_ms']:.2f} ms")

    W_final = W_calibrated  # (|E|,) float32, ∈ [-1, 1]
    return W_final


def _extract_signed_features(
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        W_final:     np.ndarray,
        total_nodes: int) -> np.ndarray:
    """
    [3.2.3 B2 擴充] 從 Signed COO 陣列高效萃取 6 維符號圖特徵。

    全程使用 COO 陣列（而非稠密矩陣）以避免 OOM，複雜度 O(|E|)。

    特徵定義
    ────────
    signed_out_strength : Σ_{j} W(i→j) ∈ ℝ  （正 = 傾向同質連接）
    signed_in_strength  : Σ_{j} W(j→i) ∈ ℝ  （負 = 被異質節點指向）
    pos_out_count       : |{j : W(i→j) > 0}| ∈ ℤ≥0
    neg_out_count       : |{j : W(i→j) < 0}| ∈ ℤ≥0
    pos_in_count        : |{j : W(j→i) > 0}| ∈ ℤ≥0
    neg_in_count        : |{j : W(j→i) < 0}| ∈ ℤ≥0

    回傳
    ────
    signed_feats : (total_nodes, 6) float32
    """
    print(f"\n-> [Signed Feats] 萃取 6 維符號圖特徵 | |E|={len(W_final):,} | N={total_nodes:,}")
    t0 = time.perf_counter()

    # 布林遮罩
    pos_mask = W_final > 0
    neg_mask = W_final < 0

    # 符號強度（加權求和）
    signed_out_strength = np.zeros(total_nodes, dtype=np.float32)
    signed_in_strength  = np.zeros(total_nodes, dtype=np.float32)
    np.add.at(signed_out_strength, row_indices, W_final)
    np.add.at(signed_in_strength,  col_indices, W_final)

    # 正向 / 負向邊計數
    pos_out_count = np.bincount(row_indices[pos_mask], minlength=total_nodes).astype(np.float32)
    neg_out_count = np.bincount(row_indices[neg_mask], minlength=total_nodes).astype(np.float32)
    pos_in_count  = np.bincount(col_indices[pos_mask], minlength=total_nodes).astype(np.float32)
    neg_in_count  = np.bincount(col_indices[neg_mask], minlength=total_nodes).astype(np.float32)

    signed_feats = np.stack([
        signed_out_strength,
        signed_in_strength,
        pos_out_count,
        neg_out_count,
        pos_in_count,
        neg_in_count,
    ], axis=1)  # (total_nodes, 6)

    elapsed = (time.perf_counter() - t0) * 1000
    print(f"   * 形狀: {signed_feats.shape} | dtype: {signed_feats.dtype} | "
          f"耗時: {elapsed:.2f} ms")
    print(f"   * signed_out_strength: "
          f"min={signed_out_strength.min():.3f}, max={signed_out_strength.max():.3f}")
    print(f"   * neg_out_count 最大值: {neg_out_count.max():.0f} | "
          f"neg_in_count 最大值: {neg_in_count.max():.0f}")

    return signed_feats


def _update_csr_with_signed_weights(
        config:      dict,
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        W_final:     np.ndarray,
        total_nodes: int,
        phase:       str):
    """
    [3.2.3] 建立 Signed CSR 矩陣並以 O(1) 熱更新 Signed Weights。
    主要用於 B3+ 的 Laplacian 正則化；B2 在此以 CSR 進行最終數值驗證。
    """
    import scipy.sparse as sp

    print(f"\n-> [3.2.3] Signed CSR 建構與 O(1) 熱更新 | 階段: {phase.upper()}")

    # 先以初始全 1 建 CSR（確保 NNZ 與 W_final 長度對齊）
    csr_mat = sp.csr_matrix(
        (np.ones(len(row_indices), dtype=np.float32), (row_indices, col_indices)),
        shape=(total_nodes, total_nodes)
    )
    csr_mat.sum_duplicates()

    # O(1) 指標替換
    updater = DynamicCSRUpdater(config)
    signed_csr, update_metrics = updater.update_inplace(csr_mat, W_final)

    print(f"   * NNZ: {update_metrics['updated_nnz']:,} | "
          f"是否符號圖: {update_metrics['is_signed_graph']} | "
          f"記憶體: {update_metrics['final_memory_mb']:.2f} MB | "
          f"耗時: {update_metrics['elapsed_ms']:.2f} ms")

    return signed_csr


# ══════════════════════════════════════════════════════════════════════════════
# Section 5：整合管線——PIT 快照 + 無符號度數 + 符號圖特徵擴增
# ══════════════════════════════════════════════════════════════════════════════

def build_augmented_features_b2(
        config:           dict,
        X_global:         np.ndarray,
        y_global:         np.ndarray,
        edges_df:         pd.DataFrame,
        node_birth_times: np.ndarray) -> Dict[str, np.ndarray]:
    """
    建立三個 PIT 時間點下的 B2 增強特徵矩陣（17 + 3 + 6 = 26 維）。

    PIT 快照防穿越策略
    ──────────────────
    訓練集特徵：T <= train_end  快照
    驗證集特徵：T <= train_end  快照（使用訓練截止點，不偷看驗證期邊界）
    測試集特徵：T <= val_end    快照（使用驗證截止點，不偷看測試期邊界）

    維度拆解
    ────────
    [0:17]  : X_global 原始 17 維特徵
    [17:20] : 無符號歷史度數（hist_out, hist_in, hist_total）← 繼承自 B1
    [20:26] : 符號圖特徵（signed_out_strength, signed_in_strength,
                          pos_out_count, neg_out_count,
                          pos_in_count, neg_in_count）← B2 新增

    回傳
    ────
    {
      'X_aug_train' : (N, 26) float32
      'X_aug_val'   : (N, 26) float32
      'X_aug_test'  : (N, 26) float32
    }
    """
    print("\n" + "=" * 70)
    print("[B2] PIT 快照 + 無符號度數 + 動態符號鄰接矩陣特徵擴增管線")
    print("=" * 70)

    total_nodes = config.get('dataset', {}).get('total_nodes', len(X_global))
    train_end   = config['temporal_splits']['train_end']
    val_end     = config['temporal_splits']['val_end']

    results = {}

    for phase, cutoff_t in [('train', train_end), ('val', train_end), ('test', val_end)]:
        print(f"\n{'═'*60}")
        print(f" 處理階段: {phase.upper()} | 使用快照截點: T<={cutoff_t}")
        print(f"{'═'*60}")

        # ── [3.1.2] PIT 快照 ─────────────────────────────────────────────────
        snapshot = _build_pit_snapshot(edges_df, phase, cutoff_t)

        # ── [3.1.3] Burn-in 閘門評估 ─────────────────────────────────────────
        is_active, lambda_t = _check_topological_gating(config, snapshot)

        # ── [B1 繼承] 無符號歷史度數特徵 (3 維) ──────────────────────────────
        unsigned_deg_arr = _extract_unsigned_degrees(
            config, snapshot, total_nodes, phase, is_active
        )  # (N, 3)

        # ── [B2 新增] 動態符號鄰接矩陣特徵 (6 維) ────────────────────────────
        if not is_active:
            print(f"\n-> [Signed Feats] 閘門關閉：符號圖特徵全部填 0（拓樸預熱期保護）")
            signed_feats = np.zeros((total_nodes, 6), dtype=np.float32)
        else:
            # [3.2.3] 轉換為 COO 陣列
            row_indices, col_indices, _, _ = _build_coo_arrays(config, snapshot)

            # [3.2.1 + 3.2.2] DSL5 符號賦值管線
            W_final = _run_dsl5_sign_pipeline(
                config, X_global, y_global,
                row_indices, col_indices,
                total_nodes, phase
            )

            # [3.2.3] O(1) CSR 熱更新（供 B3 Laplacian 預留介面）
            _update_csr_with_signed_weights(
                config, row_indices, col_indices, W_final, total_nodes, phase
            )

            # [3.2.3 B2 擴充] 從 COO Signed Weights 萃取 6 維特徵
            signed_feats = _extract_signed_features(
                row_indices, col_indices, W_final, total_nodes
            )  # (N, 6)

        # ── 拼接：17 + 3 + 6 = 26 維 ─────────────────────────────────────────
        X_aug = np.concatenate([X_global, unsigned_deg_arr, signed_feats], axis=1)
        results[f'X_aug_{phase}'] = X_aug

        print(f"\n   * [{phase.upper()}] 最終特徵矩陣維度: {X_aug.shape} "
              f"(原始 17 + 無符號度數 3 + 符號圖 6)")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Section 6：XGBoost 訓練（沿用 B1 架構，換入 26 維特徵）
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


def train_b2(
        config:    dict,
        X_aug_map: Dict[str, np.ndarray],
        y_global:  np.ndarray,
        train_idx: np.ndarray,
        val_idx:   np.ndarray) -> xgb.Booster:
    """
    訓練 B2 模型：純原生 XGBoost binary:logistic + 26 維增強特徵。

    與 train_b1.py 的差異
    ─────────────────────────────
    - 輸入特徵：20 維 → 26 維（追加 6 維符號圖特徵）
    - 特徵名稱：新增 signed_out/in_strength, pos/neg_out/in_count
    - 目標函數：仍為 binary:logistic（B2 不引入 Laplacian 正則化，留給 B3）

    此設計確保 B2 vs B1 的 AUCPR 差距 = 純符號圖特徵增益，無其他干擾。
    """
    print("\n" + "=" * 70)
    print("[B2 Train] XGBoost + PIT 無符號度數 + 符號圖特徵 訓練啟動")
    print("=" * 70)

    X_train = X_aug_map['X_aug_train'][train_idx]
    X_val   = X_aug_map['X_aug_val'][val_idx]
    y_train = y_global[train_idx].astype(np.float32)
    y_val   = y_global[val_idx].astype(np.float32)

    print(f"\n-> [Data] 訓練集: X={X_train.shape}, y={y_train.shape}")
    print(f"-> [Data] 驗證集: X={X_val.shape}, y={y_val.shape}")
    print(f"-> [Feature] 特徵維度: {X_train.shape[1]} "
          f"(原始 17 + 無符號度數 3 + 符號圖 6)")

    print(f"\n-> [Class Balance] 計算 scale_pos_weight...")
    spw = compute_scale_pos_weight(y_train)

    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=B2_FEAT_NAMES)
    dval   = xgb.DMatrix(X_val,   label=y_val,   feature_names=B2_FEAT_NAMES)

    model_cfg = config.get('model', {})
    b2_cfg    = config.get('b2_xgboost', {})  # yaml 中可選的 b2 專屬超參數段

    params = {
        'tree_method':        'hist',
        'max_depth':          b2_cfg.get('max_depth',         model_cfg.get('max_depth', 6)),
        'learning_rate':      b2_cfg.get('learning_rate',     model_cfg.get('learning_rate', 0.05)),
        'subsample':          b2_cfg.get('subsample',         model_cfg.get('subsample', 0.8)),
        'colsample_bytree':   b2_cfg.get('colsample_bytree',  model_cfg.get('colsample_bytree', 0.8)),
        'min_child_weight':   b2_cfg.get('min_child_weight',  model_cfg.get('min_child_weight', 5)),
        'reg_alpha':          b2_cfg.get('reg_alpha',         model_cfg.get('reg_alpha', 0.1)),
        'reg_lambda':         b2_cfg.get('reg_lambda',        1.0),
        'objective':          'binary:logistic',  # [設計決策] 不使用客製化 obj，留給 B3
        'eval_metric':        'aucpr',
        'scale_pos_weight':   spw,
        'verbosity':          0,
        'seed':               42,
    }

    num_boost_round       = b2_cfg.get('num_boost_round',       500)
    early_stopping_rounds = b2_cfg.get('early_stopping_rounds',  30)

    print(f"\n-> [Params]")
    for k, v in params.items():
        if k == 'scale_pos_weight':
            print(f"   * {k:<22}: {v:.2f}")
        else:
            print(f"   * {k:<22}: {v}")
    print(f"   * {'num_boost_round':<22}: {num_boost_round}")
    print(f"   * {'early_stopping_rounds':<22}: {early_stopping_rounds}")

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

    train_elapsed  = time.perf_counter() - t_train
    best_round     = bst.best_iteration + 1
    best_val_aucpr = evals_result['val']['aucpr'][bst.best_iteration]

    print(f"\n-> [Training Done] 耗時: {train_elapsed:.2f} 秒")
    print(f"   * 最佳迭代輪數: {best_round}")
    print(f"   * 最佳 Val AUCPR (XGBoost 原生): {best_val_aucpr:.4f}")

    # Feature Importance Top 15（B2 特徵更多，擴大顯示）
    print(f"\n-> [Feature Importance] Top 15 特徵重要度 (gain):")
    importance  = bst.get_score(importance_type='gain')
    sorted_imp  = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15]
    for rank, (fname, score) in enumerate(sorted_imp, 1):
        prefix = "  [符號]" if fname in _SIGNED_FEAT_NAMES else \
                 " [無符號]" if fname in _UNSIGNED_FEAT_NAMES else "  [原始]"
        print(f"   {rank:>2}. {prefix} {fname:<28}: {score:.4f}")

    return bst


# ══════════════════════════════════════════════════════════════════════════════
# Section 7：評估（與 train_b1.py 對齊，追加 B1 vs B2 增量比較）
# ══════════════════════════════════════════════════════════════════════════════

# 修正摘要
# ────────
# 1. 以 ExtendedMetricsEvaluator 取代原本的 MetricsEvaluator，
#    補齊 Confusion Matrix、F1 95% CI、Precision、Recall 等學術指標。
#
# 2. Threshold 策略對齊 B1：在 val 的 PR 曲線上尋找最大 F1 threshold，
#    再同步套用到 val + test（嚴格 PIT 防穿越協議）。
#
# 3. 增量比較的 AUCPR 讀取鍵名對齊：
#    原本讀 b1_results[split]['AUCPR']（MetricsEvaluator 的鍵名），
#    現改讀 b1_results[split]['AP']   （ExtendedMetricsEvaluator 的鍵名）。
#    AP ≡ AUCPR（sklearn average_precision_score 慣例），兩者數值完全相同。
#
# 4. 回傳結構與 evaluate_b1 完全一致，方便 run_ablation.py 做橫向比較：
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
# ══════════════════════════════════════════════════════════════════════════════
 
def evaluate_b2(
        config:           dict,
        bst:              "xgb.Booster",
        X_aug_map:        "Dict[str, np.ndarray]",
        y_global:         "np.ndarray",
        val_idx:          "np.ndarray",
        test_idx:         "np.ndarray",
        b1_results:       "Optional[Dict]" = None,
        baseline_results: "Optional[Dict]" = None) -> "Dict":
    """
    使用 ExtendedMetricsEvaluator 計算完整評估指標，並與 B1 / Baseline A 做增量比較。
 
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
    b1_results / baseline_results 均需符合 ExtendedMetricsEvaluator.evaluate()
    的回傳結構，即 results[split]['AP'] 可讀取 AUCPR 值。
    """
    import numpy as np
    import xgboost as xgb
    from utils.metrics_extended import ExtendedMetricsEvaluator
    from utils.metrics import HardwareProfiler
 
    print("\n" + "=" * 70)
    print("[B2 Eval] XGBoost + PIT 無符號度數 + 符號圖特徵 評估啟動")
    print("=" * 70)
 
    y_val_true  = y_global[val_idx]
    y_test_true = y_global[test_idx]
 
    d_val  = xgb.DMatrix(X_aug_map['X_aug_val'][val_idx],   feature_names=B2_FEAT_NAMES)
    d_test = xgb.DMatrix(X_aug_map['X_aug_test'][test_idx], feature_names=B2_FEAT_NAMES)
 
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
    ext_eval.print_report(ext_results, header="B2 Extended Metrics")
 
    # ── 硬體資源報告 ────────────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print(" # 硬體資源吃載報告 (Hardware Profiling)")
    print("-" * 60)
    for k, v in metrics_hw.items():
        print(f"  * {k:<18}: {v:.2f} MB")
 
    # ── 增量比較 I：B2 vs B1（量化 DSL5 符號圖特徵的獨立增益）──────────────────
    # 注意：b1_results 須為 ExtendedMetricsEvaluator.evaluate() 的回傳結構，
    #       使用 b1_results[split]['AP'] 存取 AUCPR。
    if b1_results is not None:
        print("\n" + "=" * 70)
        print(" # 增量比較 I (B2 vs B1)  ← 量化符號圖特徵（DSL5）的獨立增益")
        print("=" * 70)
        for split in ['val', 'test']:
            b2_aucpr = ext_results[split]['AP']
            b1_aucpr = b1_results.get(split, {}).get('AP', None)
            if b1_aucpr is not None:
                delta = b2_aucpr - b1_aucpr
                sign  = "+" if delta >= 0 else ""
                badge = "↑ 符號圖有效！" if delta > 0 else "↓ 需檢視覆寫規則" if delta < 0 else "→ 持平"
                print(f"  [{split.upper()}] AUCPR: B1={b1_aucpr:.4f} | "
                      f"B2={b2_aucpr:.4f} | Delta={sign}{delta:.4f}  {badge}")
            else:
                print(f"  [{split.upper()}] B1 結果不可用（b1_results['{split}']['AP'] 缺失），跳過比較。")
 
    # ── 增量比較 II：B2 vs Baseline A（量化圖特徵工程的整體增益）───────────────
    if baseline_results is not None:
        print("\n" + "=" * 70)
        print(" # 增量比較 II (B2 vs Baseline A)  ← 量化圖特徵工程的整體增益")
        print("=" * 70)
        for split in ['val', 'test']:
            b2_aucpr   = ext_results[split]['AP']
            base_aucpr = baseline_results.get(split, {}).get('AP', None)
            if base_aucpr is not None:
                delta = b2_aucpr - base_aucpr
                sign  = "+" if delta >= 0 else ""
                print(f"  [{split.upper()}] AUCPR: Baseline={base_aucpr:.4f} | "
                      f"B2={b2_aucpr:.4f} | Delta={sign}{delta:.4f}")
            else:
                print(f"  [{split.upper()}] Baseline 結果不可用，跳過比較。")
 
    # ── 學術消融定位 ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" [學術定位] B2 消融點：")
    print(f"   AP/AUCPR(Val)  = {ext_results['val']['AP']:.4f}")
    print(f"   AP/AUCPR(Test) = {ext_results['test']['AP']:.4f}")
    print(f"   F1(Test)       = {ext_results['test']['F1']:.4f}  "
          f"[95% CI: {ext_results['test']['F1_95CI_lo']:.4f}, "
          f"{ext_results['test']['F1_95CI_hi']:.4f}]")
    print(" [設計說明] B2 = Pure XGBoost + PIT Degree Features + Signed Graph Features")
    print("          （目標函數仍為 binary:logistic，無 Laplacian 正則化）")
    print(" [下一步] B3 將在 B2 基礎上掛載 DSL6 Signed Laplacian + DSL7 ObjectiveWrapper，")
    print("          若 B3.AUCPR > B2.AUCPR，即可論證 Laplacian 正則化的獨立增益。")
    print("=" * 70)
 
    # ── 回傳（整合 hw，保持與 evaluate_b1 一致的頂層結構）──────────────────────
    ext_results['hw'] = metrics_hw
    return ext_results


# ══════════════════════════════════════════════════════════════════════════════
# Section 8：主程式入口
# ══════════════════════════════════════════════════════════════════════════════

def run_b2(
        config_path:      str = 'configs/dgraph_fin.yaml',
        b1_results:       Optional[Dict] = None,
        baseline_results: Optional[Dict] = None) -> Dict:
    """
    完整執行 B2 實驗並回傳評估結果字典。

    可被外部呼叫：
        from train_b1 import run_b1
        from train_b2 import run_b2
        b1_res = run_b1()
        b2_res = run_b2(b1_results=b1_res)
    """
    config = load_config(config_path)

    print("\n" + "=" * 70)
    print(" B2：XGBoost + OOT + PIT + 無符號度數特徵 + 動態符號鄰接矩陣特徵")
    print(" 新增模組 (DSL5): 3.2.1 連續權重映射 | 3.2.2 啟發式符號賦值 | 3.2.3 CSR 壓縮")
    print(" 消融角色：w/ Signed Graph Features, w/o Laplacian Regularization")
    print("=" * 70)

    # ── 資料載入 ───────────────────────────────────────────────────────────────
    (X_global, y_global,
     node_birth_times,
     src_arr, dst_arr,
     edge_timestamps,
     edges_df) = load_raw_data(config)

    # ── 訓練邊界快照（用於 leakage audit）──────────────────────────────────────
    train_end   = config['temporal_splits']['train_end']
    train_edges = edges_df[edges_df['timestamp'] <= train_end].copy()

    # ── [3.1.1] OOT 切分 + 稽核 ────────────────────────────────────────────────
    train_idx, val_idx, test_idx = build_oot_splits(
        config, y_global, node_birth_times, train_edges
    )
    print_split_summary(y_global, train_idx, val_idx, test_idx)

    # ── [3.1.2 / 3.1.3 / 3.2.x B1+B2] PIT 快照 + 特徵擴增（26 維）──────────────
    X_aug_map = build_augmented_features_b2(
        config, X_global, y_global, edges_df, node_birth_times
    )

    # ── 訓練 ────────────────────────────────────────────────────────────────────
    bst = train_b2(config, X_aug_map, y_global, train_idx, val_idx)

    # ── 評估 ────────────────────────────────────────────────────────────────────
    results = evaluate_b2(
        config, bst, X_aug_map, y_global,
        val_idx, test_idx,
        b1_results=b1_results,
        baseline_results=baseline_results,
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

    run_b2(config_path=cfg_path)
