# 檔案位置：./train_b3.py  (專案根目錄)
#
# ════════════════════════════════════════════════════════════════════════════════
# B3：B2 + 動態符號圖拉普拉斯正則化目標函數 (Custom Objective via DSL6/7/8)
# (XGBoost with Signed Graph Laplacian-Regularized Custom Objective)
# ════════════════════════════════════════════════════════════════════════════════
#
# 研究定位 (Research Positioning)
# ──────────────────────────────
# 此腳本是 DSLRGBoost 第三個 bottom-up 建構里程碑：
#
#   train_b2.py (Milestone B2)                          ← 上一步
#     ├── [3.1.x] OOT + PIT 圖快照 + Burn-in 拓樸閘門
#     ├── [3.2.1~3.2.3] 動態符號鄰接矩陣 W ∈ [-1, 1]
#     │     └── 萃取出 6 維符號圖特徵 (signed_*_strength, pos/neg_*_count)
#     │       → 最終輸入維度：17 + 3 + 6 = 26 維
#     └── 目標函數仍為原生 binary:logistic (無 Laplacian 正則化)
#         ↓ 本腳本在 B2 的 26 維特徵基礎上，新增完整的 DSL6/7/8 損失函數層
#
#   train_b3.py (Milestone B3)                          ← 本腳本
#     ├── [繼承 B2 全部 26 維特徵 + 符號 CSR]
#     ├── [3.3.1] 符號圖拉普拉斯矩陣  L̄ = D̄ - W̄
#     │     └── DSL6 流水線 (六段式)：
#     │         SignedMatrixValidator         → 進入代數運算前的物理體檢
#     │       → AbsoluteDegreeExtractor       → 絕對度數 d̄ (防符號抵銷)
#     │       → DiagonalMatrixBuilder         → 稀疏對角矩陣 D̄
#     │       → SignedLaplacianGenerator      → L̄ = D̄ - W̄
#     │       → SymmetricNormalizer           → L̃ = D̄^{-1/2} L̄ D̄^{-1/2}
#     │       → SpMVLayoutOptimizer           → CSR 排序、裁切、零值剔除
#     │       → LaplacianInterpretabilityAuditor → Hub 節點力場稽核
#     ├── [3.3.2] 全局對抗性目標函數
#     │     └── Obj^(t) = Σ ℓ_focal + Ω(f_t) + (λ/2) ŷᵀ L̃ ŷ
#     │         ├── FocalLossEngine             → 極端不平衡對抗 (γ=2.0, α=0.75)
#     │         ├── SpMVTopologicalEngine       → λ L̃ ŷ ∈ ℝ^N
#     │         └── GlobalGradientAssembler     → Global → Batch 降維 + 凸性盾
#     ├── [3.3.3] 反過度平滑數學機制（隱含於 W̄ 的符號設計）
#     │     └── E⁺ → (ŷ_i - ŷ_j)² 同質吸引；E⁻ → (ŷ_i + ŷ_j)² 異質排斥
#     ├── [3.4.1] 梯度耦合困境之認知（為何需要延遲逼近）
#     ├── [3.4.2] 前一輪樹逼近法 (Lagged Approximation)
#     │     └── EMAGlobalPredictionCacheManager → f_global ← α·f_t + (1-α)·f_global
#     │         GlobalGraphUpdateCallback       → 每棵樹生長後 in-place 更新快取
#     └── [3.4.3] 毫秒級 SpMV 引擎與常數化注入
#           └── λ L̃ f^{(t-1)} 在 O(|E|) 時間內一次計算所有節點的拓樸懲罰梯度，
#               並無縫疊加到 Focal Loss 的梯度上交還 XGBoost。
#
# 核心工程設計
# ──────────────────────────────
# 1. 自定義目標函數的組裝（無 obj='binary:logistic'，由 obj=callable 取代）：
#    custom_obj(preds_t_batch, dtrain) 內部執行：
#       ① 從 cache 讀取 f_global^{(t-1)}（callback 在 t-1 結束時已寫入）
#       ② FocalLossEngine 計算 batch 上的 g_focal, h_focal
#       ③ SpMVTopologicalEngine 計算全局的 g_topo = λ L̃ f, h_topo = λ d̄
#       ④ GlobalGradientAssembler.assemble_and_shield: 把 g_topo[active] 切回
#          batch 維度、與 g_focal 相加、Hessian 凸性下界保護、強制 C-contiguous
#       ⑤ return (g, h)
#
# 2. 為什麼不直接呼叫 DSL8.DecoupledLaplacianObjective.get_decoupled_objective()？
#    其內部嘗試呼叫 self.assembler.assemble_gradients(...)，但 self.assembler
#    被綁為 SpMVTopologicalEngine，該類別沒有 assemble_gradients 方法。
#    為避開這條已知的命名不一致問題，本檔在 _make_custom_objective() 中以
#    三段式直接組裝 FocalLossEngine + SpMVTopologicalEngine + GlobalGradientAssembler，
#    完全等價於原始研究方法的數學定義，並更易於審稿時逐行對照公式 (3.3.2) 與 (3.4.3)。
#
# 3. EMA 延遲快取的數學意義（對應 3.4.2）：
#    f_global^{(t)} = α_t · f_pred^{(t)} + (1 - α_t) · f_global^{(t-1)}
#    其中 α_t 在 0..warmup_rounds 之間從 alpha_init 線性升至 alpha_final。
#    早期 α 小 → 高度相信先驗，避免雜訊主導；後期 α 大 → 拓樸張力全開。
#
# 消融學術意義
# ──────────────────────────────
# B3 的 AUCPR(Test) - B2 的 AUCPR(Test)
#   → 量化「Laplacian 正則化目標函數（DSL6/7/8）」相對於「純符號圖特徵」的獨立增益
#   → 這是論文 Table 主表格中最關鍵的一格：
#       純損失函數面的拓樸感知是否提供超出特徵工程之上的額外資訊？
#
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
import yaml
import time
import os
import sys
from typing import Tuple, Dict, Optional, Callable

# ─── 路徑設定 ──────────────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ─── DSL3：嚴格 OOT 切分與稽核 ─────────────────────────────────────────────────
from utils.DSL3_oot_split import (
    TemporalDataSplitter,
    TopologicalFeatureExtractor,
    DataLeakageAuditor,
)

# ─── DSL4：PIT 快照管線與 COO 建構器 ───────────────────────────────────────────
from utils.DSL4_pit_csr import (
    TemporalCOOBuilder,
)

# ─── DSL5：動態符號鄰接矩陣管線 ─────────────────────────────────────────────────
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

# ─── DSL6：符號圖拉普拉斯矩陣建構（B3 新增核心） ─────────────────────────────────
from utils.DSL6_signed_laplacian import (
    SignedMatrixValidator,
    AbsoluteDegreeExtractor,
    DiagonalMatrixBuilder,
    SignedLaplacianGenerator,
    SymmetricNormalizer,
    SpMVLayoutOptimizer,
    LaplacianInterpretabilityAuditor,
)

# ─── DSL7：自定義目標函數三大引擎（B3 新增核心） ─────────────────────────────────
from utils.DSL7_obj_function import (
    FocalLossEngine,
    SpMVTopologicalEngine,
    GlobalGradientAssembler,
)

# ─── DSL8：延遲預測快取與訓練 Callback（B3 新增核心） ───────────────────────────
from utils.DSL8_lagged_caching import (
    EMAGlobalPredictionCacheManager,
    GlobalGraphUpdateCallback,
)

# ─── 共用評估工具 ───────────────────────────────────────────────────────────────
from utils.metrics import MetricsEvaluator, HardwareProfiler


# ══════════════════════════════════════════════════════════════════════════════
# 常數定義（與 B2 完全對齊，確保 26 維特徵命名一致以利 Importance 解讀）
# ══════════════════════════════════════════════════════════════════════════════

_SIGNED_FEAT_NAMES = [
    'signed_out_strength', 'signed_in_strength',
    'pos_out_count', 'neg_out_count',
    'pos_in_count', 'neg_in_count',
]
_UNSIGNED_FEAT_NAMES = ['hist_out_degree', 'hist_in_degree', 'hist_total_degree']
B3_FEAT_NAMES = (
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
# Section 1：原始資料載入（與 train_b2.py 對齊）
# ══════════════════════════════════════════════════════════════════════════════

def _derive_node_birth_times(
        src_arr:            np.ndarray,
        dst_arr:            np.ndarray,
        edge_timestamps:    np.ndarray,
        total_nodes:        int,
        warmup_placeholder: int = -1) -> np.ndarray:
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
    """載入原始 NPZ 資料，並建構供後續管線使用的基礎資料結構。"""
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
    edges_df = edges_df.sort_values('timestamp').reset_index(drop=True)
    print(f"   * 邊界總數: {len(edges_df):,} | 時間範圍: "
          f"[{edges_df['timestamp'].min()}, {edges_df['timestamp'].max()}] | "
          f"耗時: {(time.perf_counter()-t_df)*1000:.1f} ms")

    X_raw.flags.writeable = False
    y_raw.flags.writeable = False

    return X_raw, y_raw, node_birth_times, src_arr, dst_arr, edge_timestamps_raw, edges_df


# ══════════════════════════════════════════════════════════════════════════════
# Section 2：OOT 切分（與 train_b2.py 完全對齊）
# ══════════════════════════════════════════════════════════════════════════════

def build_oot_splits(
        config:           dict,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray,
        train_edges:      pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    print("\n" + "=" * 70)
    print("[3.1.1] 嚴格 Out-of-Time (OOT) 切分")
    print("=" * 70)

    labels_series = pd.Series(y_global)
    splitter      = TemporalDataSplitter(config)
    split_mask    = splitter.generate_split_mask(labels_series, node_birth_times)

    auditor = DataLeakageAuditor(config)
    auditor.execute_audit(split_mask, train_edges)

    train_idx = np.where(split_mask.values == 0)[0]
    val_idx   = np.where(split_mask.values == 1)[0]
    test_idx  = np.where(split_mask.values == 2)[0]

    return train_idx, val_idx, test_idx


def print_split_summary(y_global, train_idx, val_idx, test_idx) -> None:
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
# Section 3：PIT 快照 + 26 維增強特徵（B2 邏輯，內含 W_final 副產物的快取）
# ══════════════════════════════════════════════════════════════════════════════

def _build_pit_snapshot(edges_df: pd.DataFrame, phase: str, cutoff_t: int) -> pd.DataFrame:
    print(f"\n-> [3.1.2] PIT 圖快照建立 | 階段: {phase.upper()} | 截斷點: T<={cutoff_t}")
    t0 = time.perf_counter()
    snapshot = edges_df[edges_df['timestamp'] <= cutoff_t].copy()
    dropped  = len(edges_df) - len(snapshot)
    print(f"   * 快照邊數: {len(snapshot):,} | 剔除未來邊: {dropped:,} "
          f"({dropped/len(edges_df)*100:.2f}%) | 耗時: {(time.perf_counter()-t0)*1000:.1f} ms")
    assert snapshot['timestamp'].max() <= cutoff_t, "[CRITICAL] PIT 快照中殘留未來邊！"
    return snapshot.reset_index(drop=True)


def _check_topological_gating(config: dict, snapshot: pd.DataFrame) -> Tuple[bool, float]:
    burn_in_min_edges = config.get('regularization_gating', {}).get('burn_in_min_edges', 10000)
    current_edges     = len(snapshot)

    is_active = current_edges >= burn_in_min_edges
    lambda_t  = config.get('regularization_gating', {}).get('base_lambda', 0.1) if is_active else 0.0

    status = "ON  (穩態拓樸期)" if is_active else "OFF (雜訊預熱期)"
    print(f"\n-> [3.1.3 / 3.4 閘門] 邊數: {current_edges:,} | "
          f"閾值: {burn_in_min_edges:,} | 狀態: {status} | λ_t = {lambda_t}")
    return is_active, lambda_t


def _extract_unsigned_degrees(config, snapshot, total_nodes, phase, is_gating_on) -> np.ndarray:
    if not is_gating_on:
        print(f"\n-> [Unsigned Degree | {phase.upper()}] 閘門關閉，回傳全零度數特徵")
        return np.zeros((total_nodes, 3), dtype=np.float32)

    extractor = TopologicalFeatureExtractor(config, total_nodes)
    degree_df = extractor.compute_historical_degrees(snapshot, phase)
    out_col, in_col, total_col = (
        f'hist_out_degree_{phase}', f'hist_in_degree_{phase}', f'hist_total_degree_{phase}'
    )
    return np.stack([
        degree_df[out_col].values, degree_df[in_col].values, degree_df[total_col].values
    ], axis=1).astype(np.float32)


def _build_coo_arrays(config: dict, snapshot: pd.DataFrame):
    builder = TemporalCOOBuilder(config)
    return builder.build_from_dataframe(snapshot, phase="signed_init")


def _run_dsl5_sign_pipeline(
        config:      dict,
        X_global:    np.ndarray,
        y_global:    np.ndarray,
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        phase:       str) -> np.ndarray:
    """執行 DSL5 五段式管線 → 回傳 W_final ∈ [-1, 1]^|E|（B2 中已詳述各段意義）。"""
    print(f"\n[DSL5 Pipeline | {phase.upper()}] 邊數 = {len(row_indices):,}")

    aligner = PITFeatureAligner(config)
    X_src, X_dst, _ = aligner.align_edge_features(X_global, row_indices, col_indices)

    W_base, init_metrics = UnsupervisedSignInitializer(config).compute_base_weights(X_src, X_dst)
    print(f"   * [3.2.1] cosine init → pos={init_metrics['pos_ratio']:.3f}, "
          f"neg={init_metrics['neg_ratio']:.3f}, mean={init_metrics['mean_weight']:+.4f}")

    FeatureDivergenceProfiler(config).profile_features(X_global, y_global)
    W_homo, homo_m = DomainKnowledgeOverwriter(config).apply_homophilic_rules(W_base, X_src, X_dst)
    W_het, het_m   = MultiDimensionalHeteroOverwriter(config).apply_heterophilic_rules(W_homo, X_src, X_dst)
    W_cal, _       = WeightTemperatureScaler(config).calibrate_weights(W_het)
    audit          = SignedGraphAuditor(config).audit_final_weights(W_cal)

    print(f"   * [3.2.2] 同質覆寫: {homo_m['overwritten_edges']:,} | "
          f"異質覆寫: {het_m['overwritten_edges']:,}")
    if audit.get('total_edges', 0) > 0:
        d = audit['distribution']
        print(f"   * [審查] 正向: {d['positive']:,} | 負向: {d['negative']:,} | 零: {d['zero']:,}")

    return W_cal  # (|E|,) float32


def _build_signed_csr(
        config:      dict,
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        W_final:     np.ndarray,
        total_nodes: int) -> sp.csr_matrix:
    """[3.2.3] 將 W_final 透過 O(1) 指標替換寫入 CSR。"""
    csr_mat = sp.csr_matrix(
        (np.ones(len(row_indices), dtype=np.float32), (row_indices, col_indices)),
        shape=(total_nodes, total_nodes)
    )
    csr_mat.sum_duplicates()
    signed_csr, m = DynamicCSRUpdater(config).update_inplace(csr_mat, W_final)
    print(f"   * [3.2.3] Signed CSR | NNZ={m['updated_nnz']:,} | "
          f"is_signed={m['is_signed_graph']} | mem={m['final_memory_mb']:.2f} MB")
    return signed_csr


def _extract_signed_features(
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        W_final:     np.ndarray,
        total_nodes: int) -> np.ndarray:
    """[3.2.3 B2 擴充] 從 Signed COO 萃取 6 維節點符號特徵。"""
    pos_mask = W_final > 0
    neg_mask = W_final < 0

    signed_out_strength = np.zeros(total_nodes, dtype=np.float32)
    signed_in_strength  = np.zeros(total_nodes, dtype=np.float32)
    np.add.at(signed_out_strength, row_indices, W_final)
    np.add.at(signed_in_strength,  col_indices, W_final)

    pos_out_count = np.bincount(row_indices[pos_mask], minlength=total_nodes).astype(np.float32)
    neg_out_count = np.bincount(row_indices[neg_mask], minlength=total_nodes).astype(np.float32)
    pos_in_count  = np.bincount(col_indices[pos_mask], minlength=total_nodes).astype(np.float32)
    neg_in_count  = np.bincount(col_indices[neg_mask], minlength=total_nodes).astype(np.float32)

    return np.stack([
        signed_out_strength, signed_in_strength,
        pos_out_count, neg_out_count, pos_in_count, neg_in_count
    ], axis=1)


def build_augmented_features_b3(
        config:           dict,
        X_global:         np.ndarray,
        y_global:         np.ndarray,
        edges_df:         pd.DataFrame
        ) -> Tuple[Dict[str, np.ndarray], Dict[str, sp.csr_matrix]]:
    """
    建立三個 PIT 時間點下的 26 維特徵矩陣（同 B2），並額外回傳「train 階段的 Signed CSR」
    供 Section 4 拉普拉斯矩陣建構使用，避免重複跑 DSL5 五段式管線。

    PIT 防穿越策略
    ──────────────
    Train : T <= train_end 快照
    Val   : T <= train_end 快照（不偷看驗證期邊界）
    Test  : T <= val_end   快照（不偷看測試期邊界）

    回傳
    ────
    X_aug_map  : {'X_aug_train', 'X_aug_val', 'X_aug_test'} → 各為 (N, 26) float32
    csr_map    : {'train': signed_csr_train, ...} → 給 DSL6 用的 Signed CSR
    """
    print("\n" + "=" * 70)
    print("[B3 Feature Pipeline] PIT 快照 + 無符號度數 + 動態符號鄰接矩陣特徵")
    print("=" * 70)

    total_nodes = config.get('dataset', {}).get('total_nodes', len(X_global))
    train_end   = config['temporal_splits']['train_end']
    val_end     = config['temporal_splits']['val_end']

    X_aug_map: Dict[str, np.ndarray] = {}
    csr_map:   Dict[str, sp.csr_matrix] = {}

    for phase, cutoff_t in [('train', train_end), ('val', train_end), ('test', val_end)]:
        print(f"\n{'═'*60}\n 階段: {phase.upper()} | 截點: T<={cutoff_t}\n{'═'*60}")

        snapshot              = _build_pit_snapshot(edges_df, phase, cutoff_t)
        is_active, _          = _check_topological_gating(config, snapshot)
        unsigned_deg_arr      = _extract_unsigned_degrees(config, snapshot, total_nodes, phase, is_active)

        if not is_active:
            print(f"-> [Signed Feats | {phase.upper()}] 閘門關閉，符號圖特徵全 0")
            signed_feats = np.zeros((total_nodes, 6), dtype=np.float32)
            signed_csr   = None
        else:
            row_idx, col_idx, _, _ = _build_coo_arrays(config, snapshot)
            W_final      = _run_dsl5_sign_pipeline(config, X_global, y_global, row_idx, col_idx, phase)
            signed_csr   = _build_signed_csr(config, row_idx, col_idx, W_final, total_nodes)
            signed_feats = _extract_signed_features(row_idx, col_idx, W_final, total_nodes)

        X_aug = np.concatenate([X_global, unsigned_deg_arr, signed_feats], axis=1)
        X_aug_map[f'X_aug_{phase}'] = X_aug
        csr_map[phase] = signed_csr

        print(f"   * [{phase.upper()}] 特徵維度: {X_aug.shape} (17 + 3 + 6)")

    return X_aug_map, csr_map


# ══════════════════════════════════════════════════════════════════════════════
# Section 4：DSL6 符號拉普拉斯矩陣建構（B3 新增核心，對應 3.3.1）
# ══════════════════════════════════════════════════════════════════════════════

def build_signed_laplacian(
        config:     dict,
        signed_csr: sp.csr_matrix
        ) -> Tuple[Optional[sp.csr_matrix], Optional[np.ndarray], Dict]:
    """
    [3.3.1] 從 Signed CSR (W̄) 建構對稱正規化的符號拉普拉斯矩陣 L̃。

    DSL6 流水線（六段防護鏈）
    ─────────────────────────
    Step 1 [6.1] SignedMatrixValidator            進入代數運算前的物理體檢 (NaN/Inf/界限)
    Step 2 [6.2] AbsoluteDegreeExtractor          d̄_ii = Σ_j |W̄_ij|（解決符號抵銷）
    Step 3 [6.3] DiagonalMatrixBuilder            把 d̄ 蓋成 CSR 對角矩陣 D̄
    Step 4 [6.4] SignedLaplacianGenerator         L̄ = D̄ - W̄ （核心定義）
    Step 5 [6.5] SymmetricNormalizer              L̃ = D̄^{-1/2} L̄ D̄^{-1/2}（譜穩定）
    Step 6 [6.6] SpMVLayoutOptimizer              CSR clip / eliminate_zeros / sort_indices
    Step 7 [6.7] LaplacianInterpretabilityAuditor 抓 hub 節點驗證反平滑張力結構

    回傳
    ────
    L_tilde : 對稱正規化的符號拉普拉斯矩陣 (CSR)
    d_bar   : 絕對度數向量 (N,)
    metrics : 各階段稽核 dict（供日誌/論文）
    """
    print("\n" + "=" * 70)
    print("[3.3.1 / DSL6] 動態符號圖拉普拉斯矩陣建構流水線")
    print("=" * 70)

    if signed_csr is None or signed_csr.nnz == 0:
        print("-> [Skip] Signed CSR 為空（拓樸預熱期）→ Laplacian 跳過建構，λ_t 已=0")
        return None, None, {'skipped': True}

    metrics: Dict = {}

    # Step 1：完整性校驗 -------------------------------------------------------
    print("\n-> [DSL6 Step 1 / 6.1] SignedMatrixValidator：權重物理體檢")
    _, _, _, m1 = SignedMatrixValidator(config).validate_and_extract(signed_csr)
    print(f"   * NNZ={m1['nnz']:,} | range=[{m1['min_val']:+.4f}, {m1['max_val']:+.4f}] | "
          f"NaN={m1['has_nan']} | Inf={m1['has_inf']} | 耗時 {m1['elapsed_ms']:.2f} ms")
    metrics['validator'] = m1

    # Step 2：絕對度數萃取 -----------------------------------------------------
    print("\n-> [DSL6 Step 2 / 6.2] AbsoluteDegreeExtractor：d̄ = Σ |W̄|")
    d_bar, m2 = AbsoluteDegreeExtractor(config).compute_absolute_degree(signed_csr)
    print(f"   * 孤立節點修補: {m2['isolated_nodes_fixed']:,} | "
          f"嚴重抵銷節點: {m2['severe_cancellation_nodes']:,}")
    print(f"   * d̄ 最大: {m2['max_absolute_degree']:.2f} | 平均: {m2['mean_absolute_degree']:.4f}")
    metrics['abs_degree'] = m2

    # Step 3：對角矩陣建構 -----------------------------------------------------
    print("\n-> [DSL6 Step 3 / 6.3] DiagonalMatrixBuilder：稀疏對角 D̄")
    D_bar_mat, m3 = DiagonalMatrixBuilder(config).build_sparse_diagonal(d_bar)
    print(f"   * D̄ shape={m3['shape']} | NNZ={m3['nnz']:,} | "
          f"sparse={m3['memory_mb']:.2f} MB ↔ dense_thr={m3['dense_memory_tb']:.2f} TB")
    metrics['diag'] = m3

    # Step 4：未正規化拉普拉斯 L̄ = D̄ - W̄ -----------------------------------
    print("\n-> [DSL6 Step 4 / 6.4] SignedLaplacianGenerator：L̄ = D̄ - W̄")
    L_bar, m4 = SignedLaplacianGenerator(config).compute_laplacian(D_bar_mat, signed_csr)
    print(f"   * L̄ NNZ={m4['nnz']:,} | mem={m4['final_memory_mb']:.2f} MB | "
          f"peak={m4['peak_memory_mb']:.2f} MB | 耗時 {m4['elapsed_ms']:.2f} ms")
    metrics['laplacian'] = m4

    # Step 5：對稱正規化 L̃ = D̄^{-1/2} L̄ D̄^{-1/2} ----------------------------
    print("\n-> [DSL6 Step 5 / 6.5] SymmetricNormalizer：L̃ = D̄^{-1/2} L̄ D̄^{-1/2}")
    L_tilde, m5 = SymmetricNormalizer(config).normalize(L_bar, d_bar)
    print(f"   * L̃ NNZ={m5['nnz']:,} | 有效節點 diag mean={m5['diag_mean_valid']:.4f} | "
          f"data range=[{m5['mat_min']:+.4f}, {m5['mat_max']:+.4f}]")
    metrics['symmetric'] = m5

    # Step 6：SpMV 佈局優化 ----------------------------------------------------
    print("\n-> [DSL6 Step 6 / 6.6] SpMVLayoutOptimizer：CSR clip / eliminate / sort")
    L_tilde, m6 = SpMVLayoutOptimizer(config).optimize(L_tilde)
    print(f"   * 終 NNZ={m6['final_nnz']:,} | 剔除零值={m6.get('zeros_eliminated', 0):,} | "
          f"final mem={m6['final_memory_mb']:.2f} MB")
    metrics['spmv_opt'] = m6

    # Step 7：Hub 節點力場稽核（對應 3.3.3 反平滑物理意義） ---------------------
    print("\n-> [DSL6 Step 7 / 6.7] LaplacianInterpretabilityAuditor：Hub 節點力場剖析")
    auditor   = LaplacianInterpretabilityAuditor(config)
    hub_node  = auditor.find_hub_node(L_tilde)
    hub_audit = auditor.audit_node(L_tilde, hub_node)
    print(f"   * Hub 節點 ID={hub_audit['node_id']} | degree_nnz={hub_audit['degree_nnz']:,}")
    print(f"   * 自體慣性 diag={hub_audit['diag_val']:+.4f} | row_sum={hub_audit['row_sum']:+.4f}")
    print(f"   * 異質推斥力(max)={hub_audit['max_repulsion']:+.4f} (邊數 {hub_audit['repulsion_edge_count']}) | "
          f"同質吸引力(max)={hub_audit['max_attraction']:+.4f} (邊數 {hub_audit['attraction_edge_count']})")
    metrics['hub_audit'] = hub_audit

    return L_tilde, d_bar, metrics


# ══════════════════════════════════════════════════════════════════════════════
# Section 5：自定義目標函數（DSL7 + DSL8，對應 3.3.2 / 3.4.x）
# ══════════════════════════════════════════════════════════════════════════════

def _make_custom_objective(
        focal_engine:  FocalLossEngine,
        spmv_engine:   SpMVTopologicalEngine,
        assembler:     GlobalGradientAssembler,
        cache_manager: EMAGlobalPredictionCacheManager,
        L_tilde:       Optional[sp.csr_matrix],
        d_bar:         Optional[np.ndarray],
        lambda_t:      float,
        active_indices: np.ndarray) -> Callable:
    """
    建構符合 XGBoost obj=callable 簽名的閉包，組裝以下三段（對應論文 3.3.2 / 3.4.3）：

      1. ℓ_focal 的 (g_focal, h_focal)             : O(B) 在 batch 維度
      2. (λ/2) ŷᵀ L̃ ŷ 的 (g_topo, h_topo) 全局解  : O(|E|) 在 N 維度
      3. assemble_and_shield                        : 從 N 維度切回 B 維度 + 凸性盾

    為什麼 lagged？─────────────────────────────────────────────
    對應 3.4.1：g_topo 計算需要 ŷ_j ∀ j ∈ N(i)，這些值在第 t 棵樹生長中
                還沒確定，會造成跨樣本依賴 → 平行直方圖建構崩壞。
    對應 3.4.2：把所有 ŷ_j 凍結為 t-1 步驟的快取值（由 callback 維護），
                整個 N 維 SpMV 變成「用常數陣列乘以 L̃」，O(|E|) 內全部算完。

    為什麼不直接用 DSL8.DecoupledLaplacianObjective？─────────
    它呼叫 self.assembler.assemble_gradients(...)，但 self.assembler 被綁為
    SpMVTopologicalEngine（沒有 assemble_gradients）。這裡手動三段式組裝，
    語意完全等價於 3.3.2/3.4.3 的數學定義，並避開該命名不一致。
    """
    # ── lambda_t = 0（預熱期關閉拓樸力場）的快速通道 ────────────────────────────
    if lambda_t == 0.0 or L_tilde is None or d_bar is None:
        def custom_obj_zero_topo(preds_t_batch: np.ndarray, dtrain: xgb.DMatrix):
            labels = dtrain.get_label()
            g, h   = focal_engine.compute_focal_derivatives(preds_t_batch, labels)
            # 仍走 assemble_and_shield 以套用凸性下限與 C-contiguous 防護
            zeros_g = np.zeros_like(cache_manager.f_global, dtype=np.float32)
            zeros_h = np.zeros_like(cache_manager.f_global, dtype=np.float32)
            return assembler.assemble_and_shield(
                g_focal_batch=g, h_focal_batch=h,
                g_topo_global=zeros_g, h_topo_global=zeros_h,
                active_indices=active_indices,
            )
        return custom_obj_zero_topo

    # ── 標準路徑：拓樸 + Focal 雙重力場融合 ───────────────────────────────────
    def custom_obj(preds_t_batch: np.ndarray, dtrain: xgb.DMatrix):
        labels_batch = dtrain.get_label()

        # ① 取得 t-1 全域快取（已由 callback 在 t-1 結束時 EMA 更新）
        f_global_view = cache_manager.get_global_state().view()
        f_global_view.flags.writeable = False  # 避免 SpMV 內部誤修改

        # ② 表格基礎梯度（B 維度）
        g_focal, h_focal = focal_engine.compute_focal_derivatives(preds_t_batch, labels_batch)

        # ③ 拓樸全域梯度（N 維度，內含 SpMV 與 gradient_clip）
        g_topo_global, h_topo_global = spmv_engine.compute_topological_derivatives(
            f_global_t_minus_1=f_global_view,
            L_tilde=L_tilde,
            d_bar=d_bar,
            lambda_t=lambda_t,
        )

        # ④ Global → Batch 降維 + 雙重力場相加 + 凸性盾 + C-contiguous 強制
        g_final, h_final = assembler.assemble_and_shield(
            g_focal_batch=g_focal,
            h_focal_batch=h_focal,
            g_topo_global=g_topo_global,
            h_topo_global=h_topo_global,
            active_indices=active_indices,
        )
        return g_final, h_final

    return custom_obj


# ══════════════════════════════════════════════════════════════════════════════
# Section 6：B3 訓練主迴圈
# ══════════════════════════════════════════════════════════════════════════════

def train_b3(
        config:     dict,
        X_aug_map:  Dict[str, np.ndarray],
        csr_map:    Dict[str, sp.csr_matrix],
        y_global:   np.ndarray,
        train_idx:  np.ndarray,
        val_idx:    np.ndarray) -> Tuple[xgb.Booster, Dict]:
    """
    B3 訓練：以自定義目標函數驅動 XGBoost。

    流程概覽
    ────────
    1. [DSL6] 從 csr_map['train'] 建構 L̃, d̄
    2. [DSL4 閘門] 估算 λ_t（與 DSL5 特徵階段共享同一閾值）
    3. [DSL7] 實例化 FocalLossEngine / SpMVTopologicalEngine / GlobalGradientAssembler
    4. [DSL8] 建立 EMAGlobalPredictionCacheManager 並初始化 f_global
    5. 組裝 custom_obj 閉包（Section 5）
    6. [DSL8] 掛載 GlobalGraphUpdateCallback：每棵樹生長後對 dglobal 推論並 EMA 更新快取
    7. xgb.train（obj=custom_obj, callbacks=[callback]）
    """
    print("\n" + "=" * 70)
    print("[B3 Train] XGBoost + Signed-Laplacian 自定義目標函數")
    print("=" * 70)

    total_nodes = config.get('dataset', {}).get('total_nodes', y_global.shape[0])

    # ── 1. 建構 L̃ 與 d̄（對應 3.3.1） ──────────────────────────────────────────
    L_tilde, d_bar, _ = build_signed_laplacian(config, csr_map.get('train'))

    # ── 2. 估算 λ_t（與 DSL4 閘門邏輯一致）──────────────────────────────────────
    snapshot_nnz = csr_map['train'].nnz if csr_map.get('train') is not None else 0
    burn_in_min  = config.get('regularization_gating', {}).get('burn_in_min_edges', 10000)
    base_lambda  = config.get('regularization_gating', {}).get('base_lambda', 0.1)
    lambda_t     = base_lambda if snapshot_nnz >= burn_in_min else 0.0
    print(f"\n-> [3.4 閘門] train_csr.nnz={snapshot_nnz:,} | 閾值={burn_in_min:,} | λ_t={lambda_t}")

    # ── 3. 實例化 DSL7 三大引擎（對應 3.3.2 / 3.4.3）────────────────────────────
    focal_engine = FocalLossEngine(config)
    spmv_engine  = SpMVTopologicalEngine(config)
    assembler    = GlobalGradientAssembler(config)
    print(f"\n-> [DSL7] FocalLoss(γ={focal_engine.gamma}, α={focal_engine.alpha}) | "
          f"SpMV clip={spmv_engine.clip_val} | Assembler eps_h={assembler.eps:.0e}")

    # ── 4. 初始化 EMA 全域快取（對應 3.4.2）─────────────────────────────────────
    cache_manager = EMAGlobalPredictionCacheManager(config)
    f_global_init = cache_manager.initialize_window_cache()
    print(f"-> [DSL8] EMA cache 初始化：先驗 logit={cache_manager.initial_logit:+.4f} "
          f"(prior_p={cache_manager.prior_prob:.4f}) | warmup={cache_manager.warmup_rounds} | "
          f"α: {cache_manager.alpha_init} → {cache_manager.alpha_final}")

    # ── 5. 建構 DMatrix（含 dglobal 供 callback 用）─────────────────────────────
    X_train = X_aug_map['X_aug_train'][train_idx]
    X_val   = X_aug_map['X_aug_val'][val_idx]
    y_train = y_global[train_idx].astype(np.float32)
    y_val   = y_global[val_idx].astype(np.float32)

    print(f"\n-> [DMatrix] train={X_train.shape} | val={X_val.shape} | "
          f"global={X_aug_map['X_aug_train'].shape}")

    dtrain  = xgb.DMatrix(X_train, label=y_train, feature_names=B3_FEAT_NAMES)
    dval    = xgb.DMatrix(X_val,   label=y_val,   feature_names=B3_FEAT_NAMES)
    # dglobal：給 callback 對「全部 3.7M 節點」推論使用，特徵採用 train_end 快照（沿用訓練視角）
    dglobal = xgb.DMatrix(X_aug_map['X_aug_train'], feature_names=B3_FEAT_NAMES)

    # ── 6. 建構自定義目標函數閉包（Section 5）──────────────────────────────────
    custom_obj = _make_custom_objective(
        focal_engine  = focal_engine,
        spmv_engine   = spmv_engine,
        assembler     = assembler,
        cache_manager = cache_manager,
        L_tilde       = L_tilde,
        d_bar         = d_bar,
        lambda_t      = lambda_t,
        active_indices= train_idx.astype(np.int64),
    )

    # ── 7. 掛載 GlobalGraphUpdateCallback（DSL8）──────────────────────────────
    callback = GlobalGraphUpdateCallback(
        cache_manager = cache_manager,
        dglobal       = dglobal,
        total_nodes   = total_nodes,
    )

    # ── 8. XGBoost 超參數 ────────────────────────────────────────────────────────
    model_cfg = config.get('model', {})
    b3_cfg    = config.get('b3_xgboost', {})  # 可在 yaml 加 b3_xgboost: 段個別覆寫
    params = {
        'tree_method':        'hist',
        'max_depth':          b3_cfg.get('max_depth',         model_cfg.get('max_depth', 6)),
        'learning_rate':      b3_cfg.get('learning_rate',     model_cfg.get('learning_rate', 0.05)),
        'subsample':          b3_cfg.get('subsample',         model_cfg.get('subsample', 0.8)),
        'colsample_bytree':   b3_cfg.get('colsample_bytree',  model_cfg.get('colsample_bytree', 0.8)),
        'min_child_weight':   b3_cfg.get('min_child_weight',  model_cfg.get('min_child_weight', 5)),
        'reg_alpha':          b3_cfg.get('reg_alpha',         model_cfg.get('reg_alpha', 0.1)),
        'reg_lambda':         b3_cfg.get('reg_lambda',        1.0),
        # 注意：不指定 objective —— 改用 obj=callable
        # 注意：不再使用 scale_pos_weight，因為 Focal Loss 內含 α 已處理類別不平衡
        'eval_metric':        'aucpr',
        'verbosity':          0,
        'seed':               42,
        # base_score 預設 0.5；EMA cache 在數輪內會收斂與 XGBoost 一致
        'base_score':         float(cache_manager.prior_prob),
        'disable_default_eval_metric': 1,
    }

    num_boost_round       = b3_cfg.get('num_boost_round',       500)
    early_stopping_rounds = b3_cfg.get('early_stopping_rounds',  30)

    print(f"\n-> [Params]")
    for k, v in params.items():
        print(f"   * {k:<30}: {v}")
    print(f"   * {'num_boost_round':<30}: {num_boost_round}")
    print(f"   * {'early_stopping_rounds':<30}: {early_stopping_rounds}")
    print(f"   * {'objective':<30}: <custom_obj: Focal + λL̃ŷ>")

    # ── 9. 訓練 ────────────────────────────────────────────────────────────────
    print(f"\n-> [Training] 啟動訓練（最多 {num_boost_round} 棵樹，早停 {early_stopping_rounds}）...")
    t_train = time.perf_counter()

    evals_result = {}
    bst = xgb.train(
        params                = params,
        dtrain                = dtrain,
        num_boost_round       = num_boost_round,
        evals                 = [(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds = early_stopping_rounds,
        evals_result          = evals_result,
        obj                   = custom_obj,           # ← 3.3.2 / 3.4.3 核心
        callbacks             = [callback],           # ← 3.4.2 EMA 延遲快取
        verbose_eval          = 50,
    )

    train_elapsed  = time.perf_counter() - t_train
    best_round     = bst.best_iteration + 1
    best_val_aucpr = evals_result['val']['aucpr'][bst.best_iteration]
    print(f"\n-> [Training Done] 耗時: {train_elapsed:.2f} 秒 | "
          f"最佳輪數: {best_round} | 最佳 Val AUCPR: {best_val_aucpr:.4f}")

    # Feature Importance
    print(f"\n-> [Feature Importance] Top 15 特徵重要度 (gain):")
    importance = bst.get_score(importance_type='gain')
    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15]
    for rank, (fname, score) in enumerate(sorted_imp, 1):
        prefix = "  [符號]" if fname in _SIGNED_FEAT_NAMES else \
                 " [無符號]" if fname in _UNSIGNED_FEAT_NAMES else "  [原始]"
        print(f"   {rank:>2}. {prefix} {fname:<28}: {score:.4f}")

    train_meta = {
        'best_round':     best_round,
        'best_val_aucpr': best_val_aucpr,
        'lambda_t':       lambda_t,
        'train_elapsed':  train_elapsed,
        'evals_result':   evals_result,
    }
    return bst, train_meta


# ══════════════════════════════════════════════════════════════════════════════
# Section 7：評估
# ══════════════════════════════════════════════════════════════════════════════

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def evaluate_b3(
        bst:              xgb.Booster,
        X_aug_map:        Dict[str, np.ndarray],
        y_global:         np.ndarray,
        val_idx:          np.ndarray,
        test_idx:         np.ndarray,
        b2_results:       Optional[Dict] = None,
        b1_results:       Optional[Dict] = None,
        baseline_results: Optional[Dict] = None) -> Dict:
    """
    使用 MetricsEvaluator 計算完整指標。注意：因為使用了自定義目標函數，
    bst.predict() 預設可能仍會自動套 sigmoid（XGBoost 對 binary task 採用智慧推斷），
    為保險起見：用 output_margin=True 拿 logits → 自行 sigmoid → 餵給 MetricsEvaluator。
    """
    print("\n" + "=" * 70)
    print("[B3 Eval] Signed-Laplacian Custom Objective 評估啟動")
    print("=" * 70)

    y_val_true  = y_global[val_idx]
    y_test_true = y_global[test_idx]

    d_val  = xgb.DMatrix(X_aug_map['X_aug_val'][val_idx],   feature_names=B3_FEAT_NAMES)
    d_test = xgb.DMatrix(X_aug_map['X_aug_test'][test_idx], feature_names=B3_FEAT_NAMES)

    print(f"\n-> [Inference] 啟動硬體探針，執行推論...")
    profiler = HardwareProfiler()
    profiler.start()

    best_ntree   = bst.best_iteration + 1
    val_logits   = bst.predict(d_val,  iteration_range=(0, best_ntree), output_margin=True)
    test_logits  = bst.predict(d_test, iteration_range=(0, best_ntree), output_margin=True)
    val_prob     = _sigmoid(val_logits)
    test_prob    = _sigmoid(test_logits)

    metrics_hw = profiler.stop()

    evaluator    = MetricsEvaluator(top_k_ratios=[0.01, 0.05])
    val_metrics  = evaluator.compute_comprehensive_metrics(y_val_true,  val_prob)
    test_metrics = evaluator.compute_comprehensive_metrics(y_test_true, test_prob)

    print("\n" + "-" * 60)
    print(" # 效能評估報告 (B3: XGBoost + Signed-Laplacian Custom Objective)")
    print("-" * 60)
    print(f"【Validation Set】 (n={len(val_idx):,}, fraud={int(np.sum(y_val_true==1)):,})")
    for k, v in val_metrics.items():
        print(f"  * {k:<14}: {v:.4f}")
    print(f"\n【Test Set】 (n={len(test_idx):,}, fraud={int(np.sum(y_test_true==1)):,})")
    for k, v in test_metrics.items():
        print(f"  * {k:<14}: {v:.4f}")

    print("\n" + "-" * 60)
    print(" # 硬體資源吃載報告 (Hardware Profiling)")
    print("-" * 60)
    for k, v in metrics_hw.items():
        print(f"  * {k:<18}: {v:.2f} MB")

    # ── 三層增量比較表（B3 vs B2 vs B1 vs Baseline）─────────────────────────────
    if b2_results is not None:
        print("\n" + "=" * 70)
        print(" # 增量比較 I (B3 vs B2)  ← 量化 Laplacian 正則化（DSL6/7/8）的純粹增益")
        print("=" * 70)
        for split in ['val', 'test']:
            b3_aucpr = (val_metrics if split == 'val' else test_metrics)['AUCPR']
            b2_aucpr = b2_results.get(split, {}).get('AUCPR', None)
            if b2_aucpr is not None:
                delta = b3_aucpr - b2_aucpr
                sign  = "+" if delta >= 0 else ""
                badge = "↑ Laplacian 有效！" if delta > 0 else \
                        "↓ 需檢視 λ_t 或 EMA 排程" if delta < 0 else "→ 持平"
                print(f"  [{split.upper()}] AUCPR: B2={b2_aucpr:.4f} | "
                      f"B3={b3_aucpr:.4f} | Delta={sign}{delta:.4f}  {badge}")

    if b1_results is not None:
        print("\n" + "=" * 70)
        print(" # 增量比較 II (B3 vs B1)  ← 量化「符號圖特徵 + Laplacian 正則化」整體增益")
        print("=" * 70)
        for split in ['val', 'test']:
            b3_aucpr = (val_metrics if split == 'val' else test_metrics)['AUCPR']
            b1_aucpr = b1_results.get(split, {}).get('AUCPR', None)
            if b1_aucpr is not None:
                delta = b3_aucpr - b1_aucpr
                sign  = "+" if delta >= 0 else ""
                print(f"  [{split.upper()}] AUCPR: B1={b1_aucpr:.4f} | "
                      f"B3={b3_aucpr:.4f} | Delta={sign}{delta:.4f}")

    if baseline_results is not None:
        print("\n" + "=" * 70)
        print(" # 增量比較 III (B3 vs Baseline A)  ← 從純表格到 Topology-aware 全鏈條總增益")
        print("=" * 70)
        for split in ['val', 'test']:
            b3_aucpr   = (val_metrics if split == 'val' else test_metrics)['AUCPR']
            base_aucpr = baseline_results.get(split, {}).get('AUCPR', None)
            if base_aucpr is not None:
                delta = b3_aucpr - base_aucpr
                sign  = "+" if delta >= 0 else ""
                print(f"  [{split.upper()}] AUCPR: Baseline={base_aucpr:.4f} | "
                      f"B3={b3_aucpr:.4f} | Delta={sign}{delta:.4f}")

    # ── 學術消融定位 ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" [學術定位] B3 消融點：")
    print(f"   AUCPR(Val)  = {val_metrics['AUCPR']:.4f}")
    print(f"   AUCPR(Test) = {test_metrics['AUCPR']:.4f}")
    print(" [設計說明] B3 = B2 + Signed-Laplacian Custom Objective")
    print("           （Focal Loss + λ ŷᵀ L̃ ŷ + EMA Lagged Cache + Hessian Convexity Shield）")
    print(" [完整消融鏈]:")
    print("   Baseline A → B1 (PIT degree) → B2 (signed feats) → B3 (Laplacian obj)")
    print("   ↑ 每一段差距各自量化一個獨立貢獻，可直接對應論文 Table 1 的各列")
    print("=" * 70)

    return {'val': val_metrics, 'test': test_metrics, 'hw': metrics_hw}


# ══════════════════════════════════════════════════════════════════════════════
# Section 8：主程式入口
# ══════════════════════════════════════════════════════════════════════════════

def run_b3(
        config_path:      str = 'configs/dgraph_fin.yaml',
        b2_results:       Optional[Dict] = None,
        b1_results:       Optional[Dict] = None,
        baseline_results: Optional[Dict] = None) -> Dict:
    """
    完整執行 B3 實驗並回傳評估結果字典。

    可被外部呼叫進行完整消融鏈：
        from train_b1 import run_b1
        from train_b2 import run_b2
        from train_b3 import run_b3
        b1_res = run_b1()
        b2_res = run_b2(b1_results=b1_res)
        b3_res = run_b3(b2_results=b2_res, b1_results=b1_res)
    """
    config = load_config(config_path)

    print("\n" + "=" * 70)
    print(" B3：XGBoost + 26 維特徵 + 動態符號圖拉普拉斯正則化目標函數")
    print(" 新增模組: DSL6 (Signed Laplacian) + DSL7 (Custom Obj) + DSL8 (EMA Lagged Cache)")
    print(" 對應方法: 3.3.1 / 3.3.2 / 3.3.3 / 3.4.1 / 3.4.2 / 3.4.3")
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

    # ── [3.1.1] OOT 切分 ───────────────────────────────────────────────────────
    train_idx, val_idx, test_idx = build_oot_splits(
        config, y_global, node_birth_times, train_edges
    )
    print_split_summary(y_global, train_idx, val_idx, test_idx)

    # ── [3.1.2 / 3.1.3 / 3.2.x] PIT 快照 + 26 維特徵 + Signed CSR 副產物 ────────
    X_aug_map, csr_map = build_augmented_features_b3(
        config, X_global, y_global, edges_df
    )

    # ── 訓練（DSL6 + DSL7 + DSL8 整合）─────────────────────────────────────────
    bst, train_meta = train_b3(
        config, X_aug_map, csr_map, y_global, train_idx, val_idx
    )

    # ── 評估 ────────────────────────────────────────────────────────────────────
    results = evaluate_b3(
        bst, X_aug_map, y_global,
        val_idx, test_idx,
        b2_results=b2_results,
        b1_results=b1_results,
        baseline_results=baseline_results,
    )
    results['train_meta'] = train_meta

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

    run_b3(config_path=cfg_path)
