# 檔案位置：./train_c2.py
#
# ════════════════════════════════════════════════════════════════════════════════
# 階段 C2：Static Signed Graph Laplacian Regularization 整合 (No PIT)
# ════════════════════════════════════════════════════════════════════════════════
#
# 學術定位
# ────────
# 本腳本是純表格 XGBoost 基準 (tabular_xgboost.py / Baseline A) 之後，
# 第一個將「動態符號圖拉普拉斯正則化」(3.2~3.4 章節) 接上去的整合版本。
# 為了讓研究的累積式增益清晰可辨，本版本刻意「凍結」一些變因：
#
#   1. 不使用 PIT 歷史度數作為新增節點特徵 (X 仍為原始 17 維)
#   2. 不使用滑動時間視窗訓練 (一次性建立 train_end 的單一靜態圖譜)
#   3. lambda_t 為固定常數 (不啟用 4.4 階段的預熱期閘門排程)
#
# 如此一來，c2 與 Baseline A 之間的 AUCPR 差異，就能歸因於
# 「靜態符號圖拓樸正則化」這一單一變因。
#
# 研究方法 (3.2.1 ~ 3.4.3) 對應的實作模組
# ─────────────────────────────────────────────────────────────────────────────
#   3.2.1 Attribute-Aware Continuous Weight Mapping
#         → DSL5.UnsupervisedSignInitializer (Cosine Similarity, einsum)
#   3.2.2 Domain-Driven Heuristic Sign Assignment
#         → DSL5.DomainKnowledgeOverwriter         (同質共犯邊強制 +1)
#         → DSL5.FeatureDivergenceProfiler          (Top-K 鑑別特徵自動發現)
#         → DSL5.MultiDimensionalHeteroOverwriter   (異質偽裝邊強制 -1)
#         → DSL5.WeightTemperatureScaler            (純數學權重溫度縮放)
#   3.2.3 Sparse Pipeline & CSR Compression
#         → scipy.sparse + DSL4.DynamicCSRConstructor
#   3.3.1 Signed Graph Laplacian
#         → DSL6 全套：Validator → AbsoluteDegree → DiagonalMatrix
#                       → Generator → SymmetricNormalizer → SpMVOptimizer
#   3.3.2 Global Adversarial Objective Function
#         → DSL7.FocalLossEngine (Focal Loss 一階/二階導數)
#         → DSL7.SpMVTopologicalEngine (拓樸懲罰梯度的 SpMV 引擎)
#         → DSL7.GlobalGradientAssembler (降維融合 + 凸性防護 + C-Contiguous)
#         → models/laplacian_booster.LaplacianObjectiveFactory (XGBoost 閉包)
#   3.3.3 Mathematical Proof Against Oversmoothing
#         → 雙向力場：W ∈ [-1, 1] 已內建於 DSL5/6 的數學結構，無需額外程式碼
#   3.4.1 The Gradient Coupling Dilemma
#         → 由 3.4.2 解開
#   3.4.2 Lagged Approximation
#         → DSL8.EMAGlobalPredictionCacheManager (Zero-Copy In-place EMA)
#   3.4.3 Millisecond SpMV Engine
#         → DSL8.GlobalGraphUpdateCallback   (每棵樹後 O(|E|) 同步 f_global)
#         → DSL7.SpMVTopologicalEngine.compute_topological_derivatives
#
# 與 Baseline A 的公平性對齊
# ─────────────────────────────
#   - 完全相同的 _derive_node_birth_times、build_oot_splits、temporal_splits
#   - 完全相同的 17 維節點特徵 (不引入度數、鄰居統計等任何派生特徵)
#   - 完全相同的 MetricsEvaluator (AUCPR / ROC_AUC / Recall@K)
#   - 唯一差異：圖拓樸正則化 (3.2~3.4 整套機制)
# ════════════════════════════════════════════════════════════════════════════════

from logging import config
import os
import sys
import time
import yaml
import numpy as np
import pandas as pd
import scipy.sparse as sp
from utils.evaluate_integrated import evaluate_c2_extended
import xgboost as xgb
from typing import Tuple, Dict, Any
from sklearn.metrics import average_precision_score


# ─── 路徑設定 ─────────────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# 共用工具
from utils.metrics import MetricsEvaluator, HardwareProfiler

# DSL5：符號圖權重萃取管線 (3.2 章節)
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

# DSL6：符號拉普拉斯衍生管線 (3.3.1 章節)
from utils.DSL6_signed_laplacian import (
    SignedMatrixValidator,
    AbsoluteDegreeExtractor,
    DiagonalMatrixBuilder,
    SignedLaplacianGenerator,
    SymmetricNormalizer,
    SpMVLayoutOptimizer,
    LaplacianInterpretabilityAuditor,
)

# DSL4：CSR 建構工具 (僅借用 DynamicCSRConstructor，不使用 PIT 歷史度數特徵)
from utils.DSL4_pit_csr import DynamicCSRConstructor

# DSL8：延遲快取與 Callback (3.4.2~3.4.3 章節)
from utils.DSL8_lagged_caching import (
    EMAGlobalPredictionCacheManager,
    GlobalGraphUpdateCallback,
)

# 客製化目標函數工廠 (整合 DSL7 三大引擎，9.x 階段防護)
from models.laplacian_booster import LaplacianObjectiveFactory


# ══════════════════════════════════════════════════════════════════════════════
# 第一部分：與 tabular_xgboost.py 完全對齊的資料管線輔助函式
# ══════════════════════════════════════════════════════════════════════════════
#
# 本區塊的函式刻意與 Baseline A 採用相同實作，確保 OOT 切分、節點誕生時間推算、
# 訓練/驗證/測試節點集合完全一致，這是公平性比較的前提條件。
# ══════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _derive_node_birth_times(
        src_arr:         np.ndarray,
        dst_arr:         np.ndarray,
        edge_timestamps: np.ndarray,
        total_nodes:     int,
        warmup_placeholder: int = -1) -> np.ndarray:
    """從邊界時間戳記推算每個節點的 birth time（與 Baseline A 完全一致）。"""
    print(f"\n-> [Node Birth Time] 從 {len(edge_timestamps):,} 條邊推算節點 birth time...")
    t0 = time.perf_counter()

    node_birth_times = np.full(total_nodes, np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(node_birth_times, src_arr, edge_timestamps)
    np.minimum.at(node_birth_times, dst_arr, edge_timestamps)

    isolated_mask = (node_birth_times == np.iinfo(np.int32).max)
    node_birth_times[isolated_mask] = warmup_placeholder
    node_birth_times = node_birth_times.astype(np.int32)

    print(f"   * 耗時: {(time.perf_counter() - t0)*1000:.2f} ms")
    print(f"   * 孤立節點 (birth time={warmup_placeholder}): {np.sum(isolated_mask):,}")
    print(f"   * 有效節點: {np.sum(~isolated_mask):,}")
    return node_birth_times


def load_raw_data(config: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                          np.ndarray, np.ndarray, np.ndarray]:
    """
    從 dgraphfin.npz 載入原始資料，並推算 node_birth_times。

    與 Baseline A 的差異：本函式額外回傳 edge_timestamps，
    因為 c2 階段需要它來建構 train_end 的單一靜態圖快照 (3.2.3)。

    回傳: (X_global, y_global, node_birth_times, src_arr, dst_arr, edge_timestamps)
    """
    npz_path    = config.get('dataset', {}).get('raw_data_path', 'data/raw/dgraphfin.npz')
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)
    warmup_end  = config['temporal_splits']['warmup_end']

    print(f"-> [Memory] 載入資料：{npz_path}")
    t0 = time.perf_counter()
    with np.load(npz_path) as data:
        X_raw               = data['x'].astype(np.float32)
        y_raw               = data['y']
        edge_index_raw      = data['edge_index']
        edge_timestamps_raw = data['edge_timestamp'].astype(np.int32)
    print(f"   * 耗時: {time.perf_counter() - t0:.2f} 秒")
    print(f"   * X 形狀: {X_raw.shape} | y 形狀: {y_raw.shape}")

    # 邊界方向正規化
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

    return X_raw, y_raw, node_birth_times, src_arr, dst_arr, edge_timestamps_raw


def build_oot_splits(
        config:           dict,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OOT Train/Val/Test 節點切分（與 Baseline A 完全一致）。"""
    warmup_end = config['temporal_splits']['warmup_end']
    train_end  = config['temporal_splits']['train_end']
    val_end    = config['temporal_splits']['val_end']
    test_end   = config['temporal_splits']['test_end']

    is_labeled = np.isin(y_global, [0, 1])
    train_mask = is_labeled & (node_birth_times > warmup_end) & (node_birth_times <= train_end)
    val_mask   = is_labeled & (node_birth_times > train_end)  & (node_birth_times <= val_end)
    test_mask  = is_labeled & (node_birth_times > val_end)    & (node_birth_times <= test_end)

    return np.where(train_mask)[0], np.where(val_mask)[0], np.where(test_mask)[0]


def _print_split_summary(y_global, train_idx, val_idx, test_idx) -> None:
    def _fmt(name, idx):
        y = y_global[idx]
        n_fraud = int(np.sum(y == 1))
        ratio   = n_fraud / len(idx) * 100 if len(idx) > 0 else 0.0
        print(f"   * {name:<6}: {len(idx):>9,} 節點 | 詐騙: {n_fraud:>6,} ({ratio:.2f}%)")

    print("\n-> [Split Summary] OOT 切分結果（與 Baseline A 對齊）：")
    _fmt("Train", train_idx)
    _fmt("Val",   val_idx)
    _fmt("Test",  test_idx)


# ══════════════════════════════════════════════════════════════════════════════
# 第二部分：Stage A — 靜態符號圖建構 (對應 3.2.1 ~ 3.2.3)
# ══════════════════════════════════════════════════════════════════════════════

def build_static_signed_graph(
        config:          dict,
        X_global:        np.ndarray,
        y_global:        np.ndarray,
        train_idx:       np.ndarray,
        src_arr:         np.ndarray,
        dst_arr:         np.ndarray,
        edge_timestamps: np.ndarray) -> sp.csr_matrix:
    """
    建構 train_end 時間切點的單一靜態符號圖。

    流程
    ────
      Step 1: 物理性邊緣截斷 (timestamp ≤ train_end) — 阻絕未來拓樸穿越
      Step 2: 配置初始 +1 權重的 CSR 矩陣 (3.2.3)
      Step 3: 邊端節點特徵對齊 (X_src, X_dst)
      Step 4: Cosine Similarity → W_base (3.2.1)
      Step 5: 同質共犯邊強制覆寫 +1 (3.2.2 之同質規則)
      Step 6: 鑑別特徵自動發現 (only on train_idx，避免 label 穿越)
      Step 7: 異質偽裝邊強制覆寫 -1 (3.2.2 之異質規則)
      Step 8: 溫度縮放 W_base (僅針對非專家覆寫的數學權重)
      Step 9: 全域符號圖體檢稽核 (論文表格用)
      Step 10: O(1) 原地寫回 CSR.data (DynamicCSRUpdater)

    回傳：W_csr（含連續 [-1, 1] 符號權重的 N x N CSR 矩陣）
    """
    print("\n" + "=" * 70)
    print(" Stage A：靜態符號圖建構 (3.2.1 ~ 3.2.3)")
    print("=" * 70)

    train_end   = config['temporal_splits']['train_end']
    total_nodes = config['dataset']['total_nodes']

    # ─── Step 1：物理性截斷 (避免未來拓樸穿越) ────────────────────────────────
    print(f"\n-> [Step 1] 物理截斷邊界至 train_end={train_end}（避免拓樸穿越）...")
    t0 = time.perf_counter()
    valid_edge_mask = (edge_timestamps <= train_end)
    rows = src_arr[valid_edge_mask]
    cols = dst_arr[valid_edge_mask]
    n_edges_total = len(edge_timestamps)
    n_edges_kept  = len(rows)
    print(f"   * 全局總邊數: {n_edges_total:,}")
    print(f"   * 截斷後保留: {n_edges_kept:,} ({n_edges_kept/n_edges_total*100:.2f}%)")
    print(f"   * 截斷耗時  : {(time.perf_counter()-t0)*1000:.2f} ms")
    assert edge_timestamps[valid_edge_mask].max() <= train_end, \
        "致命錯誤：截斷後仍有未來邊界！"

    # ─── Step 2：以 +1 預設權重建構 CSR (3.2.3) ───────────────────────────────
    print(f"\n-> [Step 2] 預配置 CSR 矩陣 (default_weight=+1.0)...")
    t0 = time.perf_counter()
    init_weights = np.ones(n_edges_kept, dtype=np.float32)
    csr_constructor = DynamicCSRConstructor(config)
    W_csr, csr_ms = csr_constructor.build_csr(rows, cols, init_weights)
    # 強制 sort_indices 確保後續切片 cache-friendly
    W_csr.sort_indices()
    print(f"   * CSR shape: {W_csr.shape} | NNZ: {W_csr.nnz:,}")
    print(f"   * 建構耗時 : {csr_ms:.2f} ms (sort: {(time.perf_counter()-t0)*1000-csr_ms:.2f} ms)")

    # ─── Step 3：邊端節點特徵對齊 ─────────────────────────────────────────────
    # 注意：對齊使用 csr 排序後的 (row, col) 順序，這樣才能與 csr.data 一一對應
    # CSR 內部已按 row 排序，且每 row 內按 col 排序。我們重新從 CSR 讀回 (row, col)
    # 以保證 W_final 的順序與 csr.data 完全一致 (3.5 階段 In-place Update 的前提)。
    print(f"\n-> [Step 3] 從 CSR 反取出 (row, col) 對齊特徵...")
    t0 = time.perf_counter()
    csr_coo = W_csr.tocoo()
    rows_aligned = csr_coo.row.astype(np.int32)
    cols_aligned = csr_coo.col.astype(np.int32)
    aligner = PITFeatureAligner(config)
    X_src, X_dst, align_metrics = aligner.align_edge_features(
        X_global, rows_aligned, cols_aligned
    )
    print(f"   * 對齊耗時 : {align_metrics['elapsed_ms']:.2f} ms")
    print(f"   * 記憶體   : {align_metrics['total_mem_mb']:.2f} MB (X_src + X_dst)")

    # ─── Step 4：Cosine Similarity 連續權重映射 (3.2.1) ───────────────────────
    print(f"\n-> [Step 4] Cosine Similarity → W_base ∈ [-1, 1] (3.2.1)...")
    sign_init = UnsupervisedSignInitializer(config)
    W_base, sim_metrics = sign_init.compute_base_weights(X_src, X_dst)
    print(f"   * 耗時      : {sim_metrics['elapsed_ms']:.2f} ms")
    print(f"   * 正向邊比例: {sim_metrics['pos_ratio']:.4f}")
    print(f"   * 負向邊比例: {sim_metrics['neg_ratio']:.4f}")
    print(f"   * 平均權重  : {sim_metrics['mean_weight']:.4f} (std: {sim_metrics['std_weight']:.4f})")

    # ─── Step 5：同質共犯邊強制覆寫 +1 (3.2.2 之同質規則) ─────────────────────
    print(f"\n-> [Step 5] Domain-Driven 同質共犯邊強制覆寫 +1 (3.2.2)...")
    homo_writer = DomainKnowledgeOverwriter(config)
    W_homo, homo_metrics = homo_writer.apply_homophilic_rules(W_base, X_src, X_dst)
    print(f"   * 耗時          : {homo_metrics['elapsed_ms']:.2f} ms")
    print(f"   * 覆寫邊數      : {homo_metrics['overwritten_edges']:,}")
    print(f"   * 覆寫比例      : {homo_metrics['overwrite_ratio']*100:.4f}%")

    # ─── Step 6：鑑別特徵自動發現 (FeatureDivergenceProfiler) ────────────────
    # ★ 關鍵：profiler 必須只跑在 train_idx 上，否則 val/test 的 label 會穿越！
    print(f"\n-> [Step 6] 自動發現 Top-K 鑑別特徵（僅使用 train 標籤，防穿越）...")
    profiler = FeatureDivergenceProfiler(config)
    top_k_indices, prof_metrics = profiler.profile_features(
        X_global=X_global[train_idx],
        y_global=y_global[train_idx]
    )
    if prof_metrics.get('elapsed_ms', 0) > 0:
        print(f"   * 耗時      : {prof_metrics['elapsed_ms']:.2f} ms")
        print(f"   * 發現特徵  : {top_k_indices}")
        for rank_key, stat in prof_metrics.get('feature_stats', {}).items():
            print(f"     - {rank_key}: divergence={stat['divergence']:.4f} "
                  f"| mean_normal={stat['mean_normal']:.3f} "
                  f"| mean_fraud={stat['mean_fraud']:.3f}")
        # 動態覆寫 config，讓後續的 hetero overwriter 使用我們剛發現的特徵
        config.setdefault('domain_rules', {})
        config['domain_rules']['hetero_anomaly_features'] = top_k_indices
    else:
        print("   * Profiler 未啟用，沿用 YAML 中的 hetero_anomaly_features")

    # ─── Step 7：異質偽裝邊強制覆寫 -1 (3.2.2 之異質規則) ─────────────────────
    print(f"\n-> [Step 7] Multi-dim 異質偽裝邊強制覆寫 -1 (3.2.2)...")
    hetero_writer = MultiDimensionalHeteroOverwriter(config)
    W_hetero, hetero_metrics = hetero_writer.apply_heterophilic_rules(W_homo, X_src, X_dst)
    print(f"   * 耗時          : {hetero_metrics['elapsed_ms']:.2f} ms")
    print(f"   * 掃描特徵      : {hetero_metrics['features_scanned']}")
    print(f"   * 覆寫邊數      : {hetero_metrics['overwritten_edges']:,}")
    print(f"   * 覆寫比例      : {hetero_metrics['overwrite_ratio']*100:.4f}%")

    # ─── Step 8：溫度縮放（僅針對純數學權重，保護專家絕對權重）────────────────
    print(f"\n-> [Step 8] 純數學權重溫度縮放 tanh(W/τ)（專家覆寫邊保留）...")
    scaler = WeightTemperatureScaler(config)
    W_final, scale_metrics = scaler.calibrate_weights(W_hetero)
    print(f"   * 耗時              : {scale_metrics['elapsed_ms']:.2f} ms")
    print(f"   * 溫度 τ            : {scale_metrics['tau']}")
    print(f"   * 專家保留邊       : {scale_metrics.get('expert_edges_preserved', 0):,}")
    print(f"   * 數學縮放邊       : {scale_metrics.get('math_edges_scaled', 0):,}")
    print(f"   * 校準後平均       : {scale_metrics['calibrated_mean']:.4f}")

    # ─── Step 9：全域符號圖體檢稽核 ─────────────────────────────────────────
    print(f"\n-> [Step 9] 全域符號圖體檢稽核（論文表格用）...")
    auditor = SignedGraphAuditor(config)
    audit_metrics = auditor.audit_final_weights(W_final)
    dist = audit_metrics['distribution']
    expert = audit_metrics['expert_intervention']
    stats = audit_metrics['statistics']
    print(f"   * 總邊數          : {audit_metrics['total_edges']:,}")
    print(f"   * 正/負/零 邊     : {dist['positive']:,} / {dist['negative']:,} / {dist['zero']:,}")
    print(f"   * 專家干預比例    : {expert['intervention_ratio']*100:.4f}%")
    print(f"     (同質強+1 = {expert['expert_positive']:,}, 異質強-1 = {expert['expert_negative']:,})")
    print(f"   * 平均權重 / 變異 : {stats['mean']:.4f} / {stats['variance']:.4f}")
    print(f"   * 全網絡絕對能量  : {stats['total_energy']:.2f}")

    # ─── Step 10：O(1) 原地寫回 CSR.data (3.2.3 終極記憶體節省) ───────────────
    print(f"\n-> [Step 10] DynamicCSRUpdater：O(1) 指標原地替換 W_final → csr.data...")
    updater = DynamicCSRUpdater(config)
    W_csr, update_metrics = updater.update_inplace(W_csr, W_final)
    print(f"   * 耗時          : {update_metrics['elapsed_ms']:.2f} ms")
    print(f"   * 已注入符號    : {update_metrics['is_signed_graph']}")
    print(f"   * 最終記憶體    : {update_metrics['final_memory_mb']:.2f} MB")
    print(f"\n V Stage A 完成：靜態符號圖 W ∈ [-1, 1] 已就緒。")
    return W_csr


# ══════════════════════════════════════════════════════════════════════════════
# 第三部分：Stage B — 對稱正規化符號 Laplacian (對應 3.3.1)
# ══════════════════════════════════════════════════════════════════════════════

def build_signed_laplacian(
        config: dict,
        W_csr:  sp.csr_matrix) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    從符號權重矩陣 W 衍生對稱正規化拉普拉斯 L̃ = D̄^{-1/2} (D̄ - W) D̄^{-1/2}。

    流程：6.1 → 6.2 → 6.3 → 6.4 → 6.5 → 6.6 (DSL6 全套)
    回傳：(L_tilde, d_bar)
    """
    print("\n" + "=" * 70)
    print(" Stage B：對稱正規化符號 Laplacian (3.3.1)")
    print("=" * 70)

    # 6.1 矩陣完整性校驗
    print("\n-> [6.1] SignedMatrixValidator: 物理邊界與 NaN/Inf 檢驗...")
    validator = SignedMatrixValidator(config)
    _, _, _, val_metrics = validator.validate_and_extract(W_csr)
    print(f"   * NNZ          : {val_metrics['nnz']:,}")
    print(f"   * 權重範圍     : [{val_metrics['min_val']:.4f}, {val_metrics['max_val']:.4f}]")
    print(f"   * 邊界檢驗     : {'通過' if val_metrics['passed_bounds'] else '失敗'}")

    # 6.2 絕對度數萃取
    print("\n-> [6.2] AbsoluteDegreeExtractor: d̄_i = Σ |W_ij| (解決抵銷盲點)...")
    deg_extractor = AbsoluteDegreeExtractor(config)
    d_bar, deg_metrics = deg_extractor.compute_absolute_degree(W_csr)
    print(f"   * 耗時             : {deg_metrics['elapsed_ms']:.2f} ms")
    print(f"   * 孤立節點修補     : {deg_metrics['isolated_nodes_fixed']:,}")
    print(f"   * 嚴重抵銷節點     : {deg_metrics['severe_cancellation_nodes']:,}")
    print(f"   * 最大/平均絕對度  : {deg_metrics['max_absolute_degree']:.2f} / "
          f"{deg_metrics['mean_absolute_degree']:.2f}")

    # 6.3 對角矩陣建構
    print("\n-> [6.3] DiagonalMatrixBuilder: D̄ 稀疏對角矩陣...")
    diag_builder = DiagonalMatrixBuilder(config)
    D_bar, diag_metrics = diag_builder.build_sparse_diagonal(d_bar)
    print(f"   * 耗時      : {diag_metrics['elapsed_ms']:.2f} ms")
    print(f"   * 記憶體    : {diag_metrics['memory_mb']:.2f} MB "
          f"(若稠密需 {diag_metrics['dense_memory_tb']:.4f} TB)")

    # 6.4 L̄ = D̄ - W
    print("\n-> [6.4] SignedLaplacianGenerator: L̄ = D̄ - W...")
    lap_gen = SignedLaplacianGenerator(config)
    L_bar, lap_metrics = lap_gen.compute_laplacian(D_bar, W_csr)
    print(f"   * 耗時          : {lap_metrics['elapsed_ms']:.2f} ms")
    print(f"   * NNZ           : {lap_metrics['nnz']:,}")
    print(f"   * 最終記憶體    : {lap_metrics['final_memory_mb']:.2f} MB")
    print(f"   * 峰值記憶體    : {lap_metrics['peak_memory_mb']:.2f} MB")

    # 6.5 對稱正規化 L̃ = D̄^{-1/2} L̄ D̄^{-1/2}
    print("\n-> [6.5] SymmetricNormalizer: L̃ = D̄^{-1/2} L̄ D̄^{-1/2} (含 floor 防護)...")
    normalizer = SymmetricNormalizer(config)
    L_tilde, norm_metrics = normalizer.normalize(L_bar, d_bar)
    print(f"   * 耗時              : {norm_metrics['elapsed_ms']:.2f} ms")
    print(f"   * NNZ               : {norm_metrics['nnz']:,}")
    print(f"   * Diag 範圍         : [{norm_metrics['diag_min']:.4f}, {norm_metrics['diag_max']:.4f}]")
    print(f"   * 非零數值範圍      : [{norm_metrics['mat_min']:.4f}, {norm_metrics['mat_max']:.4f}]")
    print(f"   * 有效節點 / 啟用 floor: {norm_metrics['valid_nodes']:,} / "
          f"{norm_metrics['floor_active_nodes']:,}")

    # 6.6 SpMV 終極佈局優化（裁剪 + 結構零剔除 + 索引排序）
    print("\n-> [6.6] SpMVLayoutOptimizer: clip + eliminate_zeros + sort_indices...")
    optimizer = SpMVLayoutOptimizer(config)
    L_tilde, opt_metrics = optimizer.optimize(L_tilde)
    print(f"   * 耗時              : {opt_metrics['elapsed_ms']:.2f} ms")
    print(f"   * 結構零剔除        : {opt_metrics.get('zeros_eliminated', 0):,}")
    print(f"   * 最終 NNZ          : {opt_metrics['final_nnz']:,}")
    print(f"   * 最終記憶體        : {opt_metrics['final_memory_mb']:.2f} MB")
    print(f"   * 數值範圍          : [{opt_metrics['val_min']:.4f}, {opt_metrics['val_max']:.4f}]")

    # 微觀稽核：找一個 hub 節點檢視其拓樸力場（論文視覺化用）
    print("\n-> [Audit] LaplacianInterpretabilityAuditor: hub 節點力場檢驗...")
    interp = LaplacianInterpretabilityAuditor(config)
    hub_id = interp.find_hub_node(L_tilde)
    hub_audit = interp.audit_node(L_tilde, hub_id)
    print(f"   * Hub 節點 ID     : {hub_audit['node_id']}")
    print(f"   * 連線數 (NNZ)    : {hub_audit['degree_nnz']:,}")
    print(f"   * 對角線值        : {hub_audit['diag_val']:.4f}")
    print(f"   * 最強吸引力      : {hub_audit['max_attraction']:.4f} "
          f"(共 {hub_audit['attraction_edge_count']} 條)")
    print(f"   * 最強推斥力      : {hub_audit['max_repulsion']:.4f} "
          f"(共 {hub_audit['repulsion_edge_count']} 條)")

    print(f"\n V Stage B 完成：對稱正規化 L̃ 已就緒。")
    return L_tilde, d_bar


# ══════════════════════════════════════════════════════════════════════════════
# 第四部分：Custom Eval Metric (對應 custom obj 下的 AUCPR 監控)
# ══════════════════════════════════════════════════════════════════════════════

def aucpr_logit_metric(preds: np.ndarray, dtrain: xgb.DMatrix) -> Tuple[str, float]:
    """
    當使用 custom_objective 時，preds 為原始 margin (logits)。
    AUCPR 是 ranking-based，sigmoid 是單調變換，所以 ranking 不變、AUCPR 數值相同。
    這裡明確 sigmoid 一次只是為了讓 metric 數值與評估期間 (使用 prob) 完全一致，
    避免讀者誤解。
    """
    labels = dtrain.get_label()
    # 數值穩定的 sigmoid（避免 overflow）
    safe_logits = np.clip(preds, -50.0, 50.0)
    probs = 1.0 / (1.0 + np.exp(-safe_logits))
    aucpr = float(average_precision_score(labels, probs))
    return 'AUCPR', aucpr


# ══════════════════════════════════════════════════════════════════════════════
# 第五部分：Stage C — DSGLR-GBoost 訓練 (對應 3.3.2 + 3.4.x)
# ══════════════════════════════════════════════════════════════════════════════

def train_dsglr_gboost(
        config:    dict,
        X_global:  np.ndarray,
        y_global:  np.ndarray,
        train_idx: np.ndarray,
        val_idx:   np.ndarray,
        L_tilde:   sp.csr_matrix,
        d_bar:     np.ndarray) -> xgb.Booster:
    """
    訓練 c2 階段的 DSGLR-GBoost。

    架構
    ────
      [DSL8] EMAGlobalPredictionCacheManager  (3.4.2 延遲快取)
      [Booster] LaplacianObjectiveFactory     (3.3.2 全局對抗目標 + 3.4.3 SpMV)
      [DSL8] GlobalGraphUpdateCallback        (每棵樹後 O(|E|) 同步 f_global)
      [XGBoost] xgb.train(obj=..., callbacks=[callback])
    """
    print("\n" + "=" * 70)
    print(" Stage C：DSGLR-GBoost 訓練 (3.3.2 + 3.4.x)")
    print("=" * 70)

    total_nodes = config['dataset']['total_nodes']

    # ─── 訓練/驗證資料切片 ────────────────────────────────────────────────────
    X_train = X_global[train_idx]
    y_train = y_global[train_idx].astype(np.float32)
    X_val   = X_global[val_idx]
    y_val   = y_global[val_idx].astype(np.float32)
    print(f"\n-> [Data] 訓練集 X={X_train.shape}, y={y_train.shape}")
    print(f"-> [Data] 驗證集 X={X_val.shape}, y={y_val.shape}")

    # ─── 三組 DMatrix ─────────────────────────────────────────────────────────
    # dtrain / dval：訓練與監控用
    # dglobal     ：給 GlobalGraphUpdateCallback 用（每棵樹後對全 N 個節點推論
    #               以更新 f_global 拓樸快取）
    print("\n-> [DMatrix] 建構 dtrain / dval / dglobal (含 3.7M 節點)...")
    t0 = time.perf_counter()
    dtrain  = xgb.DMatrix(X_train, label=y_train)
    dval    = xgb.DMatrix(X_val,   label=y_val)
    dglobal = xgb.DMatrix(X_global)   # ★ 全節點 DMatrix，供 callback 同步用
    print(f"   * 建構耗時: {time.perf_counter()-t0:.2f} 秒")

    # ─── DSL8.1：初始化 EMA 全局快取 ─────────────────────────────────────────
    # initial_logit = log(prior / (1 - prior))，這是極度不平衡分類下最自然的初始
    # 預測偏移量。所有節點的 f_global 初值都設為這個 logit (≈ -4.30 for DGraph-Fin)。
    print("\n-> [DSL8.1] 初始化 EMA 全域快取 f_global...")
    cache_manager = EMAGlobalPredictionCacheManager(config)
    cache_manager.initialize_window_cache()
    print(f"   * num_nodes      : {cache_manager.num_nodes:,}")
    print(f"   * prior_prob     : {cache_manager.prior_prob:.4f}")
    print(f"   * initial_logit  : {cache_manager.initial_logit:.4f}")
    print(f"   * EMA α (init→fin): {cache_manager.alpha_init} → {cache_manager.alpha_final}")
    print(f"   * EMA warmup     : {cache_manager.warmup_rounds} 棵樹")

    # ─── DSL9.x：建構 LaplacianObjectiveFactory（含閉包） ────────────────────
    # lambda_t 為固定常數（c2 階段刻意關閉預熱閘門排程，把變因鎖定）
    # 從 YAML 的 topological_gating.lambda_base 讀取（fallback to 0.1）
    lambda_t = float(config.get('topological_gating', {}).get('lambda_base', 0.1))
    print(f"\n-> [DSL9.x] LaplacianObjectiveFactory: lambda_t = {lambda_t} (固定，無排程)...")
    obj_factory = LaplacianObjectiveFactory(
        config         = config,
        L_tilde        = L_tilde,
        cache_manager  = cache_manager,
        lambda_t       = lambda_t,
        active_indices = train_idx.astype(np.int32),
    )
    custom_obj = obj_factory.get_objective()

    # ─── DSL8.4：GlobalGraphUpdateCallback ───────────────────────────────────
    # 每棵樹生長完畢後，對 dglobal 推論一次取得 f_current_t (length=N)，
    # 透過 EMA 原地更新 cache_manager.f_global，驅動 3.4.2 的延遲逼近。
    print("\n-> [DSL8.4] GlobalGraphUpdateCallback: 每棵樹後同步 f_global...")
    callback = GlobalGraphUpdateCallback(
        cache_manager = cache_manager,
        dglobal       = dglobal,
        total_nodes   = total_nodes,
    )

    # ─── XGBoost 超參數 ──────────────────────────────────────────────────────
    # 與 Baseline A 高度對齊：max_depth/lr/sub/col/min_child 完全相同。
    # 唯一的關鍵差異：
    #   1. 不設 'objective' (我們用 custom obj=Focal+Laplacian)
    #   2. 不設 'scale_pos_weight' (Focal Loss 自帶 alpha 處理不平衡)
    #   3. 'base_score' 設為 initial_logit，讓第 1 棵樹的初始預測與 cache 對齊
    #   4. 'eval_metric: aucpr' 仍可用 (AUCPR 是 ranking-based)
    model_cfg    = config.get('model', {})
    baseline_cfg = config.get('baseline_xgboost', {})

    params = {
        'tree_method':       'hist',
        'max_depth':         model_cfg.get('max_depth',         6),
        'learning_rate':     model_cfg.get('learning_rate',     0.02),
        'subsample':         model_cfg.get('subsample',         0.8),
        'colsample_bytree':  model_cfg.get('colsample_bytree',  0.8),
        'min_child_weight':  model_cfg.get('min_child_weight',  5),
        'reg_alpha':         model_cfg.get('reg_alpha',         0.1),
        'reg_lambda':        baseline_cfg.get('reg_lambda',     1.0),

        # ★ 不設 'objective'：使用 custom obj
        # ★ 不設 'scale_pos_weight'：Focal Loss 自行處理不平衡
        'eval_metric':       'aucpr',          # 仍可監控 AUCPR (ranking-based)
        'base_score':        cache_manager.initial_logit,  # 對齊 EMA cache 初值
        'verbosity':         0,
        'seed':              42,
    }

    # 訓練輪數策略：使用 baseline 的 num_boost_round / early_stopping，
    # 確保 c2 與 Baseline A 在訓練量級上完全可比。
    num_boost_round       = baseline_cfg.get('num_boost_round',       500)
    early_stopping_rounds = baseline_cfg.get('early_stopping_rounds', 30)

    print(f"\n-> [Params]")
    for k, v in params.items():
        print(f"   * {k:<20}: {v}")
    print(f"   * num_boost_round    : {num_boost_round}")
    print(f"   * early_stopping     : {early_stopping_rounds}")

    # ─── 啟動訓練 ────────────────────────────────────────────────────────────
    print(f"\n-> [Training] 啟動 DSGLR-GBoost 訓練（最多 {num_boost_round} 棵樹）...")
    t_train_start = time.perf_counter()
    evals_result = {}
    bst = xgb.train(
        params                = params,
        dtrain                = dtrain,
        num_boost_round       = num_boost_round,
        obj                   = custom_obj,            # ★ Focal + Laplacian 客製目標
        custom_metric         = aucpr_logit_metric,    # ★ logit-aware AUCPR
        maximize              = True,                  # AUCPR 越大越好
        evals                 = [(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds = early_stopping_rounds,
        evals_result          = evals_result,
        callbacks             = [callback],            # ★ 每棵樹後同步 f_global
        verbose_eval          = 25,
    )
    train_elapsed = time.perf_counter() - t_train_start

    best_round = bst.best_iteration + 1
    # custom_metric 的回傳鍵在 evals_result 中為 'AUCPR'
    best_val_aucpr = evals_result['val']['AUCPR'][bst.best_iteration]

    print(f"\n-> [Training Done] 耗時: {train_elapsed:.2f} 秒")
    print(f"   * 最佳迭代輪數 (Best Round): {best_round}")
    print(f"   * 最佳 Val AUCPR (custom)  : {best_val_aucpr:.4f}")

    return bst


# ══════════════════════════════════════════════════════════════════════════════
# 第六部分：評估階段 (與 Baseline A 對齊)
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_dsglr_gboost(
        config:    dict,
        bst:       xgb.Booster,
        X_global:  np.ndarray,
        y_global:  np.ndarray,
        val_idx:   np.ndarray,
        test_idx:  np.ndarray) -> Dict[str, Dict[str, float]]:
    """
    與 Baseline A 採用完全相同的 MetricsEvaluator (AUCPR / ROC_AUC / Recall@K)。
    唯一差異：custom obj 輸出 logit，需要手動 sigmoid → prob 後再餵給 evaluator。
    """
    print("\n" + "=" * 70)
    print(" Stage D：評估 (與 Baseline A 對齊)")
    print("=" * 70)

    y_val_true  = y_global[val_idx]
    y_test_true = y_global[test_idx]

    for name, y in [('Val', y_val_true), ('Test', y_test_true)]:
        n_fraud = int(np.sum(y == 1))
        ratio   = n_fraud / len(y) * 100 if len(y) > 0 else 0.0
        print(f"-> [{name}] 節點數: {len(y):,} | 詐騙: {n_fraud:,} ({ratio:.2f}%)")

    d_val  = xgb.DMatrix(X_global[val_idx])
    d_test = xgb.DMatrix(X_global[test_idx])

    print(f"\n-> [Inference] 啟動硬體探針，執行推論...")
    profiler = HardwareProfiler()
    profiler.start()

    # ★ 注意：custom obj 下 bst.predict 預設輸出的就是 raw margin (logit)
    #         我們明確用 output_margin=True 標示意圖，並手動 sigmoid。
    best_ntree = bst.best_iteration + 1
    val_logit  = bst.predict(d_val,  iteration_range=(0, best_ntree), output_margin=True)
    test_logit = bst.predict(d_test, iteration_range=(0, best_ntree), output_margin=True)

    val_prob  = 1.0 / (1.0 + np.exp(-np.clip(val_logit,  -50.0, 50.0)))
    test_prob = 1.0 / (1.0 + np.exp(-np.clip(test_logit, -50.0, 50.0)))

    metrics_hw = profiler.stop()

    evaluator = MetricsEvaluator(top_k_ratios=[0.01, 0.05])
    val_metrics  = evaluator.compute_comprehensive_metrics(y_val_true,  val_prob)
    test_metrics = evaluator.compute_comprehensive_metrics(y_test_true, test_prob)

    print("\n" + "-" * 60)
    print(" # 效能評估報告 (c2: Static Signed Laplacian + XGBoost)")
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

    print("\n" + "=" * 70)
    print(" [學術定位] c2 結果 vs Baseline A：")
    print(f"   AUCPR(Val)  = {val_metrics['AUCPR']:.4f}")
    print(f"   AUCPR(Test) = {test_metrics['AUCPR']:.4f}")
    print(" [比較對象] Baseline A (純表格 XGBoost，禁用任何圖資訊)")
    print(" [預期]     若 c2 > Baseline A，即可論證『靜態符號圖拓樸正則化』有效，")
    print("            為後續 c3 (PIT 滑動視窗版本) 累積信心。")
    print("=" * 70)

    return {'val': val_metrics, 'test': test_metrics, 'hw': metrics_hw}


# ══════════════════════════════════════════════════════════════════════════════
# 第七部分：主程式 Runner
# ══════════════════════════════════════════════════════════════════════════════

def run_c2(config_path: str = 'configs/dgraph_fin.yaml') -> Dict:
    """
    完整執行 c2（Static Signed Graph Laplacian + XGBoost）並回傳評估結果字典。
    流程：
      Stage 0: 讀檔 + OOT 切分
      Stage A: 靜態符號圖建構 (3.2.1 ~ 3.2.3)
      Stage B: 對稱正規化符號 Laplacian (3.3.1)
      Stage C: DSGLR-GBoost 訓練 (3.3.2 + 3.4.x)
      Stage D: 評估
    """
    config = load_config(config_path)

    print("\n" + "=" * 70)
    print(" c2: Static Signed Graph-Laplacian Regularized XGBoost")
    print(" 定位：bottom-up 整合的第一步——把『靜態符號圖拓樸正則化』")
    print("       接到純表格 XGBoost 上，鎖定變因驗證 3.2~3.4 的有效性。")
    print("=" * 70)

    # ─── Stage 0：載入資料 + OOT 切分 ─────────────────────────────────────────
    X_global, y_global, node_birth_times, src_arr, dst_arr, edge_timestamps = \
        load_raw_data(config)
    train_idx, val_idx, test_idx = build_oot_splits(config, y_global, node_birth_times)
    _print_split_summary(y_global, train_idx, val_idx, test_idx)

    # ─── Stage A：靜態符號圖建構 ─────────────────────────────────────────────
    W_csr = build_static_signed_graph(
        config, X_global, y_global, train_idx,
        src_arr, dst_arr, edge_timestamps
    )

    # ─── Stage B：對稱正規化符號 Laplacian ───────────────────────────────────
    L_tilde, d_bar = build_signed_laplacian(config, W_csr)

    # ★ 釋放不再需要的 W_csr (節省記憶體；L_tilde 已含完整拓樸資訊)
    del W_csr

    # ─── Stage C：DSGLR-GBoost 訓練 ──────────────────────────────────────────
    bst = train_dsglr_gboost(
        config, X_global, y_global, train_idx, val_idx, L_tilde, d_bar
    )

    # ─── Stage D：評估 ──────────────────────────────────────────────────────
    results = evaluate_dsglr_gboost(
        config, bst, X_global, y_global, val_idx, test_idx
    )

    from utils.evaluate_integrated import evaluate_c2_extended
    # 取代原本的 evaluate_dsglr_gboost(config, bst, X_global, y_global, val_idx, test_idx)
    results = evaluate_c2_extended(config, bst, X_global, y_global, val_idx, test_idx)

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

    run_c2(config_path=cfg_path)
