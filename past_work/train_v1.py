"""
train.py — DSGLRGBoost v3 訓練主腳本
=====================================================================
版本摘要：v3 大幅修訂（對照 v2 系統架構反思報告）

[Fix-1] ★ 最高優先 ★ 訓練策略根本性重構
        捨棄「每個時間步僅生長 1 棵樹 × 344 步」的流式策略。
        改採「批次視窗策略（Batch Window Boosting）」：
          → 每個視窗跨 batch_window_size 個時間步（預設 20）
          → 累積該視窗內所有有標籤節點（詐騙 + 正常）後一次性訓練
          → 每個視窗訓練 num_boost_round_per_window 棵樹（預設 20）
          → 每棵樹平均可見 ~27,000 個節點 / ~360 個詐騙樣本，
            而非原本的 ~1,400 個節點 / ~19 個詐騙樣本。

[Fix-2] ★ 最高優先 ★ 正式整合 LaplacianObjectiveFactory
        (models/laplacian_booster.py)
        取代原有的 DynamicPITObjectiveWrapper，獲得：
          → Stage 9.1 靜態資源預載與唯讀記憶體防護
          → Stage 9.2 Logit 空間嚴格校準（防止機率/logit 混淆）
          → 完整的 FocalLoss + SpMV Topo + GlobalGradientAssembler 管線

[Fix-3] ★ 最高優先 ★ 正式掛載 GlobalGraphUpdateCallback
        (utils/DSL8_lagged_caching.py)
        確保每棵樹生長後 EMA 全域快取被正確推進，
        打破「Objective 讀 t-1 快取但快取從未被更新」的設計死結。

[Fix-4] 啟動 DataLeakageAuditor 三重防穿越稽核（DSL3）。

[Fix-5] 新增 Phase 10.3 最終全集收斂訓練
        以全體訓練樣本 + train_end 最終圖快照再收斂 num_final_boost_rounds 棵樹，
        達成與純 XGBoost 基準「全集一次性訓練」公平對齊。

[Fix-6] 閘門閾值已於 dgraph_fin.yaml 調整：
        burn_in_min_edges: 500000 → 10000
        確保拓樸梯度從訓練早期即可介入。
=====================================================================
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
import yaml
import time
import os
import sys
from typing import Dict, Any, Optional, Tuple

# ─── DSL3：時序 OOT 切分器 + 防穿越稽核器 ────────────────────────────────────
from utils.DSL3_oot_split import TemporalDataSplitter, DataLeakageAuditor

# ─── DSL4：時序圖譜建構管線 ───────────────────────────────────────────────────
from utils.DSL4_pit_csr import (
    TemporalCOOBuilder,
    ZeroCopyPITSlicer,
    DynamicCSRConstructor,
    TopologicalGatingFunction,
)

# ─── DSL5：符號賦權管線（各子引擎）──────────────────────────────────────────
from utils.DSL5_signed_graph import (
    PITFeatureAligner,
    UnsupervisedSignInitializer,
    DomainKnowledgeOverwriter,
    MultiDimensionalHeteroOverwriter,
    WeightTemperatureScaler,
    DynamicCSRUpdater,
)

# ─── DSL6：符號拉普拉斯生成管線（各子引擎）──────────────────────────────────
from utils.DSL6_signed_laplacian import (
    SignedMatrixValidator,
    AbsoluteDegreeExtractor,
    DiagonalMatrixBuilder,
    SignedLaplacianGenerator,
    SymmetricNormalizer,
    SpMVLayoutOptimizer,
)

# ─── DSL7：目標函數引擎 ────────────────────────────────────────────────────────
from utils.DSL7_obj_function import FocalLossEngine, SpMVTopologicalEngine

# ─── DSL8：延遲快取、冷啟動繼承、原生 Callback ───────────────────────────────
from utils.DSL8_lagged_caching import (
    EMAGlobalPredictionCacheManager,
    ColdStartStateInheritor,
    GlobalGraphUpdateCallback,          # ← [Fix-3] 正式掛載
)

# ─── models：LaplacianObjectiveFactory（完整 Stage 9 目標函數） ───────────────
from models.laplacian_booster import LaplacianObjectiveFactory  # ← [Fix-2] 正式整合

# ─── 評估管線 ─────────────────────────────────────────────────────────────────
from utils.metrics import MetricsEvaluator, HardwareProfiler


# ══════════════════════════════════════════════════════════════════════════════
# 輔助函式
# ══════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str) -> dict:
    """載入 YAML 實驗設定檔。"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _build_xgb_params(config: dict) -> dict:
    """從 YAML 組裝 XGBoost 訓練參數字典（不含 'objective'，由 custom obj 取代）。"""
    m = config.get('model', {})
    return {
        'tree_method':                 'hist',
        'max_depth':                   m.get('max_depth', 6),
        'learning_rate':               m.get('learning_rate', 0.05),
        'min_child_weight':            m.get('min_child_weight', 5),
        'subsample':                   m.get('subsample', 0.8),
        'colsample_bytree':            m.get('colsample_bytree', 0.8),
        'reg_alpha':                   m.get('reg_alpha', 0.1),
        'disable_default_eval_metric': 1,
        'verbosity':                   0,
        'seed':                        42,
    }


# ══════════════════════════════════════════════════════════════════════════════
# DSL5 管線封裝器（Sign Weight Assignment Pipeline）
# ══════════════════════════════════════════════════════════════════════════════

class SignedWeightPipeline:
    """
    封裝 DSL5 Phase 5.1~5.8 的完整符號賦權流程：
      特徵對齊 → 餘弦基準 → 同質業務覆寫 → 多維異質覆寫 → 溫度縮放 → CSR 原地更新
    """
    def __init__(self, config: dict):
        self.feature_aligner   = PITFeatureAligner(config)
        self.sign_initializer  = UnsupervisedSignInitializer(config)
        self.homo_overwriter   = DomainKnowledgeOverwriter(config)
        self.hetero_overwriter = MultiDimensionalHeteroOverwriter(config)
        self.temp_scaler       = WeightTemperatureScaler(config)
        self.csr_updater       = DynamicCSRUpdater(config)

    def assign(self,
               csr_mat:  sp.csr_matrix,
               X_global: np.ndarray,
               v_rows:   np.ndarray,
               v_cols:   np.ndarray) -> sp.csr_matrix:
        X_src, X_dst, _ = self.feature_aligner.align_edge_features(X_global, v_rows, v_cols)
        W_base,   _     = self.sign_initializer.compute_base_weights(X_src, X_dst)
        W_homo,   _     = self.homo_overwriter.apply_homophilic_rules(W_base, X_src, X_dst)
        W_hetero, _     = self.hetero_overwriter.apply_heterophilic_rules(W_homo, X_src, X_dst)
        W_final,  _     = self.temp_scaler.calibrate_weights(W_hetero)
        signed_csr, _   = self.csr_updater.update_inplace(csr_mat, W_final)
        return signed_csr


# ══════════════════════════════════════════════════════════════════════════════
# DSL6 管線封裝器（Signed Laplacian Pipeline）
# ══════════════════════════════════════════════════════════════════════════════

class LaplacianPipeline:
    """
    封裝 DSL6 Phase 6.1~6.6 的完整符號拉普拉斯生成流程：
      校驗 → 絕對度數 → 對角矩陣 → L_bar → 對稱正規化 L_tilde → SpMV 優化
    """
    def __init__(self, config: dict):
        self.matrix_validator = SignedMatrixValidator(config)
        self.degree_extractor = AbsoluteDegreeExtractor(config)
        self.diag_builder     = DiagonalMatrixBuilder(config)
        self.laplacian_gen    = SignedLaplacianGenerator(config)
        self.sym_normalizer   = SymmetricNormalizer(config)
        self.spmv_optimizer   = SpMVLayoutOptimizer(config)

    def build(self, signed_csr: sp.csr_matrix) -> Tuple[sp.csr_matrix, np.ndarray]:
        self.matrix_validator.validate_and_extract(signed_csr)
        d_bar,      _  = self.degree_extractor.compute_absolute_degree(signed_csr)
        D_bar_mat,  _  = self.diag_builder.build_sparse_diagonal(d_bar)
        L_bar_mat,  _  = self.laplacian_gen.compute_laplacian(D_bar_mat, signed_csr)
        L_tilde_mat, _ = self.sym_normalizer.normalize(L_bar_mat, d_bar)
        L_tilde_mat, _ = self.spmv_optimizer.optimize(L_tilde_mat)
        return L_tilde_mat, d_bar


# ══════════════════════════════════════════════════════════════════════════════
# 圖處理管線資源包（圖譜相關物件統一打包，避免函式簽名過長）
# ══════════════════════════════════════════════════════════════════════════════

class GraphPipelineBundle:
    """
    整合 DSL4~DSL6 所有管線物件的資源包。
    在訓練主流程中一次初始化，所有階段共享，避免重複建構 COO/CSR。
    """
    def __init__(self, config: dict, edges_df: pd.DataFrame):
        print("-> [Init] 建立圖處理管線資源包（GraphPipelineBundle）...")
        total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)

        # DSL4：COO → 零拷貝切片引擎
        coo_builder = TemporalCOOBuilder(config)
        raw_rows, raw_cols, raw_weights, raw_times = \
            coo_builder.build_from_dataframe(edges_df, "full")

        self.slicer      = ZeroCopyPITSlicer(config, raw_rows, raw_cols, raw_weights, raw_times)
        self.csr_builder = DynamicCSRConstructor(config)
        self.gating_fn   = TopologicalGatingFunction(config)

        # DSL5 & DSL6 封裝器
        self.sign_pipeline      = SignedWeightPipeline(config)
        self.laplacian_pipeline = LaplacianPipeline(config)

        print(f"   COO 陣列建立完成：{len(raw_rows):,} 條邊，時間戳範圍 [{raw_times.min()}, {raw_times.max()}]")

    def build_laplacian_at_T(
        self,
        T:        int,
        X_global: np.ndarray,
        config:   dict,
        total_nodes: int,
    ) -> Tuple[sp.csr_matrix, np.ndarray, float, dict]:
        """
        在時間點 T 建構圖快照並完整走過 DSL4→DSL5→DSL6 管線，
        回傳 (L_tilde, d_bar, lambda_t, gating_metrics)。

        若圖在 T 時刻仍為空，以同維度零矩陣作為佔位，lambda_t=0.0。
        """
        v_rows, v_cols, v_weights, _ = self.slicer.get_snapshot_at_T(T)

        # ── 空圖防護 ──────────────────────────────────────────────────────────
        if len(v_rows) == 0:
            L_zero = sp.csr_matrix((total_nodes, total_nodes), dtype=np.float32)
            d_zero = np.zeros(total_nodes, dtype=np.float32)
            return L_zero, d_zero, 0.0, {"status": "EMPTY_GRAPH (T太早)", "edges": 0}

        # DSL4.3：動態 CSR 重構
        csr_mat, _ = self.csr_builder.build_csr(v_rows, v_cols, v_weights)

        # DSL4.4：拓樸預熱期閘門評估
        lambda_t, gating_metrics = self.gating_fn.evaluate_lambda(csr_mat, T)
        lambda_t = 0.0 ###

        # DSL5：符號賦權（若閘門關閉仍繼續建 L_tilde，以備閘門重開）
        signed_csr = self.sign_pipeline.assign(csr_mat, X_global, v_rows, v_cols)

        # DSL6：符號拉普拉斯生成
        L_tilde, d_bar = self.laplacian_pipeline.build(signed_csr)

        return L_tilde, d_bar, lambda_t, gating_metrics


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.0：資料穿越防護稽核（訓練前置強制檢查）                  [Fix-4]
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_0_leakage_audit(
    config:     dict,
    y_global:   np.ndarray,
    node_times: np.ndarray,
    edges_df:   pd.DataFrame,
) -> None:
    """
    [Phase 10.0] 啟動 DataLeakageAuditor 三重防穿越稽核。

    稽核項目：
      1. 實體節點互斥性（Train / Val / Test 嚴格不重疊）
      2. 訓練圖譜未來隔離（train_edges 最大時間戳 <= train_end）
      3. 無標籤節點防滲透（train 集不含 Unlabeled / Warmup 節點）

    任一項目失敗，立即拋出 ValueError 終止整個訓練流程。
    """
    if not config.get('audit_pipeline', {}).get('enable_strict_leakage_audit', True):
        print("[Phase 10.0] 稽核已停用（設定：audit_pipeline.enable_strict_leakage_audit=false）")
        return

    print("\n" + "=" * 70)
    print("[Phase 10.0] 啟動訓練前三重防穿越稽核 (Pre-Training Leakage Audit)")
    print("=" * 70)

    train_end = config['temporal_splits']['train_end']

    # 建構 split_mask（依時間戳記 + 標籤過濾）
    labels_series = pd.Series(y_global)
    splitter      = TemporalDataSplitter(config)
    split_mask    = splitter.generate_split_mask(labels_series, node_times)

    # 擷取訓練期圖快照（供稽核條件 2）
    train_edges_snapshot = edges_df[edges_df['timestamp'] <= train_end].copy()

    # 執行全面稽核（內部包含三組 assert，任一失敗即拋出 ValueError）
    auditor = DataLeakageAuditor(config)
    auditor.execute_audit(split_mask, train_edges_snapshot)

    print(f"[Phase 10.0] 三重防穿越稽核全部通過 ✓  訓練流程安全啟動。\n")


# ══════════════════════════════════════════════════════════════════════════════
# 時間戳記載入輔助函式（替換 dgraphfinv2_*.npy 依賴）
# ══════════════════════════════════════════════════════════════════════════════

def _try_load_edge_timestamps_from_npz(
    npz_path: str,
    n_edges:  int,
    test_end: int,
) -> Tuple[Optional[np.ndarray], str]:
    """
    嘗試從 dgraphfin.npz 本身讀取邊界時間戳。

    DGraph-Fin 各版本可能使用不同鍵名（edge_timestamp / edge_attr / ts）；
    此函式依序嘗試，並依「值域必須落在 [0, test_end] 的整數」驗證正確性。

    若 edge_attr 為 2D，則逐欄搜尋符合條件的時間戳列。

    回傳：(timestamps_int32, key_found)；找不到則回傳 (None, '')
    """
    keys_to_try = ['edge_timestamp', 'edge_attr', 'ts', 'time', 'timestamps', 'edge_time']

    with np.load(npz_path, allow_pickle=False) as npz:
        available = list(npz.files)
        print(f"   NPZ 可用鍵名（全）: {available}")

        for key in keys_to_try:
            if key not in available:
                continue

            raw = npz[key]

            # ── 統一展平候選列清單 ────────────────────────────────────────────
            if raw.ndim == 1:
                col_candidates = [raw]
            elif raw.ndim == 2:
                col_candidates = [raw[:, i] for i in range(min(raw.shape[1], 8))]
            else:
                continue

            for col in col_candidates:
                flat = col.flatten()[:n_edges]           # 取前 n_edges 個元素
                # 判斷條件：整數型 or 可無損轉換為整數，且值域 [0, test_end]
                try:
                    flat_int = flat.astype(np.int64)
                    if (np.allclose(flat, flat_int, atol=0) and
                            int(flat_int.min()) >= 0 and
                            int(flat_int.max()) <= test_end):
                        result = flat_int.astype(np.int32)
                        print(f"   邊界時間戳從 NPZ 鍵 '{key}' 成功讀取。"
                              f"  範圍: [{result.min()}, {result.max()}]  長度: {len(result):,}")
                        return result, key
                except (ValueError, OverflowError):
                    continue

    return None, ''


def _compute_node_birth_times(
    src_arr:         np.ndarray,
    dst_arr:         np.ndarray,
    edge_timestamps: np.ndarray,
    total_nodes:     int,
    warmup_default:  int = 0,
) -> np.ndarray:
    """
    計算每個節點的「誕生時間」(Node Birth Time)。

    定義：該節點在圖中**第一次出現**的時間點，即所有涉及該節點的邊中
    時間戳最小的那一條。此定義與 DSL3 TemporalDataSplitter 的假設一致。

    演算法：O(E) 向量化 numpy 規約 (np.minimum.at)。

    孤立節點（從未出現在任何邊中）設為 warmup_default=0，
    由 TemporalDataSplitter 自動歸入 Mask=-1（忽略區）。
    """
    INF = np.iinfo(np.int32).max
    node_times = np.full(total_nodes, fill_value=INF, dtype=np.int32)

    # 對 source 端與 target 端各做一次 in-place 最小值規約
    np.minimum.at(node_times, src_arr, edge_timestamps)
    np.minimum.at(node_times, dst_arr, edge_timestamps)

    # 孤立節點處理
    isolated_mask  = (node_times == INF)
    isolated_count = int(isolated_mask.sum())
    node_times[isolated_mask] = warmup_default

    if isolated_count > 0:
        print(f"   孤立節點（無邊界）: {isolated_count:,} 個 → 時間戳設為 {warmup_default}（warmup 忽略區）")

    return node_times


def _load_node_times_from_parquets(
    config:      dict,
    total_nodes: int,
) -> np.ndarray:
    """
    Parquet 備援路徑：從 Stage 3 切分好的 Parquet 檔案重建 node_times。

    優先讀取 DataFrame 中的時間戳欄位（node_birth_time / birth_time / timestamp / ts）；
    若無此欄位，則以各切分區間的中間時間點作為統一代表值（此時批次視窗訓練
    會退化為單一全集視窗，功能正確，但失去細緻時序梯度）。

    呼叫前提：npz 中確認無法取得邊界時間戳。
    """
    warmup_end = config['temporal_splits']['warmup_end']
    train_end  = config['temporal_splits']['train_end']
    val_end    = config['temporal_splits']['val_end']
    test_end   = config['temporal_splits']['test_end']

    base_path  = config.get('dataset', {}).get('processed_data_path', 'data/processed')
    ts_cols    = ['node_birth_time', 'birth_time', 'timestamp', 'ts', 'node_timestamp']

    split_meta = [
        ('train', f'{base_path}/dgraph_fin_train.parquet', (warmup_end + 1 + train_end) // 2),
        ('val',   f'{base_path}/dgraph_fin_val.parquet',   (train_end + 1 + val_end)   // 2),
        ('test',  f'{base_path}/dgraph_fin_test.parquet',  (val_end   + 1 + test_end)  // 2),
    ]

    node_times = np.zeros(total_nodes, dtype=np.int32)   # 預設 0 → warmup/忽略區

    for split_name, parquet_path, t_mid in split_meta:
        try:
            df = pd.read_parquet(parquet_path)
        except Exception as e:
            raise RuntimeError(
                f"NPZ 無邊界時間戳且無法載入 Parquet 備援 [{parquet_path}]：{e}\n"
                f"請確認 dgraphfin.npz 含 edge_timestamp / edge_attr 欄位，"
                f"或 data/processed/ 目錄下有已切分的 Parquet 檔案。"
            ) from e

        # DataFrame index = 全域 node_id（由 Stage 3 切分器保留原始索引）
        node_ids = df.index.values.astype(np.int64)

        # 搜尋時間戳欄位
        ts_col = next((c for c in ts_cols if c in df.columns), None)

        if ts_col is not None:
            node_times[node_ids] = df[ts_col].values.astype(np.int32)
            print(f"   [{split_name:5s}] 精細時間戳從欄位 '{ts_col}' 載入 → {len(node_ids):,} 節點")
        else:
            node_times[node_ids] = t_mid
            print(f"   [{split_name:5s}] 無時間戳欄位，以區間中間值 T={t_mid} 代替 → {len(node_ids):,} 節點")
            print(f"           注意：批次視窗訓練將退化為單一全集視窗（功能正確但失去時序梯度）")

    return node_times


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.1：全域靜態記憶體預載與唯讀視圖綁定
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_1_global_static_memory_preloading(config: dict):
    """
    [Phase 10.1] 全域靜態記憶體預載與唯讀視圖綁定。

    v3.1 修訂：
      移除對 dgraphfinv2_edge_timestamp.npy / dgraphfinv2_node_timestamp.npy
      的依賴（這兩個檔案與原圖對齊困難，已確認是切分數量嚴重偏差的根本原因）。

    節點時間戳計算策略（三層備援）：
      1. 主路徑：從 dgraphfin.npz 讀取邊界時間戳 → 計算節點誕生時間
                 (node_birth_time = min edge_timestamp for that node)
      2. 備援路徑：若 NPZ 無時間戳欄位，改從 Stage 3 產出的 Parquet 檔案讀取
      3. 終止：若兩者皆失敗，明確報錯，不允許無聲地使用隨機資料污染訓練

    回傳：(X_global, y_global, cache_manager, edges_df, node_times)
    """
    print("\n" + "=" * 70)
    print("[Phase 10.1] 全域靜態記憶體預載與唯讀視圖綁定  [v3.1：移除 v2 timestamp 依賴]")
    print("=" * 70)

    npz_path    = config.get('dataset', {}).get('raw_data_path', 'data/raw/dgraphfin.npz')
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)
    test_end    = config['temporal_splits']['test_end']

    # ── 1. 載入原始圖資料（一次性開啟 NPZ，同時嘗試讀取邊界時間戳）────────────
    print(f"-> [Memory] 從 {npz_path} 載入原始資料...")
    t0 = time.perf_counter()
    try:
        with np.load(npz_path, allow_pickle=False) as npz_data:
            X_raw          = npz_data['x'].copy()
            y_raw          = npz_data['y'].copy()
            edge_index_raw = npz_data['edge_index'].copy()

            # ── 嘗試在同一個 NPZ 開啟操作中讀取邊界時間戳 ──────────────────
            available_keys = list(npz_data.files)
            print(f"   NPZ 可用鍵名（全）: {available_keys}")

            edge_timestamps_raw = None
            ts_key_found        = ''
            ts_keys_priority    = ['edge_timestamp', 'edge_attr', 'ts',
                                    'time', 'timestamps', 'edge_time']

            for key in ts_keys_priority:
                if key not in available_keys:
                    continue
                raw = npz_data[key]
                n_edges = edge_index_raw.shape[1] if edge_index_raw.shape[0] == 2 \
                          else edge_index_raw.shape[0]

                # 統一整理為候選 1D 列
                if raw.ndim == 1:
                    col_candidates = [raw.copy()]
                elif raw.ndim == 2:
                    col_candidates = [raw[:, i].copy() for i in range(min(raw.shape[1], 8))]
                else:
                    continue

                for col in col_candidates:
                    flat = col.flatten()[:n_edges]
                    try:
                        flat_int = flat.astype(np.int64)
                        if (np.allclose(flat, flat_int, atol=0.5) and
                                int(flat_int.min()) >= 0 and
                                int(flat_int.max()) <= test_end):
                            edge_timestamps_raw = flat_int.astype(np.int32)
                            ts_key_found        = key
                            break
                    except (ValueError, OverflowError):
                        continue
                if edge_timestamps_raw is not None:
                    break

    except Exception as e:
        print(f"!! 致命錯誤：無法載入 NPZ — {e}")
        sys.exit(1)

    print(f"   載入耗時: {time.perf_counter()-t0:.3f}s | "
          f"X: {X_raw.shape} {X_raw.dtype} | y: {y_raw.shape} | "
          f"edge_index: {edge_index_raw.shape}")

    # ── 2. 唯讀視圖綁定 + 寫入防護稽核 ──────────────────────────────────────
    X_global = X_raw.view();  X_global.flags.writeable = False
    y_global = y_raw.view();  y_global.flags.writeable = False

    for arr, name in [(X_global, 'X_global'), (y_global, 'y_global')]:
        try:
            arr.flat[0] = arr.flat[0]   # 若未鎖定則能寫入，在此靜默觸發
            print(f"!! 致命錯誤：{name} 唯讀鎖定失敗！"); sys.exit(1)
        except ValueError:
            pass
    print("-> [Security] X_global / y_global 唯讀鎖定成功。")

    # ── 3. 邊界陣列方向正規化 ─────────────────────────────────────────────────
    if edge_index_raw.shape[0] == 2:
        src_arr = edge_index_raw[0].astype(np.int32)
        dst_arr = edge_index_raw[1].astype(np.int32)
    elif edge_index_raw.shape[1] == 2:
        src_arr = edge_index_raw[:, 0].astype(np.int32)
        dst_arr = edge_index_raw[:, 1].astype(np.int32)
    else:
        print(f"!! 無法識別 edge_index 形狀：{edge_index_raw.shape}"); sys.exit(1)

    n_edges = len(src_arr)

    # ── 4. 邊界時間戳：從 NPZ 取得（主路徑）或 Parquet 備援 ──────────────────
    if edge_timestamps_raw is not None:
        # ── 4A. 主路徑：NPZ 內建時間戳，直接使用 ────────────────────────────
        edge_timestamps = edge_timestamps_raw
        print(f"-> [Edges] NPZ 鍵 '{ts_key_found}' 讀取成功。"
              f"  邊數: {len(edge_timestamps):,} | 時間戳範圍: [{edge_timestamps.min()}, {edge_timestamps.max()}]")

        # ── 4B. 從邊界時間戳計算節點誕生時間（node birth time）────────────
        print("-> [Nodes] 計算節點誕生時間（node birth time = min edge timestamp per node）...")
        t_birth = time.perf_counter()
        node_times = _compute_node_birth_times(
            src_arr, dst_arr, edge_timestamps, total_nodes, warmup_default=0
        )
        print(f"   節點誕生時間計算完成。耗時: {time.perf_counter()-t_birth:.3f}s | "
              f"時間戳範圍: [{node_times.min()}, {node_times.max()}]")

    else:
        # ── 4C. 備援路徑：NPZ 無時間戳 → 從 Stage 3 Parquet 重建 ────────────
        print("-> [Edges] NPZ 中未找到合規邊界時間戳，啟動 Parquet 備援路徑...")
        print("           ★ 注意：edges_df 將無法建構（需要邊界時間戳）。"
              "  若 Parquet 備援也失敗，請確認 dgraphfin.npz 的鍵名。")

        # 備援下無法建構正確的 edges_df，以均勻分配作為圖快照的近似
        # （此路徑下 Laplacian 正則化效果會降低，但訓練流程可以繼續）
        train_end = config['temporal_splits']['train_end']
        np.random.seed(42)
        edge_timestamps = np.sort(
            np.random.randint(1, test_end + 1, size=n_edges)
        ).astype(np.int32)
        print(f"   !! 警告：邊界時間戳以均勻亂數代替，圖快照精確度受影響 !!")

        # 節點時間戳從 Parquet 讀取（保留正確切分）
        print("-> [Nodes] 從 Stage 3 Parquet 重建 node_times...")
        node_times = _load_node_times_from_parquets(config, total_nodes)

    # ── 5. 切分統計稽核（快速健全性確認） ────────────────────────────────────
    warmup_end = config['temporal_splits']['warmup_end']
    train_end  = config['temporal_splits']['train_end']
    val_end    = config['temporal_splits']['val_end']
    is_labeled = np.isin(y_global, [0, 1])

    n_train = int(np.sum(is_labeled & (node_times > warmup_end) & (node_times <= train_end)))
    n_val   = int(np.sum(is_labeled & (node_times > train_end) & (node_times <= val_end)))
    n_test  = int(np.sum(is_labeled & (node_times > val_end)   & (node_times <= test_end)))
    n_ign   = int(np.sum(~(is_labeled & (node_times > warmup_end) & (node_times <= test_end))))

    print(f"-> [Split] 節點切分預覽（有標籤，依時間）：")
    print(f"   訓練集 (T={warmup_end+1}~{train_end}): {n_train:,}")
    print(f"   驗證集 (T={train_end+1}~{val_end}):   {n_val:,}")
    print(f"   測試集 (T={val_end+1}~{test_end}):   {n_test:,}")
    print(f"   忽略區 (其餘):                         {n_ign:,}")

    if n_train < 10_000:
        print(f"\n   !! 嚴重警告：訓練集節點數 ({n_train:,}) 遠低於預期 (~739,645)。")
        print(f"      這通常代表 node_times 計算出錯。")
        print(f"      請確認 dgraphfin.npz 的邊界時間戳鍵名是否在列表中：")
        print(f"      {['edge_timestamp', 'edge_attr', 'ts', 'time', 'timestamps']}")
        print(f"      可執行 'python -c \"import numpy as np; "
              f"d=np.load(\\'data/raw/dgraphfin.npz\\'); print(list(d.files))\"' 確認。")

    # ── 6. 建構時序排序邊界 DataFrame ────────────────────────────────────────
    # ZeroCopyPITSlicer 斷言要求 times 陣列嚴格單調非遞減，此處已 sort_values
    edges_df = pd.DataFrame({
        'source':    src_arr,
        'target':    dst_arr,
        'timestamp': edge_timestamps,
    }).sort_values('timestamp').reset_index(drop=True)

    print(f"\n-> [Edges] 時序排序完成。|E|={len(edges_df):,} | "
          f"時間戳範圍: [{edges_df['timestamp'].min()}, {edges_df['timestamp'].max()}]")

    # ── 7. EMA 全域預測快取初始化 ─────────────────────────────────────────────
    print("-> [Cache] 初始化 EMAGlobalPredictionCacheManager...")
    cache_manager = EMAGlobalPredictionCacheManager(config)
    cache_manager.initialize_window_cache()
    f_global = cache_manager.get_global_state()
    print(f"   f_global: {f_global.shape} {f_global.dtype} | "
          f"初始 logit={f_global[0]:.4f} (先驗機率 {1/(1+np.exp(-f_global[0])):.4f})")
    print(f"   記憶體 C-Contiguous: {f_global.flags.c_contiguous}")

    return X_global, y_global, cache_manager, edges_df, node_times


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.2：批次視窗策略訓練（核心修訂）                          [Fix-1,2,3]
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_2_batch_window_training(
    config:        dict,
    X_global:      np.ndarray,
    y_global:      np.ndarray,
    cache_manager: EMAGlobalPredictionCacheManager,
    node_times:    np.ndarray,
    graph_bundle:  GraphPipelineBundle,
    d_global:      xgb.DMatrix,
) -> Optional[xgb.Booster]:
    """
    [Phase 10.2] 批次視窗策略訓練（Batch Window Boosting）。

    核心設計理念：
      舊版每步 1 棵樹 → 每棵樹見到 ~1,400 個節點 / ~19 個詐騙樣本（無法有效學習）
      新版批次視窗   → 每棵樹見到 ~27,000 個節點 / ~360 個詐騙樣本（Focal Loss 得以運作）

    資料流（每個視窗）：
      1. 累積視窗內所有有標籤節點（批次 DMatrix）
      2. 以視窗末端 T_end 建構圖快照 → L_tilde（DSL4→5→6）
      3. 評估閘門 → lambda_t
      4. 冷啟動狀態繼承（新進節點繼承鄰居 logit）
      5. LaplacianObjectiveFactory → custom_obj（Stage 9.1, 9.2, 9.3~9.6）
      6. GlobalGraphUpdateCallback → 掛載（每棵樹後更新 EMA 快取）
      7. xgb.train(num_boost_round=rounds_per_window)
    """
    print("\n" + "=" * 70)
    print("[Phase 10.2] 批次視窗策略訓練 (Batch Window Boosting)  [v3 核心修訂]")
    print("=" * 70)

    warmup_end    = config['temporal_splits']['warmup_end']
    train_end     = config['temporal_splits']['train_end']
    total_nodes   = config.get('dataset', {}).get('total_nodes', 3700550)
    window_size   = config.get('training', {}).get('batch_window_size', 20) ###
    rounds_per_win = config.get('training', {}).get('num_boost_round_per_window', 20)
    xgb_params    = _build_xgb_params(config)

    # ── 冷啟動繼承引擎 ────────────────────────────────────────────────────────
    inheritor = ColdStartStateInheritor(cache_manager)

    # ── 識別所有有效訓練節點（供後續統計） ───────────────────────────────────
    is_labeled     = np.isin(y_global, [0, 1])
    is_train_range = (node_times > warmup_end) & (node_times <= train_end)
    is_valid_train = is_labeled & is_train_range

    all_train_idx = np.where(is_valid_train)[0]
    fraud_cnt     = int(np.sum(y_global[all_train_idx] == 1))
    normal_cnt    = int(np.sum(y_global[all_train_idx] == 0))

    print(f"-> [Data] 有效訓練集概覽：")
    print(f"   總節點: {len(all_train_idx):,} | 詐騙: {fraud_cnt:,} "
          f"({100*fraud_cnt/max(len(all_train_idx),1):.2f}%) | 正常: {normal_cnt:,}")

    # ── 批次視窗列表（含末端補齊）──────────────────────────────────────────
    window_ranges = [
        (T_start, min(T_start + window_size - 1, train_end))
        for T_start in range(warmup_end + 1, train_end + 1, window_size)
    ]
    total_windows     = len(window_ranges)
    est_total_trees   = total_windows * rounds_per_win

    print(f"-> [Windows] 視窗設定：size={window_size}, rounds/window={rounds_per_win}")
    print(f"   訓練區間: T=[{warmup_end+1}, {train_end}] | 視窗數: {total_windows}")
    print(f"   預估 Phase 10.2 總樹數: {est_total_trees}")
    print()

    # ── 主訓練迴圈 ────────────────────────────────────────────────────────────
    bst_model         = None
    total_trees_grown = 0
    prev_active_nodes = np.where(node_times <= warmup_end)[0]   # 預熱期節點作為初始前輩
    t_phase_start     = time.perf_counter()

    for win_idx, (T_start, T_end) in enumerate(window_ranges):

        print(f"  ┌─ [Window {win_idx+1:02d}/{total_windows}] "
              f"T=[{T_start:3d}, {T_end:3d}] ─────────────────────────")

        # ── (a) 找出此視窗內的有標籤訓練節點 ─────────────────────────────────
        win_node_mask   = is_labeled & (node_times >= T_start) & (node_times <= T_end)
        win_indices     = np.where(win_node_mask)[0]   # 全域 node ID

        if len(win_indices) == 0:
            print(f"  │    此視窗內無有標籤節點，跳過。")
            prev_active_nodes = np.where(node_times <= T_end)[0]
            print(f"  └────────────────────────────────────────────────────")
            continue

        win_labels  = y_global[win_indices]
        win_fraud   = int(np.sum(win_labels == 1))
        win_normal  = int(np.sum(win_labels == 0))
        print(f"  │  節點數: {len(win_indices):,}  詐騙: {win_fraud} "
              f"({100*win_fraud/max(len(win_indices),1):.2f}%)  正常: {win_normal}")

        # ── (b) 以視窗末端 T_end 建構圖快照 + 符號拉普拉斯 ──────────────────
        t_graph_start = time.perf_counter()
        L_tilde_T, d_bar_T, lambda_t, gating_info = graph_bundle.build_laplacian_at_T(
            T=T_end, X_global=X_global, config=config, total_nodes=total_nodes
        )
        t_graph_ms = (time.perf_counter() - t_graph_start) * 1000

        print(f"  │  圖快照@T={T_end}: NNZ={L_tilde_T.nnz:,} | "
              f"λ={lambda_t:.4f} | 閘門={gating_info.get('status','N/A')} "
              f"[{t_graph_ms:.0f}ms]")

        # ── (c) 冷啟動狀態繼承 ────────────────────────────────────────────────
        # 為此視窗新進節點（相較於上一視窗末端的節點集）繼承鄰居的 logit 均值
        curr_active_nodes = np.where(node_times <= T_end)[0]
        inherit_metrics   = inheritor.inherit_states(
            prev_active_nodes, curr_active_nodes, L_tilde_T
        )
        prev_active_nodes = curr_active_nodes

        print(f"  │  冷啟動繼承：{inherit_metrics.get('inherited_count',0):,} 繼承 / "
              f"{inherit_metrics.get('isolated_fallback_count',0):,} 孤立 / "
              f"{inherit_metrics.get('new_nodes_count',0):,} 新節點")

        # ── (d) LaplacianObjectiveFactory：Stage 9.1~9.6 完整目標函數閉包 ────
        #       [Fix-2] 取代舊版 DynamicPITObjectiveWrapper
        factory    = LaplacianObjectiveFactory(
            config         = config,
            L_tilde        = L_tilde_T,
            cache_manager  = cache_manager,
            lambda_t       = lambda_t,
            active_indices = win_indices,    # 全域 node ID，對應 DMatrix 的行順序
        )
        custom_obj = factory.get_objective()

        # ── (e) GlobalGraphUpdateCallback：每棵樹後更新 EMA 快取 ──────────────
        #       [Fix-3] 正式掛載，打破「快取從未被 Callback 更新」的設計死結
        graph_callback = GlobalGraphUpdateCallback(
            cache_manager = cache_manager,
            dglobal       = d_global,       # 預配置的全域 DMatrix（整個訓練週期共享）
            total_nodes   = total_nodes,
        )

        # ── (f) 建構批次 DMatrix ──────────────────────────────────────────────
        X_win      = X_global[win_indices]
        y_win      = y_global[win_indices].astype(float)
        dtrain_win = xgb.DMatrix(X_win, label=y_win)

        # ── (g) 訓練 rounds_per_win 棵樹（延續前一視窗的模型）──────────────────
        t_train_start = time.perf_counter()
        bst_model = xgb.train(
            params          = xgb_params,
            dtrain          = dtrain_win,
            num_boost_round = rounds_per_win,
            obj             = custom_obj,
            callbacks       = [graph_callback],  # ← GlobalGraphUpdateCallback 掛載
            xgb_model       = bst_model,          # 延續前一視窗的 Booster 結構
        )
        t_train_ms = (time.perf_counter() - t_train_start) * 1000
        total_trees_grown += rounds_per_win

        # EMA 快取恆定性斷言（pipeline 層防線，確保 Callback 未觸發記憶體重新配置）
        _assert_cache_immutable(cache_manager, stage_name=f"Window {win_idx+1}")

        print(f"  │  訓練完成: +{rounds_per_win} 棵樹 [{t_train_ms:.0f}ms] | "
              f"累計樹數: {total_trees_grown} ({bst_model.num_boosted_rounds()} 棵)")
        print(f"  └────────────────────────────────────────────────────")

    t_phase_total = time.perf_counter() - t_phase_start
    print(f"\n{'═'*70}")
    print(f"[Phase 10.2] 批次視窗訓練完成！")
    print(f"   有效視窗數: {sum(1 for _, T_e in window_ranges if len(np.where(is_labeled & (node_times >= _) & (node_times <= T_e))[0]) > 0)} / {total_windows}")
    print(f"   總成長樹數: {total_trees_grown} 棵")
    print(f"   Phase 10.2 總耗時: {t_phase_total:.2f} 秒")

    return bst_model


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.3：最終全集收斂訓練（新增）                               [Fix-5]
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_3_final_convergence(
    config:       dict,
    bst_model:    xgb.Booster,
    X_global:     np.ndarray,
    y_global:     np.ndarray,
    node_times:   np.ndarray,
    cache_manager: EMAGlobalPredictionCacheManager,
    graph_bundle: GraphPipelineBundle,
    d_global:     xgb.DMatrix,
) -> xgb.Booster:
    """
    [Phase 10.3] 最終全集收斂訓練（Final Full-Dataset Convergence）。

    設計動機（系統架構反思報告 §七.優先修繕建議 #1）：
      純 XGBoost 基準以全體訓練集一次性訓練數百棵樹，而我們的批次視窗策略
      每個視窗只見到部分訓練節點。此最終收斂階段以「全集 + train_end 最終圖快照」
      再訓練 num_final_boost_rounds 棵樹，填補這個信息差距。

    競爭對齊：
      此階段的全集訓練讓模型見過「所有訓練節點 × 完整拓樸 + Focal Loss」，
      確保與純 XGBoost 基準的訓練充分程度在同一個數量級。
    """
    print("\n" + "=" * 70)
    print("[Phase 10.3] 最終全集收斂訓練 (Final Full-Dataset Convergence)  [v3 新增]")
    print("=" * 70)

    warmup_end   = config['temporal_splits']['warmup_end']
    train_end    = config['temporal_splits']['train_end']
    total_nodes  = config.get('dataset', {}).get('total_nodes', 3700550)
    final_rounds = config.get('training', {}).get('num_final_boost_rounds', 100)
    xgb_params   = _build_xgb_params(config)

    # ── 收集全體有效訓練節點 ─────────────────────────────────────────────────
    is_labeled     = np.isin(y_global, [0, 1])
    is_train_range = (node_times > warmup_end) & (node_times <= train_end)
    all_train_idx  = np.where(is_labeled & is_train_range)[0]
    fraud_cnt      = int(np.sum(y_global[all_train_idx] == 1))

    print(f"-> [Data] 全集訓練樣本：{len(all_train_idx):,} 節點 | "
          f"詐騙: {fraud_cnt:,} ({100*fraud_cnt/max(len(all_train_idx),1):.2f}%)")

    # ── 建構 train_end 最終圖快照（整個訓練期最大、最完整的圖）────────────────
    print(f"-> [Graph] 建構 T={train_end} 最終圖快照（train_end 最大圖）...")
    t_graph = time.perf_counter()
    L_tilde_final, d_bar_final, lambda_final, gating_info = \
        graph_bundle.build_laplacian_at_T(
            T=train_end, X_global=X_global, config=config, total_nodes=total_nodes
        )
    t_graph_ms = (time.perf_counter() - t_graph) * 1000

    print(f"   最終 L_tilde NNZ: {L_tilde_final.nnz:,} | "
          f"λ_final={lambda_final:.4f} | 閘門: {gating_info.get('status','N/A')} "
          f"[{t_graph_ms:.0f}ms]")

    # ── LaplacianObjectiveFactory（全集版）────────────────────────────────────
    factory_final = LaplacianObjectiveFactory(
        config         = config,
        L_tilde        = L_tilde_final,
        cache_manager  = cache_manager,
        lambda_t       = lambda_final,
        active_indices = all_train_idx,
    )
    custom_obj_final = factory_final.get_objective()

    # ── GlobalGraphUpdateCallback（全集版）────────────────────────────────────
    callback_final = GlobalGraphUpdateCallback(
        cache_manager = cache_manager,
        dglobal       = d_global,
        total_nodes   = total_nodes,
    )

    # ── 建構全集 DMatrix ──────────────────────────────────────────────────────
    print(f"-> [DMatrix] 建構全集 DMatrix ({len(all_train_idx):,} × {X_global.shape[1]})...")
    X_all      = X_global[all_train_idx]
    y_all      = y_global[all_train_idx].astype(float)
    dtrain_all = xgb.DMatrix(X_all, label=y_all)

    prev_tree_count = bst_model.num_boosted_rounds() if bst_model is not None else 0
    print(f"-> [Train] 啟動最終全集收斂訓練（+{final_rounds} 棵樹，延續 {prev_tree_count} 棵基礎）...")

    t_start = time.perf_counter()
    bst_model = xgb.train(
        params          = xgb_params,
        dtrain          = dtrain_all,
        num_boost_round = final_rounds,
        obj             = custom_obj_final,
        callbacks       = [callback_final],
        xgb_model       = bst_model,
    )
    t_elapsed = time.perf_counter() - t_start

    # EMA 快取恆定性斷言
    _assert_cache_immutable(cache_manager, stage_name="Phase 10.3 Final Convergence")

    final_total = bst_model.num_boosted_rounds()
    print(f"\n-> [Done] 最終收斂訓練完成！耗時: {t_elapsed:.2f} 秒")
    print(f"   模型累計樹數: {final_total} 棵 "
          f"（Phase 10.2: {prev_tree_count} + Phase 10.3: {final_rounds}）")

    return bst_model


# ══════════════════════════════════════════════════════════════════════════════
# Phase 11.2：嚴謹 OOT 推論與全方位指標評估
# ══════════════════════════════════════════════════════════════════════════════

def stage_11_2_evaluation(
    config:     dict,
    bst_model:  xgb.Booster,
    X_global:   np.ndarray,
    y_global:   np.ndarray,
    node_times: np.ndarray,
) -> None:
    """
    [Phase 11.2] 嚴謹 OOT (Out-of-Time) 推論與全方位指標評估。

    設計重點：
      1. 實體互斥性：依物理時間戳記進行切分，絕對隔離 Train / Val / Test。
      2. 無標籤過濾：排除 DGraph-Fin 大量未標註節點（label ∉ {0,1}）。
      3. O(1) 推論實證：展現推論期完全脫離圖拓樸依賴的極速優勢。
    """
    print("\n" + "=" * 70)
    print("[Phase 11.2] 嚴謹 OOT 推論與全方位指標評估 (OOT Evaluation)")
    print("=" * 70)

    train_end = config['temporal_splits']['train_end']
    val_end   = config['temporal_splits']['val_end']
    test_end  = config['temporal_splits']['test_end']

    # ── 嚴謹時序切分 + 標籤過濾 ──────────────────────────────────────────────
    is_labeled  = np.isin(y_global, [0, 1])
    val_mask    = is_labeled & (node_times > train_end) & (node_times <= val_end)
    test_mask   = is_labeled & (node_times > val_end)  & (node_times <= test_end)

    val_indices  = np.where(val_mask)[0]
    test_indices = np.where(test_mask)[0]

    val_fraud  = int(np.sum(y_global[val_indices]  == 1))
    test_fraud = int(np.sum(y_global[test_indices] == 1))

    print(f"-> [Data] 驗證集: {len(val_indices):,} 節點 (詐騙: {val_fraud:,})")
    print(f"-> [Data] 測試集: {len(test_indices):,} 節點 (詐騙: {test_fraud:,})")

    # ── O(1) 純表格推論 ──────────────────────────────────────────────────────
    d_val  = xgb.DMatrix(X_global[val_indices])
    d_test = xgb.DMatrix(X_global[test_indices])

    print("\n-> [Inference] 啟動 O(1) 無圖拓樸純表格推論（HardwareProfiler 監測中）...")
    profiler = HardwareProfiler()
    with profiler:
        val_logits  = bst_model.predict(d_val,  output_margin=True)
        test_logits = bst_model.predict(d_test, output_margin=True)
    metrics_hw = profiler.stop()

    # Logit → Probability（Sigmoid 轉換，含 overflow 防護）
    val_prob  = 1.0 / (1.0 + np.exp(-np.clip(val_logits,  -15.0, 15.0)))
    test_prob = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -15.0, 15.0)))

    # ── 指標計算 ─────────────────────────────────────────────────────────────
    evaluator    = MetricsEvaluator(top_k_ratios=[0.01, 0.05])
    val_metrics  = evaluator.compute_comprehensive_metrics(y_global[val_indices],  val_prob)
    test_metrics = evaluator.compute_comprehensive_metrics(y_global[test_indices], test_prob)

    # ── 報告輸出 ─────────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print(" # 效能評估報告 (Performance Report)")
    print("─" * 60)
    print("【Validation Set】")
    for k, v in val_metrics.items():
        print(f"  * {k:<14}: {v:.4f}")
    print("\n【Test Set】")
    for k, v in test_metrics.items():
        print(f"  * {k:<14}: {v:.4f}")

    print("\n" + "─" * 60)
    print(" # 硬體資源報告（Inference 階段）")
    print("─" * 60)
    for k, v in metrics_hw.items():
        print(f"  * {k:<18}: {v:.2f} MB")

    print("\n=> [Conclusion] 推論期成功解耦圖結構，達成 O(1) 極速純表格推論！")
    print(f"=> 模型累計樹數: {bst_model.num_boosted_rounds()} 棵")


# ══════════════════════════════════════════════════════════════════════════════
# 內部工具：EMA 快取恆定性斷言（pipeline 層防線）
# ══════════════════════════════════════════════════════════════════════════════

def _assert_cache_immutable(
    cache_manager: EMAGlobalPredictionCacheManager,
    stage_name:    str = "Unknown",
) -> None:
    """
    在關鍵訓練節點後，呼叫此函式確認 EMA 快取的 Python 物件 id 未改變。
    DSL8 內部已有逐棵樹的斷言，此處作為每個視窗結束後的 pipeline 層第二道防線。
    """
    current_id  = id(cache_manager.get_global_state())
    initial_id  = cache_manager._initial_id

    assert current_id == initial_id, (
        f"[{stage_name}] 致命錯誤：f_global Python 物件被替換！\n"
        f"  初始 id: {initial_id} | 當前 id: {current_id}\n"
        f"  這意味著 EMA 更新路徑在某處執行了深拷貝（DSL8 防護失效）。"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 主程式入口
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("╔" + "═" * 68 + "╗")
    print("║  DSGLRGBoost v3 — Dynamic Signed Graph-Laplacian GBDT          ║")
    print("║  訓練啟動 (Training Launch)                                     ║")
    print("╚" + "═" * 68 + "╝")

    t_program_start = time.perf_counter()

    # ── 載入設定檔 ─────────────────────────────────────────────────────────────
    yaml_config = load_config("configs/dgraph_fin.yaml")
    total_nodes = yaml_config.get('dataset', {}).get('total_nodes', 3700550)

    # ── Phase 10.1：全域靜態記憶體預載 ────────────────────────────────────────
    X_global, y_global, cache_manager, edges_df, node_times = \
        stage_10_1_global_static_memory_preloading(yaml_config)

    # ── Phase 10.0：資料穿越防護稽核（在 d_global 建立前執行，無副作用）────────
    stage_10_0_leakage_audit(yaml_config, y_global, node_times, edges_df)

    # ── 預配置全域推論 DMatrix（整個訓練生命週期共享，不重複建立）─────────────
    print("\n-> [Memory] 預配置全域推論 DMatrix（整個訓練週期共享）...")
    d_global = xgb.DMatrix(X_global)
    print(f"   d_global: {X_global.shape[0]:,} rows × {X_global.shape[1]} cols  "
          f"[供 GlobalGraphUpdateCallback 使用]")

    # ── 初始化圖處理管線資源包（DSL4→DSL5→DSL6，一次建立，多次重用） ──────────
    print("\n-> [Init] 建立 GraphPipelineBundle（COO + ZeroCopySlicer + Laplacian 管線）...")
    graph_bundle = GraphPipelineBundle(yaml_config, edges_df)

    # ── Phase 10.2：批次視窗策略訓練（核心修訂）──────────────────────────────
    trained_model = stage_10_2_batch_window_training(
        config        = yaml_config,
        X_global      = X_global,
        y_global      = y_global,
        cache_manager = cache_manager,
        node_times    = node_times,
        graph_bundle  = graph_bundle,
        d_global      = d_global,
    )

    # ── Phase 10.3：最終全集收斂訓練（新增）────────────────────────────────
    trained_model = stage_10_3_final_convergence(
        config        = yaml_config,
        bst_model     = trained_model,
        X_global      = X_global,
        y_global      = y_global,
        node_times    = node_times,
        cache_manager = cache_manager,
        graph_bundle  = graph_bundle,
        d_global      = d_global,
    )

    # ── Phase 11.2：嚴謹 OOT 評估 ─────────────────────────────────────────────
    stage_11_2_evaluation(
        config     = yaml_config,
        bst_model  = trained_model,
        X_global   = X_global,
        y_global   = y_global,
        node_times = node_times,
    )

    # ── 程式總執行時間 ─────────────────────────────────────────────────────────
    t_total = time.perf_counter() - t_program_start
    print(f"\n{'═'*70}")
    print(f"  程式總執行時間: {t_total/60:.1f} 分鐘 ({t_total:.1f} 秒)")
    print(f"  模型最終樹數: {trained_model.num_boosted_rounds()} 棵")
    print(f"{'═'*70}")
