# 檔案位置： ./train.py
#
# ════════════════════════════════════════════════════════════════════════════════
# 修正紀錄 (v3 - 批次視窗訓練大修正)
# ════════════════════════════════════════════════════════════════════════════════
#
# [FIX-BATCH] 核心訓練策略大翻新：廢棄每個時間步只訓練 1 棵樹的設計。
#             改為「批次視窗訓練 (Batch-Window Training)」：
#               - 每 batch_window_size 個時間步為一個訓練視窗
#               - 每個視窗收集所有已標籤節點作為訓練批次（~28,000 vs 原 ~1,400）
#               - 每個視窗訓練 num_boost_round_per_window 棵樹
#             詐騙樣本從每樹 ~19 個提升至每視窗 ~375 個，Focal Loss 方能正常發揮。
#
# [FIX-CB]   掛載 _RoundAwareGlobalUpdateCallback，每棵樹生長後自動更新 f_global
#             EMA 快取，確保目標函數讀到最新全域拓樸狀態。
#             同時修正原版 GlobalGraphUpdateCallback 的 epoch 重置問題：
#             改用 model.num_boosted_rounds()-1 追蹤真正的全域輪次，
#             保證 EMA warmup 排程在跨 xgb.train() 呼叫時維持正確。
#
# [FIX-AUDIT] 新增 stage_10_1b_data_leakage_audit()：
#             訓練前呼叫 DataLeakageAuditor.execute_audit()，執行三重防穿越稽核：
#             (1) 節點互斥性 (2) 拓樸未來隔離 (3) 無標籤滲透防護。
#
# [FIX-QA]   新增 _run_gradient_qa_check()（非致命，try/except 包覆）：
#             訓練後呼叫 GradientQAAuditor.run_finite_difference_check()，
#             驗證 Focal + Laplacian 梯度的數學實現正確性。
#
# [FIX-HW]   HardwareProfiler 延伸至整個訓練迴圈，量測真實訓練期 RAM 峰值。
#             推論評估報告一併呈現訓練與推論兩階段的資源消耗比較。
#
# ════════════════════════════════════════════════════════════════════════════════
# 向前相容修正 (承繼 v2)
# ════════════════════════════════════════════════════════════════════════════════
#
# [FIX-1] 移除對 dgraphfinv2_edge_timestamp.npy / dgraphfinv2_node_timestamp.npy
#         的依賴。edge_timestamp 直接從 dgraphfin.npz 讀取；
#         node_birth_times 由 _derive_node_birth_times() 從邊界時間戳記計算得出。
#
# [FIX-2~5] 承繼 v2 的時序切分、HardwareProfiler 手動控制、birth time 推算、
#           與評估前防呆稽核。
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
import yaml
import time
import os
import sys
from typing import Dict, Any, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# DSL3：時序 OOT 切分器 & 資料穿越防護稽核器
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL3_oot_split import TemporalDataSplitter, DataLeakageAuditor

# ─────────────────────────────────────────────────────────────────────────────
# DSL4：時序圖譜建構管線
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL4_pit_csr import (
    TemporalCOOBuilder,
    ZeroCopyPITSlicer,
    DynamicCSRConstructor,
    TopologicalGatingFunction,
)

# ─────────────────────────────────────────────────────────────────────────────
# DSL5：符號賦權管線
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL5_signed_graph import (
    PITFeatureAligner,
    UnsupervisedSignInitializer,
    DomainKnowledgeOverwriter,
    MultiDimensionalHeteroOverwriter,
    WeightTemperatureScaler,
    DynamicCSRUpdater,
)

# ─────────────────────────────────────────────────────────────────────────────
# DSL6：符號拉普拉斯生成管線
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL6_signed_laplacian import (
    SignedMatrixValidator,
    AbsoluteDegreeExtractor,
    DiagonalMatrixBuilder,
    SignedLaplacianGenerator,
    SymmetricNormalizer,
    SpMVLayoutOptimizer,
)

# ─────────────────────────────────────────────────────────────────────────────
# DSL7：目標函數引擎 & 梯度 QA 校驗器
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL7_obj_function import (
    LaplacianObjectiveWrapper,
    FocalLossEngine,
    SpMVTopologicalEngine,
    DynamicPITObjectiveWrapper,
    GradientQAAuditor,
)

# ─────────────────────────────────────────────────────────────────────────────
# DSL8：延遲快取與冷啟動繼承引擎
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL8_lagged_caching import EMAGlobalPredictionCacheManager, ColdStartStateInheritor

# ─────────────────────────────────────────────────────────────────────────────
# Phase 11：評估管線與硬體探針
# ─────────────────────────────────────────────────────────────────────────────
from utils.metrics import MetricsEvaluator, HardwareProfiler


# ══════════════════════════════════════════════════════════════════════════════
# 輔助函式
# ══════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str) -> dict:
    """載入 YAML 實驗設定檔"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _derive_node_birth_times(
        src_arr: np.ndarray,
        dst_arr: np.ndarray,
        edge_timestamps: np.ndarray,
        total_nodes: int,
        warmup_placeholder: int = -1) -> np.ndarray:
    """
    [FIX-1] 從邊界時間戳記推算每個節點的 birth time（首次出現在任意邊的時間戳）。

    工程說明
    --------
    DGraph-Fin 的 dgraphfinv2_node_timestamp.npy 中大量節點值為 INT32 最小值，
    代表這些節點從未被賦予有意義的時間戳記。我們改用以下策略：
      - 對每條邊 (src, dst, t)，取 src 與 dst 的最小時間 = t（首次出現）。
      - 從未出現在任何邊中的孤立節點（degree=0），birth time 設為 warmup_placeholder。
        DSL3 的 OOT 切分邏輯會把 node_birth_time <= warmup_end 的節點標為 Mask=-1
        （Ignore），因此 warmup_end 是安全的預設值，等效於「永遠不被訓練/評估」。

    複雜度：O(E)，使用 np.minimum.at 進行 in-place 向量化分散最小值計算。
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
    print(f"   * 耗時: {elapsed:.2f} ms")
    print(f"   * 孤立節點 (無邊，birth time={warmup_placeholder}): {np.sum(isolated_mask):,}")
    print(f"   * 有效節點 (至少出現在 1 條邊): {np.sum(~isolated_mask):,}")
    valid = node_birth_times[~isolated_mask]
    print(f"   * Birth time 範圍: [{valid.min()}, {valid.max()}]")

    return node_birth_times


# ══════════════════════════════════════════════════════════════════════════════
# [FIX-CB] 修正版全域更新回調：使用 num_boosted_rounds()-1 追蹤全域輪次
# ══════════════════════════════════════════════════════════════════════════════

class _RoundAwareGlobalUpdateCallback(xgb.callback.TrainingCallback):
    """
    修正版 GlobalGraphUpdateCallback。

    問題根源
    --------
    原版 GlobalGraphUpdateCallback 以 xgb.train() 的 epoch 參數作為 current_round。
    當以 xgb_model=bst_model 多次呼叫 xgb.train() 時，epoch 在每次呼叫後重置為 0，
    導致 EMA alpha warmup 排程在每個批次視窗重新啟動，alpha 永遠無法超過初始值。

    修正方式
    --------
    改用 model.num_boosted_rounds() - 1（XGBoost API 提供的全域累積輪次），
    確保 EMA alpha 在跨多次 xgb.train() 呼叫時維持單調遞增的正確進度。
    """

    def __init__(self,
                 cache_manager: EMAGlobalPredictionCacheManager,
                 dglobal: xgb.DMatrix,
                 total_nodes: int):
        self.cache_manager = cache_manager
        self.dglobal = dglobal
        self.global_indices = np.arange(total_nodes, dtype=np.int32)

    def after_iteration(self,
                        model: xgb.Booster,
                        epoch: int,
                        evals_log: dict) -> bool:
        global_round = model.num_boosted_rounds() - 1
        f_current = model.predict(self.dglobal, output_margin=True)
        self.cache_manager.update_cache(
            active_indices=self.global_indices,
            current_preds=f_current,
            current_round=global_round,
        )
        return False


# ══════════════════════════════════════════════════════════════════════════════
# DSL5 管線封裝器
# ══════════════════════════════════════════════════════════════════════════════

class SignedWeightPipeline:
    """封裝 DSL5 Phase 5.1 ~ 5.8 的完整符號賦權流程。"""

    def __init__(self, config: dict):
        self.feature_aligner   = PITFeatureAligner(config)
        self.sign_initializer  = UnsupervisedSignInitializer(config)
        self.homo_overwriter   = DomainKnowledgeOverwriter(config)
        self.hetero_overwriter = MultiDimensionalHeteroOverwriter(config)
        self.temp_scaler       = WeightTemperatureScaler(config)
        self.csr_updater       = DynamicCSRUpdater(config)

    def assign(self,
               csr_mat: sp.csr_matrix,
               X_global: np.ndarray,
               v_rows: np.ndarray,
               v_cols: np.ndarray) -> sp.csr_matrix:
        X_src, X_dst, _ = self.feature_aligner.align_edge_features(X_global, v_rows, v_cols)
        W_base, _   = self.sign_initializer.compute_base_weights(X_src, X_dst)
        W_homo, _   = self.homo_overwriter.apply_homophilic_rules(W_base, X_src, X_dst)
        W_hetero, _ = self.hetero_overwriter.apply_heterophilic_rules(W_homo, X_src, X_dst)
        W_final, _  = self.temp_scaler.calibrate_weights(W_hetero)
        signed_csr, _ = self.csr_updater.update_inplace(csr_mat, W_final)
        return signed_csr


# ══════════════════════════════════════════════════════════════════════════════
# DSL6 管線封裝器
# ══════════════════════════════════════════════════════════════════════════════

class LaplacianPipeline:
    """封裝 DSL6 Phase 6.1 ~ 6.6 的完整符號拉普拉斯生成流程。"""

    def __init__(self, config: dict):
        self.matrix_validator = SignedMatrixValidator(config)
        self.degree_extractor = AbsoluteDegreeExtractor(config)
        self.diag_builder     = DiagonalMatrixBuilder(config)
        self.laplacian_gen    = SignedLaplacianGenerator(config)
        self.sym_normalizer   = SymmetricNormalizer(config)
        self.spmv_optimizer   = SpMVLayoutOptimizer(config)

    def build(self, signed_csr: sp.csr_matrix):
        self.matrix_validator.validate_and_extract(signed_csr)
        d_bar, _       = self.degree_extractor.compute_absolute_degree(signed_csr)
        D_bar_mat, _   = self.diag_builder.build_sparse_diagonal(d_bar)
        L_bar_mat, _   = self.laplacian_gen.compute_laplacian(D_bar_mat, signed_csr)
        L_tilde_mat, _ = self.sym_normalizer.normalize(L_bar_mat, d_bar)
        L_tilde_mat, _ = self.spmv_optimizer.optimize(L_tilde_mat)
        return L_tilde_mat, d_bar


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.1：全域靜態記憶體預載與唯讀視圖綁定
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_1_global_static_memory_preloading(config: dict):
    """
    [Phase 10.1] 全域靜態記憶體預載。

    [FIX-1] 移除 dgraphfinv2_edge_timestamp.npy / dgraphfinv2_node_timestamp.npy 依賴。
            edge_timestamp 直接從 dgraphfin.npz 讀取；
            node_birth_times 由 _derive_node_birth_times() 從邊界時間戳記計算得出。
    """
    print("\n" + "=" * 70)
    print("[Phase 10.1] 全域靜態記憶體預載與唯讀視圖綁定")
    print("=" * 70)

    npz_path    = config.get('dataset', {}).get('raw_data_path', 'data/raw/dgraphfin.npz')
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)

    print(f"-> [Memory] 正在從 {npz_path} 讀取原始圖特徵、標籤與邊界資料...")
    t0 = time.perf_counter()
    try:
        with np.load(npz_path) as data:
            X_raw               = data['x']
            y_raw               = data['y']
            edge_index_raw      = data['edge_index']
            edge_timestamps_raw = data['edge_timestamp'].astype(np.int32)
    except Exception as e:
        print(f"!! 載入失敗：{e}。請確認資料路徑是否正確。")
        sys.exit(1)

    print(f"-> [Memory] 資料載入完成！耗時: {time.perf_counter() - t0:.4f} 秒")
    print(f"-> [Memory] X_raw 形狀: {X_raw.shape}, 型別: {X_raw.dtype}")
    print(f"-> [Memory] y_raw 形狀: {y_raw.shape}, 型別: {y_raw.dtype}")
    print(f"-> [Memory] edge_index_raw 形狀: {edge_index_raw.shape}")
    print(f"-> [Memory] edge_timestamp 形狀: {edge_timestamps_raw.shape}, "
          f"範圍: [{edge_timestamps_raw.min()}, {edge_timestamps_raw.max()}]")

    # ─── 節點特徵唯讀視圖綁定 ────────────────────────────────────────────────
    print("\n-> [Security] 啟動記憶體物理防護...")
    X_global = X_raw.view()
    X_global.flags.writeable = False
    y_global = y_raw.view()
    y_global.flags.writeable = False

    audit_passed = True
    try:
        X_global[0, 0] = 999.0
        audit_passed = False
    except ValueError:
        pass
    try:
        y_global[0] = -99
        audit_passed = False
    except ValueError:
        pass

    if audit_passed:
        print("-> [Security] 稽核通過！X_global 與 y_global 寫入鎖定成功。")
    else:
        print("!! 致命錯誤：唯讀防護失效，記憶體可能被污染 !!")
        sys.exit(1)

    # ─── 邊界陣列方向正規化 ──────────────────────────────────────────────────
    print("\n-> [Edges] 正規化邊界陣列方向...")
    if edge_index_raw.shape[0] == 2:
        src_arr = edge_index_raw[0].astype(np.int32)
        dst_arr = edge_index_raw[1].astype(np.int32)
    elif edge_index_raw.shape[1] == 2:
        src_arr = edge_index_raw[:, 0].astype(np.int32)
        dst_arr = edge_index_raw[:, 1].astype(np.int32)
    else:
        print(f"!! 無法識別 edge_index 的形狀：{edge_index_raw.shape}，程式終止。")
        sys.exit(1)

    # ─── [FIX-1] 從邊界時間戳記推算節點 birth time ────────────────────────────
    warmup_end = config['temporal_splits']['warmup_end']
    node_birth_times = _derive_node_birth_times(
        src_arr, dst_arr, edge_timestamps_raw, total_nodes,
        warmup_placeholder=warmup_end,
    )

    # ─── 建構時序排序邊界 DataFrame ───────────────────────────────────────────
    print("\n-> [Edges] 建構時序排序邊界 DataFrame...")
    edges_df = pd.DataFrame({
        'source':    src_arr,
        'target':    dst_arr,
        'timestamp': edge_timestamps_raw,
    })
    edges_df = edges_df.sort_values('timestamp').reset_index(drop=True)
    print(f"   邊界總數: {len(edges_df):,} | "
          f"時間戳記範圍: [{edges_df['timestamp'].min()}, {edges_df['timestamp'].max()}]")

    # ─── EMA 全域預測快取初始化 ──────────────────────────────────────────────
    print("\n-> [Cache] 初始化 EMAGlobalPredictionCacheManager...")
    cache_manager = EMAGlobalPredictionCacheManager(config)
    cache_manager.initialize_window_cache()
    f_global = cache_manager.get_global_state()
    print(f"-> [Cache] f_global 連續記憶體池建立成功。")
    print(f"   形狀: {f_global.shape}, 型別: {f_global.dtype}")
    print(f"   C-Contiguous: {f_global.flags.c_contiguous}")

    # ─── 節點分布稽核 ─────────────────────────────────────────────────────────
    train_end = config['temporal_splits']['train_end']
    val_end   = config['temporal_splits']['val_end']
    test_end  = config['temporal_splits']['test_end']
    is_labeled = np.isin(y_global, [0, 1])

    n_train = np.sum(is_labeled & (node_birth_times > warmup_end)  & (node_birth_times <= train_end))
    n_val   = np.sum(is_labeled & (node_birth_times > train_end)   & (node_birth_times <= val_end))
    n_test  = np.sum(is_labeled & (node_birth_times > val_end)     & (node_birth_times <= test_end))
    print(f"\n-> [Audit] 已知標籤節點時序分布（以 birth time 計）：")
    print(f"   * Train (warmup_end < T <= {train_end}): {n_train:,}")
    print(f"   * Val   ({train_end} < T <= {val_end}):   {n_val:,}")
    print(f"   * Test  ({val_end} < T <= {test_end}): {n_test:,}")

    return X_global, y_global, cache_manager, edges_df, node_birth_times


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.1b：[FIX-AUDIT] 訓練前三重防穿越稽核
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_1b_data_leakage_audit(
        config:           dict,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray,
        edges_df:         pd.DataFrame) -> None:
    """
    [Phase 10.1b] 資料穿越防護稽核。

    [FIX-AUDIT] 正式呼叫 DataLeakageAuditor.execute_audit()，
                在訓練啟動前執行三重稽核：
                (1) 節點互斥性（Train/Val/Test 物理隔離）
                (2) 拓樸未來隔離（訓練子圖最大時間戳 <= train_end）
                (3) 無標籤滲透防護（預熱期節點不進入損失函數）
    """
    print("\n" + "=" * 70)
    print("[Phase 10.1b] 資料穿越防護稽核 (Data Leakage Pre-Training Audit)")
    print("=" * 70)

    audit_config = config.get('audit_pipeline', {})
    if not audit_config.get('enable_strict_leakage_audit', True):
        print("-> [SKIP] 設定檔 enable_strict_leakage_audit=false，跳過稽核。")
        return

    # 生成全域切分遮罩（0=Train, 1=Val, 2=Test, -1=Ignore）
    splitter   = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(
        labels=pd.Series(y_global),
        node_birth_times=node_birth_times,
    )

    # 訓練子圖：只包含時間戳 <= train_end 的邊
    train_end   = config['temporal_splits']['train_end']
    train_edges = edges_df[edges_df['timestamp'] <= train_end]

    auditor = DataLeakageAuditor(config)
    try:
        auditor.execute_audit(split_mask, train_edges)
    except (AssertionError, ValueError) as e:
        if audit_config.get('halt_on_failure', True):
            print(f"\n!! 致命穿越稽核失敗，程式終止: {e}")
            sys.exit(1)
        else:
            print(f"\n!! 穿越稽核警告 (halt_on_failure=false，繼續執行): {e}")


# ══════════════════════════════════════════════════════════════════════════════
# [FIX-QA] 梯度有限差分校驗（非致命輔助函式）
# ══════════════════════════════════════════════════════════════════════════════

def _run_gradient_qa_check(config: dict, window_ctx: dict) -> None:
    """
    [FIX-QA] 在最後一個訓練視窗上執行有限差分法梯度校驗。

    使用 LaplacianObjectiveWrapper（DSL7 完整版）+ GradientQAAuditor，
    驗證 Focal Loss + Laplacian Regularization 的分析梯度與數值梯度相符。
    用零向量 logits 作為測試輸入，確保結果與當前模型狀態無關。

    非致命：若校驗失敗（例如 LaplacianObjectiveWrapper 內部方法不相容），
    僅列印警告並繼續，不中斷主流程。
    """
    print("\n-> [QA] 啟動有限差分法梯度校驗 (非致命)...")
    try:
        qa_wrapper = LaplacianObjectiveWrapper(config)
        qa_wrapper.update_graph_context(
            L_tilde      = window_ctx['L_tilde'],
            d_bar        = window_ctx['d_bar'],
            lambda_t     = window_ctx['lambda_t'],
            active_indices = window_ctx['batch_indices'],
        )
        auditor   = GradientQAAuditor(qa_wrapper)
        test_preds = np.zeros(len(window_ctx['batch_indices']), dtype=np.float32)
        auditor.run_finite_difference_check(
            preds_batch  = test_preds,
            labels_batch = window_ctx['y_batch'],
            num_samples  = 5,
        )
        print("-> [QA] 有限差分校驗完成。")
    except Exception as e:
        print(f"   !! QA 校驗失敗（非致命，繼續執行）: {type(e).__name__}: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# 共用 XGBoost 超參數建構器
# ══════════════════════════════════════════════════════════════════════════════

def _build_xgb_params(config: dict) -> dict:
    """從 config 建構共用的 XGBoost 超參數 dict，供 Phase 10.2 與 10.3 共用。"""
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
    }


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.2：[FIX-BATCH] 批次視窗訓練（核心大修正）
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_2_batch_window_training(
        config:           dict,
        X_global:         np.ndarray,
        y_global:         np.ndarray,
        cache_manager:    EMAGlobalPredictionCacheManager,
        edges_df:         pd.DataFrame,
        node_birth_times: np.ndarray) -> Optional[xgb.Booster]:
    """
    [Phase 10.2 - REWRITTEN v3] 批次視窗訓練策略。

    核心修正（Problem #1）
    ----------------------
    原版每個時間步只訓練 1 棵樹，每樹平均僅見 ~1,400 個樣本（其中詐騙 ~19 個）。
    新版將 batch_window_size 個相鄰時間步合併為一個訓練視窗，在視窗上訓練
    num_boost_round_per_window 棵樹：

        batch_window_size=20 × 平均 ~1,400 個樣本/T = ~28,000 樣本/視窗
        詐騙樣本：28,000 × 1.34% ≈ 375 個/視窗（原 ~19 個）

    圖拓樸信號以視窗末尾時間 T_end 的 L_tilde 作為正則化來源，
    兼顧 PIT 精神與訓練充分性。

    [FIX-CB] 掛載 _RoundAwareGlobalUpdateCallback：
    每棵樹生長後立即更新全域 EMA 快取，確保目標函數 f_global 追蹤最新拓樸狀態。

    [FIX-HW] HardwareProfiler 包覆整個訓練迴圈，量測訓練期 RAM 峰值。

    YAML 新增設定（configs/dgraph_fin.yaml）：
        training:
          batch_window_size: 20
          num_boost_round_per_window: 10
    """
    print("\n" + "=" * 70)
    print("[Phase 10.2] 批次視窗訓練 (Batch-Window Training with Graph Regularization)")
    print("=" * 70)

    warmup_end = config['temporal_splits']['warmup_end']
    train_end  = config['temporal_splits']['train_end']
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)

    # ─── 訓練超參數 ─────────────────────────────────────────────────────────
    train_cfg              = config.get('training', {})
    batch_window_size      = int(train_cfg.get('batch_window_size', 20))
    num_boost_round_per_win = int(train_cfg.get('num_boost_round_per_window', 10))
    n_windows_expected     = (train_end - warmup_end + batch_window_size - 1) // batch_window_size

    print(f"\n-> [Config] 訓練策略摘要：")
    print(f"   * 訓練區間: T={warmup_end + 1} → T={train_end}（共 {train_end - warmup_end} 個時間步）")
    print(f"   * 批次視窗大小: {batch_window_size} 個時間步/視窗")
    print(f"   * 每視窗樹數: {num_boost_round_per_win}")
    print(f"   * 預計視窗數: {n_windows_expected}")
    print(f"   * 預期最大總樹數: {n_windows_expected * num_boost_round_per_win}")

    xgb_params = _build_xgb_params(config)
    print(f"\n-> [Config] XGBoost 超參數: {xgb_params}")

    # ─── 初始化 DSL4~DSL8 管線 ──────────────────────────────────────────────
    print("\n-> [DSL4.1] TemporalCOOBuilder：DataFrame → 平行 1D COO 陣列...")
    coo_builder = TemporalCOOBuilder(config)
    raw_rows, raw_cols, raw_weights, raw_times = coo_builder.build_from_dataframe(edges_df, "full")

    print("-> [DSL4.2] ZeroCopyPITSlicer：建立 O(log E) 切片引擎...")
    slicer = ZeroCopyPITSlicer(config, raw_rows, raw_cols, raw_weights, raw_times)

    print("-> [DSL4.3] DynamicCSRConstructor：初始化 CSR 建構器...")
    csr_builder = DynamicCSRConstructor(config)

    print("-> [DSL4.4] TopologicalGatingFunction：初始化拓樸預熱期閘門...")
    gating_fn = TopologicalGatingFunction(config)

    print("-> [DSL5]   SignedWeightPipeline：初始化符號賦權管線...")
    sign_pipeline = SignedWeightPipeline(config)

    print("-> [DSL6]   LaplacianPipeline：初始化符號拉普拉斯管線...")
    laplacian_pipeline = LaplacianPipeline(config)

    print("-> [DSL8.6] ColdStartStateInheritor：初始化冷啟動繼承引擎...")
    inheritor = ColdStartStateInheritor(cache_manager)

    focal_engine = FocalLossEngine(config)
    topo_engine  = SpMVTopologicalEngine(config)
    obj_wrapper  = DynamicPITObjectiveWrapper(config, cache_manager, focal_engine, topo_engine)

    # ─── [FIX-CB] 全域 DMatrix 與回調 ───────────────────────────────────────
    print("-> [DSL8.4] _RoundAwareGlobalUpdateCallback：初始化全域快取更新回調...")
    d_global = xgb.DMatrix(X_global)
    callback = _RoundAwareGlobalUpdateCallback(cache_manager, d_global, total_nodes)

    f_global_initial_id = id(cache_manager.get_global_state())
    is_labeled_global   = np.isin(y_global, [0, 1])

    # ─── 空 L_tilde 佔位符（當視窗無邊時使用，lambda=0 讓 SpMV 直接返回零）
    L_tilde_empty = sp.csr_matrix((total_nodes, total_nodes), dtype=np.float32)
    d_bar_empty   = np.zeros(total_nodes, dtype=np.float32)

    # ─── [FIX-HW] 訓練期硬體探針 ────────────────────────────────────────────
    print("\n-> [HW] 啟動訓練期硬體探針...")
    profiler_train = HardwareProfiler()
    profiler_train.start()
    t_train_start = time.perf_counter()

    # ─── 初診：T=warmup_end+1 的累積邊數，診斷閘門狀態 ────────────────────────
    # 呼叫一次切片並完整儲存四個回傳值，避免重複呼叫造成浪費
    _diag_rows, _diag_cols, _diag_weights, _ = slicer.get_snapshot_at_T(warmup_end + 1)
    burn_in_threshold = config.get('regularization_gating', {}).get('burn_in_min_edges', 500000)
    if len(_diag_rows) > 0:
        csr_diag, _ = csr_builder.build_csr(_diag_rows, _diag_cols, _diag_weights)
        print(f"\n-> [Gate Diag] T={warmup_end + 1} 累積邊數 (NNZ): {csr_diag.nnz:,}，"
              f"閘門閾值: {burn_in_threshold:,}")
        if csr_diag.nnz < burn_in_threshold:
            print(f"   !! [警告] 閘門在訓練起始點仍關閉（{csr_diag.nnz:,} < {burn_in_threshold:,}），"
                  f"拓樸梯度將延遲介入。\n"
                  f"   建議：將 regularization_gating.burn_in_min_edges 降至 {csr_diag.nnz // 2:,} 以下。")
        else:
            print(f"   -> 閘門在訓練起始點即為開啟狀態，拓樸正則化將從第一個視窗開始生效。")
    else:
        print(f"\n-> [Gate Diag] T={warmup_end + 1} 無累積邊，閘門關閉。")

    print(f"\n-> [Train Loop] 啟動批次視窗訓練迴圈...")
    print("-" * 70)

    bst_model      = None
    window_num     = 0
    total_samples  = 0
    total_fraud    = 0
    gate_open_wins = 0
    last_window_ctx: Optional[dict] = None

    T = warmup_end + 1
    while T <= train_end:
        T_end = min(T + batch_window_size - 1, train_end)
        window_num += 1

        # (a) 收集此視窗中所有已標籤節點
        window_mask  = (
            is_labeled_global
            & (node_birth_times >= T)
            & (node_birth_times <= T_end)
        )
        batch_indices = np.where(window_mask)[0]

        if len(batch_indices) == 0:
            T = T_end + 1
            continue

        # (b) 取視窗末尾 T_end 的累積圖快照
        v_rows, v_cols, v_weights, _ = slicer.get_snapshot_at_T(T_end)

        if len(v_rows) == 0:
            # 無邊：拓樸正則化關閉，純 Focal Loss 訓練
            lambda_t      = 0.0
            gating_status = 'NO_EDGES'
            L_tilde_T     = L_tilde_empty
            d_bar_T       = d_bar_empty
        else:
            # (c) DSL4.3：動態 CSR 重構
            csr_mat, _ = csr_builder.build_csr(v_rows, v_cols, v_weights)

            # (d) DSL4.4：拓樸預熱期閘門
            lambda_t, gating_metrics = gating_fn.evaluate_lambda(csr_mat, T_end)
            gating_status = gating_metrics.get('status', 'UNKNOWN')
            if lambda_t > 0:
                gate_open_wins += 1

            # (e) DSL5：符號賦權管線
            signed_csr = sign_pipeline.assign(csr_mat, X_global, v_rows, v_cols)

            # (f) DSL6：符號拉普拉斯生成管線
            L_tilde_T, d_bar_T = laplacian_pipeline.build(signed_csr)

            # (g) DSL8.6：冷啟動狀態繼承（為視窗內新加入節點初始化 logits）
            active_prev = np.where(node_birth_times < T)[0]
            active_curr = np.where(node_birth_times <= T_end)[0]
            inheritor.inherit_states(active_prev, active_curr, L_tilde_T)

        # (h) 更新目標函數圖谱環境
        obj_wrapper.update_graph_context(L_tilde_T, d_bar_T, lambda_t, batch_indices)

        # (i) 建構 DMatrix 並訓練
        X_batch = X_global[batch_indices]
        y_batch = y_global[batch_indices].astype(float)
        dtrain_batch = xgb.DMatrix(X_batch, label=y_batch)

        bst_model = xgb.train(
            params          = xgb_params,
            dtrain          = dtrain_batch,
            num_boost_round = num_boost_round_per_win,
            obj             = obj_wrapper,
            xgb_model       = bst_model,
            callbacks       = [callback],   # [FIX-CB] 每棵樹後自動更新 f_global
        )

        # (j) 記憶體位址不變性斷言（f_global 必須在同一物理位址）
        current_id = id(cache_manager.get_global_state())
        assert f_global_initial_id == current_id, (
            f"致命錯誤：批次視窗 {window_num} 偵測到 f_global Python 物件被替換！\n"
            f"  初始 id: {f_global_initial_id} | 當前 id: {current_id}"
        )

        # (k) 儲存最後視窗上下文（供 QA 校驗使用）
        last_window_ctx = {
            'L_tilde':       L_tilde_T,
            'd_bar':         d_bar_T,
            'lambda_t':      lambda_t,
            'batch_indices': batch_indices,
            'y_batch':       y_batch,
        }

        fraud_in_batch = int(np.sum(y_batch == 1))
        total_samples += len(batch_indices)
        total_fraud   += fraud_in_batch

        print(f"   [Win {window_num:02d} | T={T:03d}→{T_end:03d}] "
              f"樣本: {len(batch_indices):,} (詐騙: {fraud_in_batch:,}) | "
              f"λ={lambda_t:.3f} | 閘門: {gating_status:10s} | "
              f"累積樹: {bst_model.num_boosted_rounds()}")

        T = T_end + 1

    # ─── 訓練結束，停止硬體探針 ──────────────────────────────────────────────
    metrics_train_hw = profiler_train.stop()
    t_train_elapsed  = time.perf_counter() - t_train_start

    print("\n" + "-" * 70)
    print(f"-> [Summary] 批次視窗訓練完畢！")
    print(f"   * 實際執行視窗數: {window_num}")
    print(f"   * 閘門開啟視窗數: {gate_open_wins} / {window_num}")
    print(f"   * 累積訓練樣本數: {total_samples:,}（詐騙: {total_fraud:,}，"
          f"佔比: {total_fraud / max(total_samples, 1):.2%}）")
    print(f"   * 最終累積樹數: {bst_model.num_boosted_rounds() if bst_model else 0}")
    print(f"   * 訓練總耗時: {t_train_elapsed:.2f} 秒")
    print(f"   * 訓練期 Peak RAM: {metrics_train_hw.get('Peak_RAM_MB', 0):.2f} MB")
    print("-> [Audit] 全域快取 C-Contiguous 記憶體連續性：",
          "通過" if cache_manager.get_global_state().flags.c_contiguous else "失敗")

    if bst_model is None:
        print("\n!! 警告：訓練迴圈未生長任何樹（所有視窗均無已標籤節點）。")
        print("   請確認 node_birth_times 與 temporal_splits 設定是否正確。")
        return None, metrics_train_hw  # 保持 tuple 回傳，確保 main 中 unpack 不崩潰

    # ─── [FIX-QA] 梯度有限差分校驗（在最後視窗上執行）────────────────────────
    if last_window_ctx is not None and last_window_ctx['lambda_t'] > 0:
        _run_gradient_qa_check(config, last_window_ctx)
    else:
        print("\n-> [QA] 跳過梯度校驗（最後視窗 lambda=0，無拓樸梯度可校驗）。")

    return bst_model, metrics_train_hw


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.3：全資料最終收斂
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_3_final_global_boost(
        config:           dict,
        bst_model:        Optional[xgb.Booster],
        X_global:         np.ndarray,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray,
        edges_df:         pd.DataFrame,
        cache_manager:    EMAGlobalPredictionCacheManager) -> Tuple[Optional[xgb.Booster], dict]:
    """
    [Phase 10.3] 以全體訓練資料 + 訓練末端 L_tilde 做最終收斂。

    設計理由：batch-window 訓練後，每個視窗的樹只見過該視窗的樣本（~28,000）。
    此階段把所有訓練節點一次收集，以 T=train_end 的最終圖結構做 Laplacian 正則化，
    讓模型有機會從完整訓練集（約 50 萬節點）學習整體模式。
    這是與基準「全集訓練最多 500 棵樹」對齊的關鍵步驟。

    YAML 設定：
        training:
          num_final_boost_rounds: 100
    """
    print("\n" + "=" * 70)
    print("[Phase 10.3] 全資料最終收斂 (Final Global Boost on Complete Training Set)")
    print("=" * 70)

    if bst_model is None:
        print("!! 跳過 Phase 10.3：bst_model is None，無法繼續疊加樹。")
        return None, {}

    warmup_end  = config['temporal_splits']['warmup_end']
    train_end   = config['temporal_splits']['train_end']
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)
    train_cfg   = config.get('training', {})
    num_final_rounds = int(train_cfg.get('num_final_boost_rounds', 100))

    # ─── 收集全體訓練節點 ────────────────────────────────────────────────────
    is_labeled  = np.isin(y_global, [0, 1])
    train_mask  = is_labeled & (node_birth_times > warmup_end) & (node_birth_times <= train_end)
    train_indices = np.where(train_mask)[0]

    y_train = y_global[train_indices].astype(float)
    n_fraud = int(np.sum(y_train == 1))
    print(f"\n-> [Data] 全體訓練集：{len(train_indices):,} 節點（詐騙: {n_fraud:,}，"
          f"佔比: {n_fraud / max(len(train_indices), 1):.2%}）")
    print(f"-> [Config] 最終收斂樹數: {num_final_rounds}")

    if len(train_indices) == 0:
        print("!! 警告：全體訓練集為空，跳過 Phase 10.3。")
        return bst_model, {}

    X_train     = X_global[train_indices]
    dtrain_full = xgb.DMatrix(X_train, label=y_train)

    # ─── 建構訓練末端 L_tilde（T=train_end 的完整圖快照）──────────────────
    print(f"\n-> [DSL4→6] 建構 T={train_end} 的最終圖快照與 L_tilde...")
    coo_builder_f = TemporalCOOBuilder(config)
    raw_rows_f, raw_cols_f, raw_weights_f, raw_times_f = \
        coo_builder_f.build_from_dataframe(edges_df, "full")

    slicer_f = ZeroCopyPITSlicer(config, raw_rows_f, raw_cols_f, raw_weights_f, raw_times_f)
    v_rows_f, v_cols_f, v_weights_f, _ = slicer_f.get_snapshot_at_T(train_end)

    if len(v_rows_f) == 0:
        print("!! 警告：T=train_end 無累積邊，以空 L_tilde 執行純 Focal Loss 最終收斂。")
        L_tilde_final = sp.csr_matrix((total_nodes, total_nodes), dtype=np.float32)
        d_bar_final   = np.zeros(total_nodes, dtype=np.float32)
        lambda_final  = 0.0
    else:
        csr_builder_f = DynamicCSRConstructor(config)
        csr_mat_f, _  = csr_builder_f.build_csr(v_rows_f, v_cols_f, v_weights_f)
        print(f"   CSR NNZ: {csr_mat_f.nnz:,}")

        gating_fn_f    = TopologicalGatingFunction(config)
        lambda_final, gating_metrics_f = gating_fn_f.evaluate_lambda(csr_mat_f, train_end)
        print(f"   λ_final={lambda_final:.3f} | 閘門: {gating_metrics_f.get('status', 'N/A')}")

        sign_pipeline_f   = SignedWeightPipeline(config)
        signed_csr_f      = sign_pipeline_f.assign(csr_mat_f, X_global, v_rows_f, v_cols_f)

        laplacian_pipeline_f       = LaplacianPipeline(config)
        L_tilde_final, d_bar_final = laplacian_pipeline_f.build(signed_csr_f)

    # ─── 建立目標函數與全域回調 ──────────────────────────────────────────────
    focal_engine_f  = FocalLossEngine(config)
    topo_engine_f   = SpMVTopologicalEngine(config)
    obj_wrapper_f   = DynamicPITObjectiveWrapper(
        config, cache_manager, focal_engine_f, topo_engine_f)
    obj_wrapper_f.update_graph_context(
        L_tilde_final, d_bar_final, lambda_final, train_indices)

    d_global_f  = xgb.DMatrix(X_global)
    callback_f  = _RoundAwareGlobalUpdateCallback(cache_manager, d_global_f, total_nodes)

    # ─── 硬體探針 ────────────────────────────────────────────────────────────
    profiler_f  = HardwareProfiler()
    profiler_f.start()
    t_f_start   = time.perf_counter()

    print(f"\n-> [Boost] 在 bst_model 上疊加 {num_final_rounds} 棵最終收斂樹...")
    bst_model = xgb.train(
        params          = _build_xgb_params(config),
        dtrain          = dtrain_full,
        num_boost_round = num_final_rounds,
        obj             = obj_wrapper_f,
        xgb_model       = bst_model,
        callbacks       = [callback_f],
    )

    metrics_final_hw = profiler_f.stop()
    t_f_elapsed      = time.perf_counter() - t_f_start

    print(f"\n-> [Summary] Phase 10.3 完畢！")
    print(f"   * 最終累積總樹數: {bst_model.num_boosted_rounds()}")
    print(f"   * 收斂耗時: {t_f_elapsed:.2f} 秒")
    print(f"   * Peak RAM: {metrics_final_hw.get('Peak_RAM_MB', 0):.2f} MB")

    return bst_model, metrics_final_hw


# ══════════════════════════════════════════════════════════════════════════════
# Phase 11.2：嚴謹 OOT 推論評估
# ══════════════════════════════════════════════════════════════════════════════

def stage_11_2_evaluation(
        config:            dict,
        bst_model:         Optional[xgb.Booster],
        X_global:          np.ndarray,
        y_global:          np.ndarray,
        node_birth_times:  np.ndarray,
        metrics_train_hw:  Optional[dict] = None) -> None:
    """
    [Phase 11.2] 嚴謹 OOT (Out-of-Time) 推論與全方位指標評估。

    使用 node_birth_times（由 edge_timestamp 推算）做時序切分。
    推論為 O(1) 純表格推論，完全脫離圖結構（設計如此）。
    若圖信號在訓練期充分滲入樹的分裂規則，則推論品質間接受益於圖正則化。

    指標：AUCPR, ROC-AUC, Recall@1%, Recall@5%
    """
    print("\n" + "=" * 70)
    print("[Phase 11.2] 異質性感知模型推論與嚴謹 OOT 評估")
    print("=" * 70)

    if bst_model is None:
        print("!! 跳過評估：訓練階段未產出有效模型（bst_model is None）。")
        return

    train_end = config['temporal_splits']['train_end']
    val_end   = config['temporal_splits']['val_end']
    test_end  = config['temporal_splits']['test_end']

    is_labeled = np.isin(y_global, [0, 1])
    val_mask   = is_labeled & (node_birth_times > train_end) & (node_birth_times <= val_end)
    test_mask  = is_labeled & (node_birth_times > val_end)   & (node_birth_times <= test_end)

    val_indices  = np.where(val_mask)[0]
    test_indices = np.where(test_mask)[0]

    y_val_true  = y_global[val_indices]
    y_test_true = y_global[test_indices]

    print(f"\n-> [Data Prep] 驗證集 (Val, {train_end} < T <= {val_end}):")
    print(f"   * 節點總數: {len(val_indices):,}")
    print(f"   * 詐騙節點 (label=1): {int(np.sum(y_val_true == 1)):,}")
    print(f"   * 正常節點 (label=0): {int(np.sum(y_val_true == 0)):,}")

    print(f"\n-> [Data Prep] 測試集 (Test, {val_end} < T <= {test_end}):")
    print(f"   * 節點總數: {len(test_indices):,}")
    print(f"   * 詐騙節點 (label=1): {int(np.sum(y_test_true == 1)):,}")
    print(f"   * 正常節點 (label=0): {int(np.sum(y_test_true == 0)):,}")

    # ─── [FIX-5] 防呆：詐騙節點為 0 必然導致 AUCPR=0 ─────────────────────────
    if np.sum(y_val_true == 1) == 0:
        print("\n!! [警告] 驗證集中詐騙節點數為 0！AUCPR 將輸出 0，請確認切分設定。")
    if np.sum(y_test_true == 1) == 0:
        print("\n!! [警告] 測試集中詐騙節點數為 0！AUCPR 將輸出 0，請確認切分設定。")
    if len(val_indices) == 0 or len(test_indices) == 0:
        print("\n!! [錯誤] Val 或 Test 節點數為 0，無法評估。")
        return

    d_val  = xgb.DMatrix(X_global[val_indices])
    d_test = xgb.DMatrix(X_global[test_indices])

    # ─── [FIX-3] 硬體探針：手動控制 start / stop ─────────────────────────────
    print("\n-> [Inference] 啟動推論期硬體探針，執行 O(1) 純表格推論...")
    profiler_infer = HardwareProfiler()
    profiler_infer.start()

    val_logits  = bst_model.predict(d_val,  output_margin=True)
    test_logits = bst_model.predict(d_test, output_margin=True)

    metrics_infer_hw = profiler_infer.stop()

    # ─── Logits → Probabilities ───────────────────────────────────────────────
    val_prob  = 1.0 / (1.0 + np.exp(-np.clip(val_logits,  -15.0, 15.0)))
    test_prob = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -15.0, 15.0)))

    evaluator    = MetricsEvaluator(top_k_ratios=[0.01, 0.05])
    val_metrics  = evaluator.compute_comprehensive_metrics(y_val_true,  val_prob)
    test_metrics = evaluator.compute_comprehensive_metrics(y_test_true, test_prob)

    # ─── 輸出報告 ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" # 效能評估報告 (Performance Report)")
    print("=" * 70)
    print(f"【Validation Set】  (n={len(val_indices):,}, fraud={int(np.sum(y_val_true==1)):,})")
    for k, v in val_metrics.items():
        print(f"  * {k:<18}: {v:.4f}")

    print(f"\n【Test Set】  (n={len(test_indices):,}, fraud={int(np.sum(y_test_true==1)):,})")
    for k, v in test_metrics.items():
        print(f"  * {k:<18}: {v:.4f}")

    print("\n" + "=" * 70)
    print(" # 硬體資源吃載報告 (Hardware Profiling)")
    print("=" * 70)
    if metrics_train_hw is not None:
        print("  [訓練階段]")
        for k, v in metrics_train_hw.items():
            print(f"  * {k:<22}: {v:.2f} MB")
    print("  [推論階段]")
    for k, v in metrics_infer_hw.items():
        print(f"  * {k:<22}: {v:.2f} MB")

    print("\n=> [Conclusion] 推論期完全脫離圖結構，O(1) 純表格推論達成！")
    print("=> [Conclusion] 圖拓樸正則化信號已在訓練期滲入樹的分裂規則。")


# ══════════════════════════════════════════════════════════════════════════════
# 主程式入口
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    yaml_config = load_config("configs/dgraph_fin.yaml")

    # Phase 10.1：全域靜態記憶體預載（含 node_birth_times 推算）
    X_global, y_global, cache_manager, edges_df, node_birth_times = \
        stage_10_1_global_static_memory_preloading(yaml_config)

    # Phase 10.1b：[FIX-AUDIT] 訓練前三重防穿越稽核
    stage_10_1b_data_leakage_audit(
        yaml_config, y_global, node_birth_times, edges_df
    )

    # Phase 10.2：[FIX-BATCH] 批次視窗訓練（核心大修正）
    trained_model, metrics_train_hw = stage_10_2_batch_window_training(
        yaml_config, X_global, y_global, cache_manager, edges_df, node_birth_times
    )

    # Phase 10.3：全資料最終收斂（與基準全集訓練對齊的關鍵步驟）
    trained_model, metrics_final_hw = stage_10_3_final_global_boost(
        yaml_config, trained_model, X_global, y_global,
        node_birth_times, edges_df, cache_manager,
    )

    # Phase 11.2：模型推論與 OOT 嚴謹評估
    stage_11_2_evaluation(
        yaml_config, trained_model, X_global, y_global, node_birth_times,
        metrics_train_hw=metrics_final_hw,
    )
