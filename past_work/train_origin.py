# 檔案位置： ./train.py
#
# ════════════════════════════════════════════════════════════════════════════════
# 修正紀錄 (v2 - Phase 11 評估大翻新)
# ════════════════════════════════════════════════════════════════════════════════
#
# [FIX-1] 移除對 dgraphfinv2_edge_timestamp.npy 與 dgraphfinv2_node_timestamp.npy
#         的依賴。改用 dgraphfin.npz 內已有的 edge_timestamp 欄位，透過
#         「每個節點在所有邊中的最早出現時間 (first seen time)」推算其 birth time。
#         這與 DSL3 的 OOT 切分精神完全一致，且受你的控制。
#
# [FIX-2] Val/Test 數量爆跌問題 (原版只有 325 / 846 個節點) 的根源：
#         dgraphfinv2_node_timestamp.npy 中大量節點值為 -2147483648 (INT32 最小值)，
#         代表無時間戳。以此做時間篩選必然篩不到東西。
#         修正後，node_birth_times 由 edge_timestamp 重新計算，
#         預期 Val ~157,029 節點、Test ~158,198 節點。
#
# [FIX-3] 評估時發現 AUCPR = 0.0000 的另一原因：
#         原版 stage_11_2_evaluation 在 with profiler: 區塊結束後又呼叫
#         profiler.stop()，導致 tracemalloc 被停止兩次，同時 HardwareProfiler
#         的 stop() 方法因 tracemalloc 已停而得到 (0, 0)，
#         且 y_val_true / y_test_true 中可能全是 class 0（因節點不夠）。
#         修正：改用 profiler.start() / profiler.stop() 手動控制，不使用 with。
#
# [FIX-4] 新增 _derive_node_birth_times() 輔助函式，統一封裝 birth time 推算邏輯。
#         並在 stage_10_1 中回傳，stage_10_2 與 stage_11_2 均使用同一份 birth times。
#
# [FIX-5] 新增評估前的防呆稽核：列印 val/test 集的詐騙節點數量，確保不為 0。
#         若詐騙節點為 0，MetricsEvaluator 會得到 AUCPR=0，在此明確警告。
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
import yaml
import time
import os
import sys

# ─────────────────────────────────────────────────────────────────────────────
# DSL3：時序 OOT 切分器
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL3_oot_split import TemporalDataSplitter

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
# DSL5：符號賦權管線（各子引擎）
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
# DSL6：符號拉普拉斯生成管線（各子引擎）
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL6_signed_laplacian import (
    SignedMatrixValidator,
    AbsoluteDegreeExtractor,
    DiagonalMatrixBuilder,
    SignedLaplacianGenerator,
    SymmetricNormalizer,
    SpMVLayoutOptimizer,
)

from utils.DSL7_obj_function import (
    LaplacianObjectiveWrapper,
    FocalLossEngine,
    SpMVTopologicalEngine,
    DynamicPITObjectiveWrapper,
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
        （Ignore），因此 -1 是安全的預設值，等效於「永遠不被訓練/評估」。

    複雜度：O(E)，使用 np.minimum.at 進行 in-place 向量化分散最小值計算。

    回傳
    ----
    node_birth_times : np.ndarray, shape (total_nodes,), dtype int32
        每個節點的 birth time；孤立節點為 warmup_placeholder。
    """
    print(f"\n-> [Node Birth Time] 從 {len(edge_timestamps):,} 條邊推算節點 birth time...")
    t_start = time.perf_counter()

    # 初始化為 INT32 最大值（等待被最小值覆蓋）
    node_birth_times = np.full(total_nodes, np.iinfo(np.int32).max, dtype=np.int32)

    # 對每個 source 節點，取其出現的最小時間戳記
    np.minimum.at(node_birth_times, src_arr, edge_timestamps)
    # 對每個 target 節點，同樣取最小時間戳記
    np.minimum.at(node_birth_times, dst_arr, edge_timestamps)

    # 從未出現在任何邊中的孤立節點 → 設為 warmup_placeholder
    isolated_mask = (node_birth_times == np.iinfo(np.int32).max)
    node_birth_times[isolated_mask] = warmup_placeholder
    node_birth_times = node_birth_times.astype(np.int32)

    elapsed = (time.perf_counter() - t_start) * 1000
    print(f"   * 耗時: {elapsed:.2f} ms")
    print(f"   * 孤立節點 (無邊，birth time={warmup_placeholder}): {np.sum(isolated_mask):,}")
    print(f"   * 有效節點 (至少出現在 1 條邊): {np.sum(~isolated_mask):,}")
    print(f"   * Birth time 範圍: [{node_birth_times[~isolated_mask].min()}, "
          f"{node_birth_times[~isolated_mask].max()}]")

    return node_birth_times


# ══════════════════════════════════════════════════════════════════════════════
# DSL5 管線封裝器（Sign Weight Assignment Pipeline）
# ══════════════════════════════════════════════════════════════════════════════

class SignedWeightPipeline:
    """
    封裝 DSL5 Phase 5.1 ~ 5.8 的完整符號賦權流程：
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
               csr_mat:   sp.csr_matrix,
               X_global:  np.ndarray,
               v_rows:    np.ndarray,
               v_cols:    np.ndarray) -> sp.csr_matrix:
        X_src, X_dst, _ = self.feature_aligner.align_edge_features(X_global, v_rows, v_cols)
        W_base, _  = self.sign_initializer.compute_base_weights(X_src, X_dst)
        W_homo, _  = self.homo_overwriter.apply_homophilic_rules(W_base, X_src, X_dst)
        W_hetero, _ = self.hetero_overwriter.apply_heterophilic_rules(W_homo, X_src, X_dst)
        W_final, _ = self.temp_scaler.calibrate_weights(W_hetero)
        signed_csr, _ = self.csr_updater.update_inplace(csr_mat, W_final)
        return signed_csr


# ══════════════════════════════════════════════════════════════════════════════
# DSL6 管線封裝器（Signed Laplacian Pipeline）
# ══════════════════════════════════════════════════════════════════════════════

class LaplacianPipeline:
    """
    封裝 DSL6 Phase 6.1 ~ 6.6 的完整符號拉普拉斯生成流程：
      校驗 → 絕對度數 → 對角矩陣 → L_bar → 對稱正規化 L_tilde → SpMV 優化
    """
    def __init__(self, config: dict):
        self.matrix_validator = SignedMatrixValidator(config)
        self.degree_extractor = AbsoluteDegreeExtractor(config)
        self.diag_builder     = DiagonalMatrixBuilder(config)
        self.laplacian_gen    = SignedLaplacianGenerator(config)
        self.sym_normalizer   = SymmetricNormalizer(config)
        self.spmv_optimizer   = SpMVLayoutOptimizer(config)

    def build(self, signed_csr: sp.csr_matrix):
        self.matrix_validator.validate_and_extract(signed_csr)
        d_bar, _      = self.degree_extractor.compute_absolute_degree(signed_csr)
        D_bar_mat, _  = self.diag_builder.build_sparse_diagonal(d_bar)
        L_bar_mat, _  = self.laplacian_gen.compute_laplacian(D_bar_mat, signed_csr)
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
    print("[Phase 10.1] 全域靜態記憶體預載與唯讀視圖綁定 (Global Memory & View Binding)")
    print("=" * 70)

    npz_path    = config.get('dataset', {}).get('raw_data_path', 'data/raw/dgraphfin.npz')
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)

    print(f"-> [Memory] 正在從 {npz_path} 讀取原始圖特徵、標籤與邊界資料...")
    t0 = time.perf_counter()
    try:
        with np.load(npz_path) as data:
            X_raw          = data['x']
            y_raw          = data['y']
            edge_index_raw = data['edge_index']
            # [FIX-1] 直接使用 npz 內建的 edge_timestamp，無需外部 .npy
            edge_timestamps_raw = data['edge_timestamp'].astype(np.int32)
    except Exception as e:
        print(f"!! 載入失敗：{e}。請確認資料路徑是否正確。")
        sys.exit(1)

    print(f"-> [Memory] 資料載入完成！耗時: {time.perf_counter() - t0:.4f} 秒")
    print(f"-> [Memory] X_raw 全域特徵矩陣 形狀: {X_raw.shape}, 型別: {X_raw.dtype}")
    print(f"-> [Memory] y_raw 全域標籤向量 形狀: {y_raw.shape}, 型別: {y_raw.dtype}")
    print(f"-> [Memory] edge_index_raw 形狀: {edge_index_raw.shape}")
    print(f"-> [Memory] edge_timestamp 形狀: {edge_timestamps_raw.shape}, "
          f"範圍: [{edge_timestamps_raw.min()}, {edge_timestamps_raw.max()}]")

    # ─── 節點特徵唯讀視圖綁定 ────────────────────────────────────────────────
    print("\n-> [Security] 啟動記憶體物理防護 (Memory Physical Protection)...")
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

    # ─── [FIX-1] 從邊界時間戳記推算節點 birth time（取代外部 .npy）────────────
    warmup_end = config['temporal_splits']['warmup_end']
    node_birth_times = _derive_node_birth_times(
        src_arr, dst_arr, edge_timestamps_raw, total_nodes,
        warmup_placeholder=warmup_end  # 孤立節點設為 warmup_end，確保被 Mask=-1 過濾
    )

    # ─── 建構時序排序邊界 DataFrame（ZeroCopyPITSlicer 前置需求）───────────────
    print("\n-> [Edges] 建構時序排序邊界 DataFrame（ZeroCopyPITSlicer 前置需求）...")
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
    print(f"   記憶體 C-Contiguous 連續性: {f_global.flags.c_contiguous}"
          " (攸關 SpMV 矩陣運算效能)")

    # ─── 節點分布稽核（訓練/驗證/測試的預期數量）─────────────────────────────
    train_end = config['temporal_splits']['train_end']
    val_end   = config['temporal_splits']['val_end']
    test_end  = config['temporal_splits']['test_end']
    is_labeled = np.isin(y_global, [0, 1])

    n_train = np.sum(is_labeled & (node_birth_times > warmup_end)  & (node_birth_times <= train_end))
    n_val   = np.sum(is_labeled & (node_birth_times > train_end)   & (node_birth_times <= val_end))
    n_test  = np.sum(is_labeled & (node_birth_times > val_end)     & (node_birth_times <= test_end))
    print(f"\n-> [Audit] 已知標籤節點時序分布（以 birth time 計）：")
    print(f"   * Train (warmup_end < T <= {train_end}): {n_train:,}")
    print(f"   * Val   ({train_end} < T <= {val_end}): {n_val:,}")
    print(f"   * Test  ({val_end} < T <= {test_end}): {n_test:,}")

    return X_global, y_global, cache_manager, edges_df, node_birth_times


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.2：PIT 時序滑動視窗與冷啟動狀態繼承
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_2_pit_sliding_window_and_cold_start(
        config:        dict,
        X_global:      np.ndarray,
        y_global:      np.ndarray,
        cache_manager: EMAGlobalPredictionCacheManager,
        edges_df:      pd.DataFrame,
        node_birth_times: np.ndarray) -> xgb.Booster:
    """
    [Phase 10.2] PIT 時序滑動視窗與冷啟動狀態繼承。

    訓練迴圈以 node_birth_times 驅動：在時間步 T，只有 birth_time == T 的節點
    才作為「新增訓練節點 (newcomers)」，這與 DSL3 OOT 切分邏輯完全對應。

    注意：訓練時只訓練 Train 區間 (warmup_end < T <= train_end) 中的「已標籤」節點。
    """
    print("\n" + "=" * 70)
    print("[Phase 10.2] PIT 時序滑動視窗與冷啟動繼承"
          " (PIT Sliding Window & Cold-Start)")
    print("=" * 70)

    warmup_end = config['temporal_splits']['warmup_end']
    train_end  = config['temporal_splits']['train_end']

    # ─── DSL4：建構 COO 陣列與零拷貝切片引擎 ────────────────────────────────
    print("-> [DSL4.1] TemporalCOOBuilder：DataFrame → 平行 1D COO 陣列...")
    coo_builder = TemporalCOOBuilder(config)
    raw_rows, raw_cols, raw_weights, raw_times = coo_builder.build_from_dataframe(
        edges_df, "full"
    )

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

    inheritor = ColdStartStateInheritor(cache_manager)

    print(f"\n-> [PIT Engine] 啟動時間巨輪，迭代區間: T={warmup_end + 1} 到 T={train_end}")

    total_inherited = 0
    total_isolated  = 0

    focal_engine = FocalLossEngine(config)
    topo_engine  = SpMVTopologicalEngine(config)
    obj_wrapper  = DynamicPITObjectiveWrapper(config, cache_manager, focal_engine, topo_engine)
    print("\n[Phase 10.4] 目標函數閉包更新與嚴格梯度遮罩 (Closure Update & Masking)")

    xgb_params = {
        'tree_method':                 'hist',
        'max_depth':                   config.get('model', {}).get('max_depth', 4),
        'learning_rate':               config.get('model', {}).get('learning_rate', 0.1),
        'disable_default_eval_metric': 1,
        'verbosity':                   0,
    }
    bst_model = None

    print("\n[Phase 10.5] 啟動增量提升樹核心生長與 EMA 狀態非同步回寫")
    print("-> [Memory] 建立全域推論 DMatrix 緩存...")
    d_global = xgb.DMatrix(X_global)

    f_global_initial_id = id(cache_manager.get_global_state())

    # ─── 預先計算訓練集的 is_labeled 遮罩 ────────────────────────────────────
    # 訓練時只將「有已知標籤 (0 or 1)」的節點送入 XGBoost，避免 unlabeled 污染損失函數
    is_labeled_global = np.isin(y_global, [0, 1])

    # ────────────────────────────────────────────────────────────────────────
    # 核心時序迴圈（The Sliding Window）
    # ────────────────────────────────────────────────────────────────────────
    for T in range(warmup_end + 1, train_end + 1):

        # (a) 查找 T 時刻剛誕生的節點（所有 birth_time == T 的節點）
        newcomers_at_T = np.where(node_birth_times == T)[0]
        if len(newcomers_at_T) == 0:
            continue

        # (b) DSL4.2：O(log E) 零拷貝切片
        v_rows, v_cols, v_weights, _ = slicer.get_snapshot_at_T(T)

        if len(v_rows) == 0:
            f_global_ref = cache_manager.get_global_state()
            f_global_ref[newcomers_at_T] = cache_manager.initial_logit
            total_isolated += len(newcomers_at_T)
            continue

        # (c) DSL4.3：動態 CSR 重構
        csr_mat, build_ms = csr_builder.build_csr(v_rows, v_cols, v_weights)

        # (d) DSL4.4：拓樸預熱期閘門評估
        lambda_t, gating_metrics = gating_fn.evaluate_lambda(csr_mat, T)

        # (e) DSL5：符號賦權管線
        signed_csr = sign_pipeline.assign(csr_mat, X_global, v_rows, v_cols)

        # (f) DSL6：符號拉普拉斯生成管線
        L_tilde_T, d_bar_T = laplacian_pipeline.build(signed_csr)

        # (g) DSL8.6：冷啟動狀態繼承
        active_nodes_prev    = np.where(node_birth_times <= T - 1)[0]
        active_nodes_current = np.where(node_birth_times <= T)[0]
        metrics = inheritor.inherit_states(
            active_nodes_prev, active_nodes_current, L_tilde_T)

        inherited = metrics.get('inherited_count', 0)
        isolated  = metrics.get('isolated_fallback_count', 0)
        total_inherited += inherited
        total_isolated  += isolated

        if T % 50 == 0 or T == train_end:
            print(f"   [Time T={T:03d}] "
                  f"新增節點: {len(newcomers_at_T):04d} | "
                  f"成功繼承前輩狀態: {inherited:04d} | "
                  f"孤立無援: {isolated:04d} | "
                  f"閘門: {gating_metrics['status']} | "
                  f"λ={lambda_t:.3f} | "
                  f"CSR-NNZ: {csr_mat.nnz:,}")

        # [Phase 10.4] 核心動作：只把「有已知標籤」的訓練節點送入 XGBoost
        # birth_time == T 且 label ∈ {0, 1}
        active_indices_labeled = newcomers_at_T[is_labeled_global[newcomers_at_T]]

        if len(active_indices_labeled) == 0:
            continue  # 此時間步無已標籤節點，跳過樹的生長

        obj_wrapper.update_graph_context(
            L_tilde_T, d_bar_T, lambda_t, active_indices_labeled
        )

        # [Phase 10.5] 增量提升樹核心生長
        X_batch = X_global[active_indices_labeled]
        y_batch = y_global[active_indices_labeled].astype(float)

        dtrain_batch = xgb.DMatrix(X_batch, label=y_batch)

        bst_model = xgb.train(
            params          = xgb_params,
            dtrain          = dtrain_batch,
            num_boost_round = 1,
            obj             = obj_wrapper,
            xgb_model       = bst_model
        )

        # [Phase 10.6] 全域 EMA 快取原地防漏更新
        f_all_new = bst_model.predict(d_global, output_margin=True)
        cache_manager.update_cache_inplace(
            f_all_new     = f_all_new,
            current_round = bst_model.num_boosted_rounds() - 1
        )

        current_id = id(cache_manager.get_global_state())
        assert f_global_initial_id == current_id, (
            f"致命錯誤：時間步 T={T} 偵測到 f_global Python 物件被替換！\n"
            f"  初始 id: {f_global_initial_id} | 當前 id: {current_id}"
        )

        if T % 50 == 0 or T == train_end:
            print(f"   [Time T={T:03d}] 全域快取原地更新成功 | "
                  f"物件 id: {current_id} | 位址恆定性: OK")

    print("-" * 60)
    print(f"-> [Summary] 訓練區間時序推進完畢！")
    print(f"-> [Summary] 累計成功繼承節點數: {total_inherited}")
    print(f"-> [Summary] 累計孤立節點數 (無前輩可繼承): {total_isolated}")
    print("-> [Audit] 全域快取 C-Contiguous 記憶體連續性檢查：",
          "通過" if cache_manager.get_global_state().flags.c_contiguous else "失敗")

    if bst_model is None:
        print("\n!! 警告：訓練迴圈未生長任何樹（所有時間步均無已標籤節點）。")
        print("   請確認 node_birth_times 與 temporal_splits 設定是否正確。")

    return bst_model


# ══════════════════════════════════════════════════════════════════════════════
# Phase 11.2：嚴謹 OOT 推論評估
# ══════════════════════════════════════════════════════════════════════════════

def stage_11_2_evaluation(
        config:           dict,
        bst_model:        xgb.Booster,
        X_global:         np.ndarray,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray) -> None:
    """
    [Phase 11.2] 嚴謹 OOT (Out-of-Time) 推論與全方位指標評估。

    核心修正
    --------
    [FIX-2] 使用 node_birth_times（由 edge_timestamp 推算）做時序切分，
            而非 dgraphfinv2_node_timestamp.npy 的無效值。
            預期 Val ~157,029 節點、Test ~158,198 節點。

    [FIX-3] HardwareProfiler 使用 start() / stop() 手動控制，
            不再使用 with 後又呼叫 stop() 導致雙重停止。

    [FIX-5] 新增推論前稽核：列印 Val/Test 的詐騙節點數，確保評估有意義。

    時序定義對應表
    --------------
    Train : warmup_end < birth_time <= train_end  (395)
    Val   : train_end  < birth_time <= val_end    (511)
    Test  : val_end    < birth_time <= test_end   (821)
    """
    print("\n" + "=" * 70)
    print("[Phase 11.2] 異質性感知模型推論與嚴謹 OOT 評估 (OOT Evaluation)")
    print("=" * 70)

    if bst_model is None:
        print("!! 跳過評估：訓練階段未產出有效模型（bst_model is None）。")
        return

    train_end = config['temporal_splits']['train_end']
    val_end   = config['temporal_splits']['val_end']
    test_end  = config['temporal_splits']['test_end']

    # ─── 嚴謹時序切分與已標籤節點過濾 ──────────────────────────────────────
    # 只評估已知標籤 (0 or 1) 的節點，過濾掉 DGraph-Fin 中大量的 unlabeled 節點
    is_labeled = np.isin(y_global, [0, 1])

    val_mask  = is_labeled & (node_birth_times > train_end) & (node_birth_times <= val_end)
    test_mask = is_labeled & (node_birth_times > val_end)   & (node_birth_times <= test_end)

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

    # ─── [FIX-5] 防呆：若詐騙節點為 0，AUCPR 必然為 0，提前警告 ─────────────
    if np.sum(y_val_true == 1) == 0:
        print("\n!! [警告] 驗證集中詐騙節點數為 0！AUCPR 將輸出 0，請確認切分設定。")
    if np.sum(y_test_true == 1) == 0:
        print("\n!! [警告] 測試集中詐騙節點數為 0！AUCPR 將輸出 0，請確認切分設定。")
    if len(val_indices) == 0 or len(test_indices) == 0:
        print("\n!! [錯誤] Val 或 Test 節點數為 0，無法評估。請確認 node_birth_times 計算是否正確。")
        return

    # ─── 建構推論 DMatrix ────────────────────────────────────────────────────
    d_val  = xgb.DMatrix(X_global[val_indices])
    d_test = xgb.DMatrix(X_global[test_indices])

    # ─── [FIX-3] 硬體探針：手動控制 start / stop，不使用 with ─────────────────
    print("\n-> [Inference] 啟動硬體探針，執行 O(1) 無圖拓樸純表格推論...")
    profiler = HardwareProfiler()
    profiler.start()

    # output_margin=True 取得原始 Logits，與訓練時設定一致
    val_logits  = bst_model.predict(d_val,  output_margin=True)
    test_logits = bst_model.predict(d_test, output_margin=True)

    metrics_hw = profiler.stop()

    # ─── Logits → Probabilities (Sigmoid + clip 防護) ─────────────────────────
    val_prob  = 1.0 / (1.0 + np.exp(-np.clip(val_logits,  -15.0, 15.0)))
    test_prob = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -15.0, 15.0)))

    # ─── 指標計算 ────────────────────────────────────────────────────────────
    evaluator = MetricsEvaluator(top_k_ratios=[0.01, 0.05])
    val_metrics  = evaluator.compute_comprehensive_metrics(y_val_true,  val_prob)
    test_metrics = evaluator.compute_comprehensive_metrics(y_test_true, test_prob)

    # ─── 輸出報告 ─────────────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print(" # 效能評估報告 (Performance Report)")
    print("-" * 60)
    print(f"【Validation Set】  (n={len(val_indices):,}, fraud={int(np.sum(y_val_true==1)):,})")
    for k, v in val_metrics.items():
        print(f"  * {k:<14}: {v:.4f}")

    print(f"\n【Test Set】  (n={len(test_indices):,}, fraud={int(np.sum(y_test_true==1)):,})")
    for k, v in test_metrics.items():
        print(f"  * {k:<14}: {v:.4f}")

    print("\n" + "-" * 60)
    print(" # 硬體資源吃載報告 (Hardware Profiling)")
    print("-" * 60)
    for k, v in metrics_hw.items():
        print(f"  * {k:<18}: {v:.2f} MB")

    print("\n=> [Conclusion] 推論期完全脫離圖結構，O(1) 純表格推論達成！")


# ══════════════════════════════════════════════════════════════════════════════
# 主程式入口
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    yaml_config = load_config("configs/dgraph_fin.yaml")

    # Phase 10.1：全域靜態記憶體預載（含 node_birth_times 推算）
    X_global, y_global, cache_manager, edges_df, node_birth_times = \
        stage_10_1_global_static_memory_preloading(yaml_config)

    # Phase 10.2：PIT 時序滑動視窗與冷啟動繼承
    trained_model = stage_10_2_pit_sliding_window_and_cold_start(
        yaml_config, X_global, y_global, cache_manager, edges_df, node_birth_times
    )

    # Phase 11.2：模型推論與 OOT 嚴謹評估
    stage_11_2_evaluation(
        yaml_config, trained_model, X_global, y_global, node_birth_times
    )
