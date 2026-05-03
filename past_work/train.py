# 檔案位置： ./train.py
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
#   修正 [BUG-1]：TemporalGraphSlicer 不存在，正確名稱為 ZeroCopyPITSlicer
#   TopologicalGatingFunction 使用 DSL4 的版本（讀取 regularization_gating 設定）
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL4_pit_csr import (
    TemporalCOOBuilder,
    ZeroCopyPITSlicer,           # BUG-1 修正：原本寫成 TemporalGraphSlicer
    DynamicCSRConstructor,
    TopologicalGatingFunction,   # 使用 DSL4 正式版，讀 burn_in_min_edges=500000
)

# ─────────────────────────────────────────────────────────────────────────────
# DSL5：符號賦權管線（各子引擎）
#   修正 [BUG-2]：SignedWeightAssigner 從未定義於 DSL5；
#                 DSL5 僅含各子類別，需逐一匯入並在管線封裝器中串接。
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL5_signed_graph import (
    PITFeatureAligner,              # 5.1 特徵對齊
    UnsupervisedSignInitializer,    # 5.2 餘弦相似度基礎符號
    DomainKnowledgeOverwriter,      # 5.3 同質業務規則強制覆寫
    MultiDimensionalHeteroOverwriter,  # 5.5 多維異質偽裝強制覆寫
    WeightTemperatureScaler,        # 5.6 溫度縮放校準
    DynamicCSRUpdater,              # 5.8 CSR 原地熱更新
)

# ─────────────────────────────────────────────────────────────────────────────
# DSL6：符號拉普拉斯生成管線（各子引擎）
#   修正 [BUG-3]：LaplacianNormalizer 從未定義於 DSL6；
#                 DSL6 僅含各子類別，需逐一匯入並在管線封裝器中串接。
# ─────────────────────────────────────────────────────────────────────────────
from utils.DSL6_signed_laplacian import (
    SignedMatrixValidator,          # 6.1 符號矩陣物理邊界校驗
    AbsoluteDegreeExtractor,        # 6.2 絕對度數 d_bar 萃取
    DiagonalMatrixBuilder,          # 6.3 對角矩陣 D_bar 建構
    SignedLaplacianGenerator,       # 6.4 L_bar = D_bar - W_final
    SymmetricNormalizer,            # 6.5 對稱正規化 L_tilde
    SpMVLayoutOptimizer,            # 6.6 SpMV 佈局優化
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


# ══════════════════════════════════════════════════════════════════════════════
# DSL5 管線封裝器（Sign Weight Assignment Pipeline）
#   將 DSL5 各子引擎串接成單一入口，供主訓練迴圈呼叫。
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
        """
        對輸入的 CSR 矩陣原地替換符號權重，回傳攜帶 Signed Weights 的 CSR 矩陣。

        前提：csr_mat.nnz == len(v_rows)（DGraph-Fin 無重複邊，此假設成立）。
        """
        # 5.1 特徵對齊：為每條邊提取兩端節點的特徵向量（Advanced Indexing，產生 Copy）
        X_src, X_dst, _ = self.feature_aligner.align_edge_features(X_global, v_rows, v_cols)

        # 5.2 無監督餘弦相似度基礎符號初始化
        W_base, _ = self.sign_initializer.compute_base_weights(X_src, X_dst)

        # 5.3 同質業務規則強制覆寫（相同關鍵特徵 → +1.0）
        W_homo, _ = self.homo_overwriter.apply_homophilic_rules(W_base, X_src, X_dst)

        # 5.5 多維異質偽裝強制覆寫（極端特徵落差 → -1.0）
        W_hetero, _ = self.hetero_overwriter.apply_heterophilic_rules(W_homo, X_src, X_dst)

        # 5.6 溫度縮放校準（tanh 壓縮 + 保護專家絕對權重）
        W_final, _ = self.temp_scaler.calibrate_weights(W_hetero)

        # 5.8 O(1) CSR 原地熱更新（直接替換 .data 指標）
        signed_csr, _ = self.csr_updater.update_inplace(csr_mat, W_final)
        return signed_csr


# ══════════════════════════════════════════════════════════════════════════════
# DSL6 管線封裝器（Signed Laplacian Pipeline）
#   將 DSL6 各子引擎串接成單一入口，供主訓練迴圈呼叫。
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

    def build(self, signed_csr: sp.csr_matrix) -> sp.csr_matrix:
        """
        從已賦予 Signed Weights 的 CSR 矩陣，生成完整優化的對稱正規化拉普拉斯矩陣。
        回傳：(L_tilde, d_bar)
        """
        # 6.1 物理邊界校驗（NaN/Inf/越界斷言）
        self.matrix_validator.validate_and_extract(signed_csr)

        # 6.2 絕對度數向量 d_bar（解決正負權重相消盲點，並處理孤立節點 epsilon 防護）
        d_bar, _ = self.degree_extractor.compute_absolute_degree(signed_csr)

        # 6.3 稀疏對角矩陣 D_bar
        D_bar_mat, _ = self.diag_builder.build_sparse_diagonal(d_bar)

        # 6.4 未正規化符號拉普拉斯：L_bar = D_bar - W_final
        L_bar_mat, _ = self.laplacian_gen.compute_laplacian(D_bar_mat, signed_csr)

        # 6.5 對稱正規化：L_tilde = D_bar^{-1/2} L_bar D_bar^{-1/2}（偽反矩陣防爆破）
        L_tilde_mat, _ = self.sym_normalizer.normalize(L_bar_mat, d_bar)

        # 6.6 SpMV 佈局優化（邊界裁剪 + 剔除結構零 + 索引排序）
        L_tilde_mat, _ = self.spmv_optimizer.optimize(L_tilde_mat)

        return L_tilde_mat, d_bar


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.1：全域靜態記憶體預載與唯讀視圖綁定
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_1_global_static_memory_preloading(config: dict):
    """
    [Phase 10.1] 全域靜態記憶體預載與唯讀視圖綁定。

    修正 [BUG-4]：原版僅回傳 (X_global, y_global, cache_manager)，
    未載入邊界資料與節點時間戳記，導致 Phase 10.2 無法初始化 DSL4 管線。
    現在一併載入並回傳：edges_df（已按 timestamp 排序）與 node_times。
    """
    print("\n" + "=" * 70)
    print("[Phase 10.1] 全域靜態記憶體預載與唯讀視圖綁定 (Global Memory & View Binding)")
    print("=" * 70)

    npz_path    = config.get('dataset', {}).get('raw_data_path', 'data/raw/dgraphfin.npz')
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)

    print(f"-> [Memory] 正在從 {npz_path} 讀取原始圖特徵、標籤與邊界資料...")
    start_time = time.perf_counter()

    try:
        with np.load(npz_path) as data:
            X_raw          = data['x']
            y_raw          = data['y']
            edge_index_raw = data['edge_index']   # 標準 DGraph-Fin 格式：(2, E) 或 (E, 2)
    except Exception as e:
        print(f"!! 載入失敗：{e}。請確認資料路徑是否正確。")
        sys.exit(1)

    print(f"-> [Memory] 資料載入完成！耗時: {time.perf_counter() - start_time:.4f} 秒")
    print(f"-> [Memory] X_raw 全域特徵矩陣 形狀: {X_raw.shape}, 型別: {X_raw.dtype}")
    print(f"-> [Memory] y_raw 全域標籤向量 形狀: {y_raw.shape}, 型別: {y_raw.dtype}")
    print(f"-> [Memory] edge_index_raw 形狀: {edge_index_raw.shape}")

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
        print("-> [Security] 稽核通過！X_global 與 y_global 寫入鎖定成功。"
              "任何後續模組的誤操作將引發 ValueError。")
    else:
        print("!! 致命錯誤：唯讀防護失效，記憶體可能被污染 !!")
        sys.exit(1)

    # ─── 邊界陣列方向正規化 (統一轉為 source / target 兩列) ─────────────────
    print("\n-> [Edges] 正規化邊界陣列方向...")
    if edge_index_raw.shape[0] == 2:
        # 標準 PyG 格式：(2, E)
        src_arr = edge_index_raw[0].astype(np.int32)
        dst_arr = edge_index_raw[1].astype(np.int32)
    elif edge_index_raw.shape[1] == 2:
        # 轉置格式：(E, 2)
        src_arr = edge_index_raw[:, 0].astype(np.int32)
        dst_arr = edge_index_raw[:, 1].astype(np.int32)
    else:
        print(f"!! 無法識別 edge_index 的形狀：{edge_index_raw.shape}，程式終止。")
        sys.exit(1)

    # ─── 邊界時間戳記載入 ────────────────────────────────────────────────────
    edge_ts_path = "data/raw/dgraphfinv2_edge_timestamp.npy"
    node_ts_path = "data/raw/dgraphfinv2_node_timestamp.npy"

    print(f"-> [Edges] 載入邊界時間戳記：{edge_ts_path}")
    try:
        edge_timestamps = np.load(edge_ts_path).astype(np.int32)
    except FileNotFoundError:
        print("!! 警告：找不到邊界時間戳記，系統以均勻分佈產生模擬資料以維持管線推進 !!")
        train_end = config['temporal_splits']['train_end']
        np.random.seed(42)
        edge_timestamps = np.sort(
            np.random.randint(0, train_end + 1, size=len(src_arr))
        ).astype(np.int32)

    # ─── 節點時間戳記載入 ────────────────────────────────────────────────────
    print(f"-> [Nodes] 載入節點時間戳記：{node_ts_path}")
    try:
        node_times = np.load(node_ts_path).astype(np.int32)
    except FileNotFoundError:
        print("!! 警告：找不到節點時間戳記，系統以均勻分佈產生模擬資料以維持管線推進 !!")
        train_end = config['temporal_splits']['train_end']
        np.random.seed(42)
        node_times = np.random.randint(0, train_end + 50, size=X_global.shape[0]).astype(np.int32)

    # ─── 建構時序排序邊界 DataFrame ─────────────────────────────────────────
    # 關鍵：ZeroCopyPITSlicer 的斷言要求 times 陣列嚴格單調非遞減，
    # 必須在此排序，不可依賴 TemporalCOOBuilder 內部（它不做排序）。
    print("-> [Edges] 建構時序排序邊界 DataFrame（ZeroCopyPITSlicer 前置需求）...")
    edges_df = pd.DataFrame({
        'source':    src_arr,
        'target':    dst_arr,
        'timestamp': edge_timestamps,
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

    return X_global, y_global, cache_manager, edges_df, node_times


# ══════════════════════════════════════════════════════════════════════════════
# Phase 10.2：PIT 時序滑動視窗與冷啟動狀態繼承
# ══════════════════════════════════════════════════════════════════════════════

def stage_10_2_pit_sliding_window_and_cold_start(
        config:        dict,
        X_global:      np.ndarray,
        y_global:      np.ndarray,
        cache_manager: EMAGlobalPredictionCacheManager,
        edges_df:      pd.DataFrame,
        node_times:    np.ndarray) -> None:
    """
    [Phase 10.2] PIT 時序滑動視窗與冷啟動狀態繼承。

    修正 [BUG-5]：原版函式命名為 run_core_training_pipeline，
                  而 __main__ 呼叫 stage_10_2_pit_sliding_window_and_cold_start，
                  造成 NameError。現統一命名並修正。

    修正 [BUG-6]：原版在迴圈內建立 dummy 隨機稀疏矩陣取代真實圖譜，
                  完全未呼叫 DSL4 / DSL5 / DSL6。現已正確串接完整管線：
                    DSL4（COO → ZeroCopyPITSlicer → CSR + 閘門）
                  → DSL5（SignedWeightPipeline：特徵對齊 → 符號賦權 → CSR 原地更新）
                  → DSL6（LaplacianPipeline：L_bar → 對稱正規化 → SpMV 優化）
                  → DSL8（ColdStartStateInheritor：冷啟動鄰居平均繼承）

    Phase 10.6 修復清單
    ──────────────────────────────────────────────────────────────────────────
    [BUG-TRAIN-1] update_cache_inplace 在 DSL8 中呼叫了不存在的
                  _calculate_ema_alpha（已於 DSL8 修復）。此處無需改動呼叫介面，
                  只需確認傳入參數正確。

    [BUG-TRAIN-2] 記憶體位址斷言方式不一致：
                  原版 train.py 使用 __array_interface__['data'][0] 取得底層 C 指標，
                  而 DSL8 內部使用 id(self.f_global) 追蹤 Python 物件識別碼。
                  兩者語意不同：
                    • id()                  → Python 物件層級識別碼 (PyObject*)
                    • __array_interface__   → NumPy 底層資料緩衝區 C 指標
                  對於同一個 np.ndarray 物件，兩者應同時恆定；但以 id() 為主線更
                  符合 DSL8 的斷言框架，且 update_cache_inplace 已在內部執行後測斷言，
                  因此 train.py 的外層斷言改用 id() 以達一致性。

    [BUG-TRAIN-3] 在 update_cache_inplace 被呼叫之前，已透過 bst_model.predict(dtrain_batch)
                  取得 new_logits 但未使用（多一次推論浪費）。
                  修正：移除冗餘的 new_logits = bst_model.predict(dtrain_batch, ...) 呼叫，
                  直接進入全域推論路徑。
    ──────────────────────────────────────────────────────────────────────────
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
    # edges_df 在 stage_10_1 已按 timestamp 排序，raw_times 保證單調非遞減
    raw_rows, raw_cols, raw_weights, raw_times = coo_builder.build_from_dataframe(
        edges_df, "full"
    )

    print("-> [DSL4.2] ZeroCopyPITSlicer：建立 O(log E) 切片引擎...")
    slicer = ZeroCopyPITSlicer(config, raw_rows, raw_cols, raw_weights, raw_times)

    print("-> [DSL4.3] DynamicCSRConstructor：初始化 CSR 建構器...")
    csr_builder = DynamicCSRConstructor(config)

    print("-> [DSL4.4] TopologicalGatingFunction：初始化拓樸預熱期閘門...")
    gating_fn = TopologicalGatingFunction(config)

    # ─── DSL5 & DSL6 管線封裝器 ─────────────────────────────────────────────
    print("-> [DSL5]   SignedWeightPipeline：初始化符號賦權管線...")
    sign_pipeline = SignedWeightPipeline(config)

    print("-> [DSL6]   LaplacianPipeline：初始化符號拉普拉斯管線...")
    laplacian_pipeline = LaplacianPipeline(config)

    # ─── DSL8：冷啟動繼承引擎 ────────────────────────────────────────────────
    inheritor = ColdStartStateInheritor(cache_manager)

    print(f"\n-> [PIT Engine] 啟動時間巨輪，迭代區間: T={warmup_end + 1} 到 T={train_end}")

    total_inherited = 0
    total_isolated  = 0

    # [Phase 10.4] 初始化引擎與閉包 Wrapper
    focal_engine = FocalLossEngine(config)
    topo_engine  = SpMVTopologicalEngine(config)
    obj_wrapper  = DynamicPITObjectiveWrapper(config, cache_manager, focal_engine, topo_engine)
    print("\n[Phase 10.4] 目標函數閉包更新與嚴格梯度遮罩 (Closure Update & Masking)")

    # [Phase 10.5 前置準備] 增量學習模型參數初始化
    xgb_params = {
        'tree_method':                'hist',
        'max_depth':                  config.get('model', {}).get('max_depth', 4),
        'learning_rate':              config.get('model', {}).get('learning_rate', 0.1),
        'disable_default_eval_metric': 1,
        'verbosity':                  0,
    }
    bst_model = None   # 跨時間步的 Booster 實體 (Prev_Model)
    print("\n[Phase 10.5] 啟動增量提升樹核心生長與 EMA 狀態非同步回寫")

    # [Phase 10.6 前置準備]
    # 預配置全域推論 DMatrix：在迴圈外建立，避免每個時間步重複配置 ~14MB 記憶體。
    # ──────────────────────────────────────────────────────────────────────────
    # 【修復 BUG-TRAIN-2 前置】在 d_global 建立後立即記錄 f_global 的 Python 物件 id，
    # 以此作為整個訓練過程中記憶體恆定性斷言的基準。
    # ──────────────────────────────────────────────────────────────────────────
    print("-> [Memory] 建立全域推論 DMatrix 緩存...")
    d_global = xgb.DMatrix(X_global)

    # 記錄 f_global Python 物件識別碼（在 initialize_window_cache 後就已固定）
    # 此 id 與 DSL8 內部的 _initial_id 語意完全一致
    f_global_initial_id = id(cache_manager.get_global_state())

    # ────────────────────────────────────────────────────────────────────────
    # 核心時序迴圈（The Sliding Window）
    # ────────────────────────────────────────────────────────────────────────
    for T in range(warmup_end + 1, train_end + 1):

        # (a) 查找 T 時刻剛誕生的菜鳥節點
        newcomers_at_T = np.where(node_times == T)[0]
        if len(newcomers_at_T) == 0:
            continue   # 無新節點，跳過本時間步

        # (b) DSL4.2：O(log E) 零拷貝切片 → 取得截至 T 時刻的 COO 視圖
        v_rows, v_cols, v_weights, _ = slicer.get_snapshot_at_T(T)

        if len(v_rows) == 0:
            # 圖譜在 T 時刻仍完全為空（早期預熱期），以先驗 Logit 直接填充新節點
            f_global = cache_manager.get_global_state()
            f_global[newcomers_at_T] = cache_manager.initial_logit
            total_isolated += len(newcomers_at_T)
            continue

        # (c) DSL4.3：動態 CSR 重構（含 sum_duplicates 去重）
        csr_mat, build_ms = csr_builder.build_csr(v_rows, v_cols, v_weights)

        # (d) DSL4.4：拓樸預熱期閘門評估
        lambda_t, gating_metrics = gating_fn.evaluate_lambda(csr_mat, T)

        # (e) DSL5：符號賦權管線
        signed_csr = sign_pipeline.assign(csr_mat, X_global, v_rows, v_cols)

        # (f) DSL6：符號拉普拉斯生成管線
        L_tilde_T, d_bar_T = laplacian_pipeline.build(signed_csr)

        # (g) DSL8.6：冷啟動狀態繼承
        active_nodes_prev    = np.where(node_times <= T - 1)[0]
        active_nodes_current = np.where(node_times <= T)[0]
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

        # [Phase 10.4] 核心動作：更新閉包環境
        active_indices_mock = np.where(node_times == T)[0]

        if len(active_indices_mock) == 0:
            continue   # 邊界安全護欄：若此時間步無訓練節點，跳過後續所有步驟

        # 1. 將當下的圖譜環境注入閉包
        obj_wrapper.update_graph_context(
            L_tilde_T, d_bar_T, lambda_t, active_indices_mock
        )

        # [Phase 10.5] 增量提升樹核心生長 (Incremental Boosting)
        X_batch = X_global[active_indices_mock]
        y_batch = y_global[active_indices_mock]

        dtrain_batch = xgb.DMatrix(X_batch, label=y_batch.astype(float))

        bst_model = xgb.train(
            params          = xgb_params,
            dtrain          = dtrain_batch,
            num_boost_round = 1,           # 流式訓練：每個時間步僅生長 1 棵樹
            obj             = obj_wrapper,  # 注入帶有全域拓樸梯度的閉包
            xgb_model       = bst_model    # 延續 T-1 的模型結構
        )

        # [Phase 10.6] 全域 EMA 快取原地防漏更新 (Global EMA In-place Guard)
        # ──────────────────────────────────────────────────────────────────────
        # 工程設計原則：
        #   (1) 使用全域 DMatrix d_global（迴圈外預配置），避免每步重複申請記憶體。
        #   (2) output_margin=True 確保取得原始 Logits，不經過 sigmoid 轉換。
        #   (3) update_cache_inplace 在 DSL8 內部已執行三步原地 EMA 與前後測斷言；
        #       此處的外層斷言為「管線層」的二次防線，採用 id() 語意與 DSL8 保持一致。
        #
        # 【修復 BUG-TRAIN-3】移除冗餘的 new_logits = bst_model.predict(dtrain_batch, ...)
        #   該呼叫對 dtrain_batch（局部批次）進行推論，結果從未被使用，卻佔用
        #   額外的 CPU 週期。直接進入全域推論路徑即可。
        # ──────────────────────────────────────────────────────────────────────

        # Step 1：全域推論（對 370 萬節點執行，由 XGBoost C++ 引擎驅動）
        f_all_new = bst_model.predict(d_global, output_margin=True)

        # Step 2：原地 EMA 融合（DSL8 內部執行三步零拷貝更新 + 前後測斷言）
        cache_manager.update_cache_inplace(
            f_all_new     = f_all_new,
            current_round = bst_model.num_boosted_rounds() - 1
        )

        # Step 3：外層管線層記憶體恆定性斷言
        # 【修復 BUG-TRAIN-2】改用 id() 取代 __array_interface__['data'][0]，
        #   確保與 DSL8 內部的 _initial_id 斷言語意一致（Python 物件識別碼）。
        current_id = id(cache_manager.get_global_state())
        assert f_global_initial_id == current_id, (
            f"致命錯誤：時間步 T={T} 偵測到 f_global Python 物件被替換！\n"
            f"  初始 id: {f_global_initial_id} | 當前 id: {current_id}\n"
            f"  這意味著 update_cache_inplace 在某處執行了深拷貝，觸發 GC 風暴風險。"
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
    
    return bst_model # [新增] 回傳訓練好的 XGBoost 模型實體

# Phase 11.2：異質性感知基準與嚴謹 OOT 推論評估
def stage_11_2_evaluation(
        config:     dict,
        bst_model:  xgb.Booster,
        X_global:   np.ndarray,
        y_global:   np.ndarray,
        node_times: np.ndarray) -> None:
    """
    [Phase 11.2] 嚴謹 OOT (Out-of-Time) 推論與全方位指標評估。
    
    工程重點：
    1. 實體互斥性：絕對隔離 Train / Val / Test，不依賴官方 Mask，改依賴物理時間戳記。
    2. 無標籤過濾：DGraph-Fin 存在大量未標註節點，必須排除在評估指標外。
    3. O(1) 推論實證：展現 DSLR-GBoost 在推論期完全脫離圖拓樸依賴的極速優勢。
    """
    print("\n" + "=" * 70)
    print("[Phase 11.2] 異質性感知模型推論與嚴謹 OOT 評估 (OOT Evaluation)")
    print("=" * 70)

    # 1. 讀取時間邊界
    train_end = config['temporal_splits']['train_end']
    val_end   = config['temporal_splits']['val_end']
    test_end  = config['temporal_splits']['test_end']

    # 2. 嚴謹時序切分與標籤過濾 (只評估已知標籤的節點：0 或 1)
    is_labeled = np.isin(y_global, [0, 1])
    
    val_mask   = is_labeled & (node_times > train_end) & (node_times <= val_end)
    test_mask  = is_labeled & (node_times > val_end) & (node_times <= test_end)
    
    val_indices  = np.where(val_mask)[0]
    test_indices = np.where(test_mask)[0]
    
    print(f"-> [Data Prep] 驗證集 (Validation) 節點數: {len(val_indices):,}")
    print(f"-> [Data Prep] 測試集 (Test) 節點數: {len(test_indices):,}")

    # 將資料轉為 DMatrix
    d_val  = xgb.DMatrix(X_global[val_indices])
    d_test = xgb.DMatrix(X_global[test_indices])
    
    y_val_true  = y_global[val_indices]
    y_test_true = y_global[test_indices]

    # 3. 啟動硬體探針與推論
    print("\n-> [Inference] 啟動硬體探針，執行 O(1) 無圖拓樸純表格推論...")
    profiler = HardwareProfiler()
    
    with profiler:
        # output_margin=True 取得原始 Logits，這與我們訓練時的設定一致
        val_logits  = bst_model.predict(d_val, output_margin=True)
        test_logits = bst_model.predict(d_test, output_margin=True)
        
    metrics_hw = profiler.stop()
    
    # 4. 數學空間轉換：Logits -> Probabilities (Sigmoid)
    # 加入 clip 防護，避免數值溢位
    val_prob  = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -15, 15)))
    test_prob = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -15, 15)))

    # 5. 指標計算
    evaluator = MetricsEvaluator(top_k_ratios=[0.01, 0.05])
    val_metrics  = evaluator.compute_comprehensive_metrics(y_val_true, val_prob)
    test_metrics = evaluator.compute_comprehensive_metrics(y_test_true, test_prob)

    # 6. 輸出報告
    print("\n" + "-" * 60)
    print(" # 效能評估報告 (Performance Report)")
    print("-" * 60)
    print(f"【Validation Set】")
    for k, v in val_metrics.items():
        print(f"  * {k:<12}: {v:.4f}")
        
    print(f"\n【Test Set】")
    for k, v in test_metrics.items():
        print(f"  * {k:<12}: {v:.4f}")
        
    print("\n" + "-" * 60)
    print(" # 硬體資源吃載報告 (Hardware Profiling)")
    print("-" * 60)
    for k, v in metrics_hw.items():
        print(f"  * {k:<16}: {v:.2f} MB")
    
    print("\n=> [Conclusion] 我們的模型在推論期成功解耦圖結構，達成極速推論！")

# ══════════════════════════════════════════════════════════════════════════════
# 主程式入口
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    yaml_config = load_config("configs/dgraph_fin.yaml")

    # Phase 10.1：全域靜態記憶體預載
    X_global, y_global, cache_manager, edges_df, node_times = \
        stage_10_1_global_static_memory_preloading(yaml_config)

    # Phase 10.2：PIT 時序滑動視窗與冷啟動繼承 (記得接住 bst_model)
    trained_model = stage_10_2_pit_sliding_window_and_cold_start(
        yaml_config, X_global, y_global, cache_manager, edges_df, node_times
    )
    
    # Phase 11.2：模型推論與 OOT 嚴謹評估
    stage_11_2_evaluation(
        yaml_config, trained_model, X_global, y_global, node_times
    )