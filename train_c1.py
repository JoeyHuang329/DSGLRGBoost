# 檔案位置：./train_c1.py  (專案根目錄)
#
# ════════════════════════════════════════════════════════════════════════════════
# C1：動態符號鄰接矩陣 + 純 XGBoost
# Checkpoint 1: Dynamic Signed Adjacency Matrix ← Pure Tabular XGBoost
# ════════════════════════════════════════════════════════════════════════════════
#
# 研究定位（消融對照序列）
# ─────────────────────────────────────────────────────────────────
#  Baseline A (tabular_xgboost.py)
#    └─ 17 維孤立特徵 + binary:logistic
#  → C1 [本檔案]
#    └─ 17 維孤立特徵
#       + 動態符號鄰接矩陣衍生的圖結構特徵（度數統計 + 鄰居加權均值）
#       + binary:logistic（目標函數暫不替換，等待 C2 以後引入 Laplacian 正則化）
#  → C2（下一步）
#    └─ C1 的全部特徵 + 客製化 Focal Loss 目標函數
#  → C3 ...（後續 checkpoint 繼續疊加）
#
# 本檔案新增的核心模組（對應論文 §3.2）
# ─────────────────────────────────────────────────────────────────
#  §3.2.1  邊緣屬性感知連續權重映射
#          - PITFeatureAligner        → 對齊快照邊界的來源/目標特徵
#          - UnsupervisedSignInitializer → cosine similarity → W_base ∈ [-1,1]
#          - WeightTemperatureScaler  → tanh(W/τ) 溫度校準
#
#  §3.2.2  業務領域驅動符號賦值
#          - FeatureDivergenceProfiler → 自動找出 Top-K 鑑別特徵
#          - DomainKnowledgeOverwriter → 同質共犯邊強制 +1
#          - HeterophilicOverwriter    → 異質偽裝邊強制 -1
#          - SignedGraphAuditor        → 全域體檢 + 論文級統計
#
#  §3.2.3  高效稀疏矩陣管線與 CSR 記憶體壓縮
#          - COO 快速建構 → CSR 轉換 → DynamicCSRUpdater O(1) 熱更新
#          - 衍生特徵：per-node signed degree / weighted neighbor mean
#            （將符號圖資訊蒸餾回節點級別，接回 XGBoost 的表格特徵）
#
# 工程設計原則
# ─────────────────────────────────────────────────────────────────
#  1. OOT 切分邏輯與 tabular_xgboost.py 完全對齊（可直接數字比較）
#  2. PIT（Point-In-Time）嚴格遵守：建圖快照只使用 t < birth_time_of_node 的邊
#  3. 新增特徵向量維度：17 (原始) + 7 (符號圖衍生) = 24 維
#  4. 客製化目標函數暫不引入，確保本階段增益完全歸因於「圖結構特徵」
#  5. 所有稀疏矩陣操作採用 CSR + float32 以控制記憶體
#
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import scipy.sparse as sp
import xgboost as xgb
import yaml
import time
import os
import sys
from typing import Tuple, Dict, Any

# ─── 路徑保護：確保從根目錄或任何子目錄執行都能正確 import ───────────────────
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ─── DSL5 模組引入（全部從 utils/DSL5_signed_graph.py 取用）──────────────────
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

from utils.metrics import MetricsEvaluator, HardwareProfiler


# ══════════════════════════════════════════════════════════════════════════════
# §0  設定載入
# ══════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════════════════════
# §1  資料載入（與 tabular_xgboost.py 完全對齊）
# ══════════════════════════════════════════════════════════════════════════════

def _derive_node_birth_times(
        src_arr:         np.ndarray,
        dst_arr:         np.ndarray,
        edge_timestamps: np.ndarray,
        total_nodes:     int,
        warmup_placeholder: int = -1) -> np.ndarray:
    """
    從邊界時間戳推算每個節點的 birth time（首次出現在任意邊的時間戳）。
    邏輯與 tabular_xgboost.py 完全一致，保證切分可重現。
    """
    print(f"\n-> [Node Birth Time] 從 {len(edge_timestamps):,} 條邊推算節點 birth time...")
    t0 = time.perf_counter()

    node_birth_times = np.full(total_nodes, np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(node_birth_times, src_arr, edge_timestamps)
    np.minimum.at(node_birth_times, dst_arr, edge_timestamps)

    isolated_mask = (node_birth_times == np.iinfo(np.int32).max)
    node_birth_times[isolated_mask] = warmup_placeholder
    node_birth_times = node_birth_times.astype(np.int32)

    elapsed = (time.perf_counter() - t0) * 1000
    print(f"   * 耗時: {elapsed:.2f} ms")
    print(f"   * 孤立節點 (birth_time={warmup_placeholder}): {np.sum(isolated_mask):,}")
    print(f"   * 有效節點: {np.sum(~isolated_mask):,}")
    return node_birth_times


def load_raw_data(config: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                         np.ndarray, np.ndarray, np.ndarray]:
    """
    載入 dgraphfin.npz 並回傳：
        X_global, y_global, node_birth_times,
        src_arr, dst_arr, edge_timestamps
    edge_timestamps 在此步驟額外回傳，供後續 PIT 快照建構使用。
    """
    npz_path    = config['dataset']['raw_data_path']
    total_nodes = config['dataset']['total_nodes']
    warmup_end  = config['temporal_splits']['warmup_end']

    print(f"\n-> [Memory] 載入原始資料：{npz_path}")
    t0 = time.perf_counter()
    with np.load(npz_path) as data:
        X_raw          = data['x'].astype(np.float32)
        y_raw          = data['y']
        edge_index_raw = data['edge_index']
        edge_ts_raw    = data['edge_timestamp'].astype(np.int32)
    print(f"   * 耗時: {time.perf_counter() - t0:.2f} 秒")
    print(f"   * X 形狀: {X_raw.shape} | y 形狀: {y_raw.shape}")
    print(f"   * 邊數量: {edge_ts_raw.shape[0]:,}")

    if edge_index_raw.shape[0] == 2:
        src_arr = edge_index_raw[0].astype(np.int32)
        dst_arr = edge_index_raw[1].astype(np.int32)
    else:
        src_arr = edge_index_raw[:, 0].astype(np.int32)
        dst_arr = edge_index_raw[:, 1].astype(np.int32)

    node_birth_times = _derive_node_birth_times(
        src_arr, dst_arr, edge_ts_raw, total_nodes,
        warmup_placeholder=warmup_end
    )

    return X_raw, y_raw, node_birth_times, src_arr, dst_arr, edge_ts_raw


# ══════════════════════════════════════════════════════════════════════════════
# §2  OOT 切分（與 tabular_xgboost.py 完全對齊）
# ══════════════════════════════════════════════════════════════════════════════

def build_oot_splits(
        config:           dict,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Train / Val / Test 節點索引。切分定義與 tabular_xgboost.py 完全一致。
    """
    warmup_end = config['temporal_splits']['warmup_end']
    train_end  = config['temporal_splits']['train_end']
    val_end    = config['temporal_splits']['val_end']
    test_end   = config['temporal_splits']['test_end']

    is_labeled = np.isin(y_global, [0, 1])

    train_mask = is_labeled & (node_birth_times > warmup_end) & (node_birth_times <= train_end)
    val_mask   = is_labeled & (node_birth_times > train_end)  & (node_birth_times <= val_end)
    test_mask  = is_labeled & (node_birth_times > val_end)    & (node_birth_times <= test_end)

    return np.where(train_mask)[0], np.where(val_mask)[0], np.where(test_mask)[0]


def _print_split_summary(y_global, train_idx, val_idx, test_idx):
    def _fmt(name, idx):
        y = y_global[idx]
        n_fraud = int(np.sum(y == 1))
        ratio   = n_fraud / len(idx) * 100 if len(idx) > 0 else 0
        print(f"   * {name:<6}: {len(idx):>9,} 節點 | 詐騙: {n_fraud:>6,} ({ratio:.2f}%)")
    print("\n-> [Split Summary] OOT 切分結果（與 Baseline A 對齊）：")
    _fmt("Train", train_idx); _fmt("Val", val_idx); _fmt("Test", test_idx)


# ══════════════════════════════════════════════════════════════════════════════
# §3  §3.2.3  PIT 快照建構 + CSR 稀疏矩陣管線
#
# 設計邏輯
# ─────────────────────────────────────────────────────────────────
# 我們需要為「每個目標節點集合」建立一個符合 PIT 原則的快照：
#   - 只納入 edge_timestamp < cutoff 的邊（cutoff = 節點群的最早 birth_time）
#   - 使用 COO 快速建構，建好後轉換為 CSR 支援高速列切片
# 在本 C1 階段，我們建立三個快照：
#   - train_snapshot : cutoff = min(birth_time[train_idx])，用於產生訓練特徵
#   - val_snapshot   : cutoff = min(birth_time[val_idx])
#   - test_snapshot  : cutoff = min(birth_time[test_idx])
# ══════════════════════════════════════════════════════════════════════════════

def build_pit_snapshot_csr(
        src_arr:         np.ndarray,
        dst_arr:         np.ndarray,
        edge_timestamps: np.ndarray,
        cutoff_time:     int,
        total_nodes:     int,
        config:          dict,
        label:           str = ""
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """
    §3.2.3  COO 快速建構 → CSR 轉換。

    只保留 edge_timestamp < cutoff_time 的邊（嚴格 PIT），
    回傳：
        csr_mat  : (N, N) CSR 稀疏矩陣（初始權重 = 1.0）
        v_rows   : 快照中的來源節點索引（用於後續特徵對齊）
        v_cols   : 快照中的目標節點索引
    """
    t0 = time.perf_counter()
    cfg_mat = config.get('matrix_construction', {})
    idx_dtype = getattr(np, cfg_mat.get('dtype_index', 'int32'))
    wt_dtype  = getattr(np, cfg_mat.get('dtype_weight', 'float32'))
    default_w = float(cfg_mat.get('default_edge_weight', 1.0))

    # ── PIT 過濾 ──────────────────────────────────────────────────────────────
    pit_mask = edge_timestamps < cutoff_time
    v_rows   = src_arr[pit_mask].astype(idx_dtype)
    v_cols   = dst_arr[pit_mask].astype(idx_dtype)
    n_edges  = int(np.sum(pit_mask))

    if n_edges == 0:
        print(f"   !! [{label}] 快照邊數為 0（cutoff={cutoff_time}），回傳空矩陣")
        empty = sp.csr_matrix((total_nodes, total_nodes), dtype=wt_dtype)
        return empty, np.array([], dtype=idx_dtype), np.array([], dtype=idx_dtype)

    # ── COO 建構 ──────────────────────────────────────────────────────────────
    # 初始權重全為 default_edge_weight，後續由 DSL5 管線覆寫
    w_init = np.full(n_edges, default_w, dtype=wt_dtype)
    coo    = sp.coo_matrix(
        (w_init, (v_rows, v_cols)),
        shape=(total_nodes, total_nodes),
        dtype=wt_dtype
    )

    # ── COO → CSR（啟用 Row-wise Slicing 與 SpMV 最佳化）──────────────────────
    # sum_duplicates=False：保留重複邊，不加總（多重連線各自保有獨立語意）
    csr_mat = coo.tocsr()

    elapsed_ms = (time.perf_counter() - t0) * 1000
    mem_mb = (csr_mat.data.nbytes + csr_mat.indices.nbytes + csr_mat.indptr.nbytes) / 1024**2

    print(f"   * [{label}] 快照建構完成：{n_edges:,} 條邊 | "
          f"NNZ={csr_mat.nnz:,} | 記憶體: {mem_mb:.2f} MB | 耗時: {elapsed_ms:.2f} ms")

    return csr_mat, v_rows, v_cols


# ══════════════════════════════════════════════════════════════════════════════
# §4  §3.2.1 + §3.2.2  動態符號權重管線
#
# 執行順序（嚴格依論文設計）：
#   1. PITFeatureAligner         → 提取邊兩端節點特徵 (X_src, X_dst)
#   2. UnsupervisedSignInitializer → W_base = cosine_sim(X_src, X_dst) ∈ [-1,1]
#   3. DomainKnowledgeOverwriter → 同質規則：強制覆寫 +1
#   4. MultiDimensionalHeteroOverwriter    → 異質規則：強制覆寫 -1
#   5. WeightTemperatureScaler   → W_final = tanh(W/τ)，保護專家覆寫值
#   6. SignedGraphAuditor        → 全域統計體檢
#   7. DynamicCSRUpdater         → O(1) 注回 CSR 矩陣
# ══════════════════════════════════════════════════════════════════════════════

def run_signed_weight_pipeline(
        csr_mat:   sp.csr_matrix,
        v_rows:    np.ndarray,
        v_cols:    np.ndarray,
        X_global:  np.ndarray,
        config:    dict,
        label:     str = ""
) -> Tuple[sp.csr_matrix, Dict[str, Any]]:
    """
    執行完整的動態符號權重管線，回傳更新後的 CSR 矩陣與所有階段指標。
    若快照邊數為 0，直接回傳原始矩陣（不執行任何操作）。
    """
    if len(v_rows) == 0:
        print(f"   !! [{label}] 邊數為 0，跳過符號權重管線")
        return csr_mat, {}

    all_metrics: Dict[str, Any] = {}
    print(f"\n   --- [{label}] 動態符號權重管線啟動 (NNZ={len(v_rows):,}) ---")

    # Step 1：特徵對齊
    aligner = PITFeatureAligner(config)
    X_src, X_dst, m = aligner.align_edge_features(X_global, v_rows, v_cols)
    all_metrics['feature_aligner'] = m
    print(f"   [Step 1] FeatureAligner  | 耗時: {m['elapsed_ms']:.2f} ms | "
          f"記憶體: {m['total_mem_mb']:.2f} MB")

    # Step 2：無監督餘弦相似度初始化
    initializer = UnsupervisedSignInitializer(config)
    W_base, m = initializer.compute_base_weights(X_src, X_dst)
    all_metrics['sign_initializer'] = m
    print(f"   [Step 2] SignInit (cosine)| 耗時: {m['elapsed_ms']:.2f} ms | "
          f"正邊: {m['pos_ratio']:.2%} | 負邊: {m['neg_ratio']:.2%} | "
          f"均值: {m['mean_weight']:.4f}")

    # Step 3：同質共犯覆寫（業務規則 +1）
    homo_overwriter = DomainKnowledgeOverwriter(config)
    W_homo, m = homo_overwriter.apply_homophilic_rules(W_base, X_src, X_dst)
    all_metrics['homo_overwriter'] = m
    print(f"   [Step 3] HomoOverwrite   | 覆寫邊: {m['overwritten_edges']:,} "
          f"({m['overwrite_ratio']:.2%}) | 耗時: {m['elapsed_ms']:.2f} ms")

    # Step 4：異質偽裝覆寫（業務規則 -1）
    hetero_overwriter = MultiDimensionalHeteroOverwriter(config)
    W_hetero, m = hetero_overwriter.apply_heterophilic_rules(W_homo, X_src, X_dst)
    all_metrics['hetero_overwriter'] = m
    print(f"   [Step 4] HeteroOverwrite | 覆寫邊: {m['overwritten_edges']:,} "
          f"({m['overwrite_ratio']:.2%}) | 特徵維度: {m['features_scanned']} | "
          f"耗時: {m['elapsed_ms']:.2f} ms")

    # Step 5：溫度縮放（保護專家覆寫值不被 tanh 壓縮）
    scaler = WeightTemperatureScaler(config)
    W_final, m = scaler.calibrate_weights(W_hetero)
    all_metrics['temperature_scaler'] = m
    print(f"   [Step 5] TempScaler(τ={m['tau']}) | "
          f"專家保護: {m['expert_edges_preserved']:,} | "
          f"數學縮放: {m['math_edges_scaled']:,} | 耗時: {m['elapsed_ms']:.2f} ms")

    # Step 6：全域體檢（輸出論文級統計）
    auditor = SignedGraphAuditor(config)
    m = auditor.audit_final_weights(W_final)
    all_metrics['auditor'] = m
    dist = m['distribution']
    ei   = m['expert_intervention']
    stat = m['statistics']
    print(f"   [Step 6] GlobalAudit     | "
          f"正: {dist['positive']:,} | 負: {dist['negative']:,} | 零: {dist['zero']:,} | "
          f"專家干預率: {ei['intervention_ratio']:.2%} | "
          f"均值: {stat['mean']:.4f} | 能量: {stat['total_energy']:.2f}")

    # Step 7：O(1) 熱更新回 CSR
    updater = DynamicCSRUpdater(config)
    csr_mat, m = updater.update_inplace(csr_mat, W_final)
    all_metrics['csr_updater'] = m
    print(f"   [Step 7] CSRUpdater      | NNZ={m['updated_nnz']:,} | "
          f"Signed={m['is_signed_graph']} | 記憶體: {m['final_memory_mb']:.2f} MB | "
          f"耗時: {m['elapsed_ms']:.2f} ms")

    print(f"   --- [{label}] 管線完成 ---")
    return csr_mat, all_metrics


# ══════════════════════════════════════════════════════════════════════════════
# §5  圖結構特徵萃取：符號圖 → 節點級特徵向量
#
# 核心思路
# ─────────────────────────────────────────────────────────────────
# XGBoost 只接受表格（節點 × 特徵）輸入，無法直接吃 CSR 圖。
# 我們將符號圖的資訊「蒸餾」為 per-node 統計量，新增 7 個衍生特徵維度：
#
#  feat_idx  名稱                  語意
#  ────────  ────────────────────  ──────────────────────────────────────────
#   0        signed_in_degree      節點接收的正邊數 - 負邊數（吸引力 vs 排斥力）
#   1        signed_out_degree     節點發出的正邊數 - 負邊數
#   2        total_in_degree       入度（不分正負）
#   3        total_out_degree      出度（不分正負）
#   4        in_weight_sum         入邊符號權重之和（正代表整體被吸引，負代表整體被排斥）
#   5        out_weight_sum        出邊符號權重之和
#   6        in_neighbor_label_mean  若鄰居有 label，計算其詐騙比例（同質性強信號）
#
# 前 6 個特徵純粹由符號鄰接矩陣計算，無標籤洩漏風險。
# 特徵 6 只在 Train 快照中使用訓練集已知標籤，Val/Test 快照對應使用 Train 節點標籤。
# ══════════════════════════════════════════════════════════════════════════════

def extract_graph_features(
        csr_mat:        sp.csr_matrix,
        node_indices:   np.ndarray,
        y_global:       np.ndarray,
        train_label_mask: np.ndarray,
        total_nodes:    int,
        config:         dict,
        label:          str = ""
) -> np.ndarray:
    """
    從 CSR 符號鄰接矩陣萃取 7 維節點級圖結構特徵。

    參數
    ────
    csr_mat        : 已完成符號權重更新的 CSR 矩陣 (N×N)
    node_indices   : 目標節點索引（train/val/test 的節點集合）
    y_global       : 全局標籤陣列（用於計算鄰居詐騙比例）
    train_label_mask: 哪些節點的標籤可用於計算特徵 6（避免 data leakage）
    total_nodes    : 全局節點數 N
    label          : 識別字串（用於 log）

    回傳
    ────
    X_graph : (len(node_indices), 7) 的 float32 特徵矩陣
    """
    print(f"\n-> [Graph Feature] [{label}] 萃取 {len(node_indices):,} 節點的符號圖特徵...")
    t0 = time.perf_counter()

    n = len(node_indices)
    X_graph = np.zeros((n, 7), dtype=np.float32)

    # ── 轉置矩陣（供入邊計算用）────────────────────────────────────────────────
    # csr_mat          : A[i, j] → 節點 i 發出的邊
    # csr_mat_T        : A^T[j, i] = A[i, j] → 節點 j 接收的邊（以 j 為列索引）
    # 注意：CSR 的 .T 回傳 CSC，需轉回 CSR 才能高效列切片
    csr_T = csr_mat.T.tocsr()

    # ── 使用 BLAS-level SpMV 計算全局度數（避免逐節點迴圈）────────────────────
    # 全 1 向量，乘上去就是 row sum（無加權度數）
    ones = np.ones(total_nodes, dtype=np.float32)

    # 出度（row sum of A）：節點 i 有多少條出邊
    out_degree_all = np.array(csr_mat.dot(ones), dtype=np.float32)
    # 入度（row sum of A^T）：節點 j 有多少條入邊
    in_degree_all  = np.array(csr_T.dot(ones), dtype=np.float32)

    # 符號權重和（帶符號的 row sum）
    out_weight_sum_all = np.array(csr_mat.dot(ones), dtype=np.float32)
    in_weight_sum_all  = np.array(csr_T.dot(ones), dtype=np.float32)
    # 注意：上面 dot(ones) 已考慮符號（data 已是 signed weight），結果即符號加權度數

    # 符號度數：正邊數 - 負邊數（需要額外計算 binary 正/負遮罩）
    # 建立全 1 正遮罩矩陣（sign > 0 → 1, else → 0）
    csr_pos = csr_mat.copy(); csr_pos.data = (csr_pos.data > 0).astype(np.float32)
    csr_neg = csr_mat.copy(); csr_neg.data = (csr_neg.data < 0).astype(np.float32)
    csr_pos_T = csr_T.copy(); csr_pos_T.data = (csr_pos_T.data > 0).astype(np.float32)
    csr_neg_T = csr_T.copy(); csr_neg_T.data = (csr_neg_T.data < 0).astype(np.float32)

    out_pos_all = np.array(csr_pos.dot(ones), dtype=np.float32)
    out_neg_all = np.array(csr_neg.dot(ones), dtype=np.float32)
    in_pos_all  = np.array(csr_pos_T.dot(ones), dtype=np.float32)
    in_neg_all  = np.array(csr_neg_T.dot(ones), dtype=np.float32)

    signed_out_degree_all = out_pos_all - out_neg_all
    signed_in_degree_all  = in_pos_all  - in_neg_all

    # ── 提取目標節點的全局統計量（NumPy 向量化索引，O(|target|)）──────────────
    X_graph[:, 0] = signed_in_degree_all[node_indices]
    X_graph[:, 1] = signed_out_degree_all[node_indices]
    X_graph[:, 2] = in_degree_all[node_indices]
    X_graph[:, 3] = out_degree_all[node_indices]
    X_graph[:, 4] = in_weight_sum_all[node_indices]
    X_graph[:, 5] = out_weight_sum_all[node_indices]

    # ── 特徵 6：入邊鄰居詐騙比例（只使用 train_label_mask 中已知的標籤）────────
    # 建立「已知詐騙標籤向量」（未知 / 非訓練集節點設為 NaN → 計算時排除）
    y_known = np.where(train_label_mask, y_global.astype(np.float32), np.nan)

    # 對每個目標節點計算入邊鄰居中詐騙比例
    # 使用 CSR 的稀疏行切片：csr_T[v] = 所有指向 v 的來源節點
    # 注意：此步驟為 O(|E_target|)，不是 O(N²)
    for i, v in enumerate(node_indices):
        # csr_T.getrow(v) 回傳 v 的所有入邊（即 A^T 的第 v 列 = A 的第 v 行）
        row = csr_T.getrow(v)
        neighbors = row.indices  # 入邊來源節點的索引
        if len(neighbors) == 0:
            X_graph[i, 6] = 0.0
            continue
        neighbor_labels = y_known[neighbors]
        valid_labels = neighbor_labels[~np.isnan(neighbor_labels)]
        if len(valid_labels) == 0:
            X_graph[i, 6] = 0.0
        else:
            X_graph[i, 6] = float(np.mean(valid_labels))

    elapsed = (time.perf_counter() - t0) * 1000
    print(f"   * [{label}] 完成。耗時: {elapsed:.2f} ms | 特徵形狀: {X_graph.shape}")
    print(f"   * signed_in_degree  均值: {X_graph[:, 0].mean():.4f}")
    print(f"   * signed_out_degree 均值: {X_graph[:, 1].mean():.4f}")
    print(f"   * in_weight_sum     均值: {X_graph[:, 4].mean():.4f}")
    print(f"   * neighbor_fraud_ratio 均值: {X_graph[:, 6].mean():.4f}")

    return X_graph


# ══════════════════════════════════════════════════════════════════════════════
# §6  特徵合併：原始 17 維 + 圖結構 7 維 = 24 維
# ══════════════════════════════════════════════════════════════════════════════

def build_augmented_features(
        X_global:   np.ndarray,
        X_graph:    np.ndarray,
        node_indices: np.ndarray
) -> np.ndarray:
    """
    將原始節點特徵與圖結構特徵水平拼接。
    X_orig  : (|nodes|, 17)
    X_graph : (|nodes|, 7)
    return  : (|nodes|, 24)
    """
    X_orig = X_global[node_indices]            # shape: (n, 17)
    X_aug  = np.concatenate([X_orig, X_graph], axis=1)  # shape: (n, 24)
    return X_aug.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# §7  XGBoost 訓練（與 Baseline A 超參數對齊，僅特徵維度不同）
# ══════════════════════════════════════════════════════════════════════════════

def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    if n_pos == 0:
        raise ValueError("訓練集詐騙節點數為 0，無法計算 scale_pos_weight。")
    spw = n_neg / n_pos
    print(f"   * 負類: {n_neg:,} | 正類 (詐騙): {n_pos:,} | scale_pos_weight: {spw:.2f}")
    return spw


def train_c1(
        config:    dict,
        X_train:   np.ndarray,
        y_train:   np.ndarray,
        X_val:     np.ndarray,
        y_val:     np.ndarray
) -> xgb.Booster:
    """
    訓練 C1 模型（24 維增強特徵 + binary:logistic）。
    超參數與 tabular_xgboost.py 對齊，確保增益差異完全歸因於「圖結構特徵」。
    """
    print("\n" + "=" * 70)
    print("[C1 Train] 24 維增強特徵 XGBoost 訓練啟動")
    print(f"   * X_train: {X_train.shape} | X_val: {X_val.shape}")
    print("=" * 70)

    spw = compute_scale_pos_weight(y_train)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval   = xgb.DMatrix(X_val,   label=y_val)

    model_cfg    = config.get('model', {})
    baseline_cfg = config.get('baseline_xgboost', {})

    params = {
        'tree_method':       'hist',
        'max_depth':         baseline_cfg.get('max_depth',        model_cfg.get('max_depth', 6)),
        'learning_rate':     baseline_cfg.get('learning_rate',    model_cfg.get('learning_rate', 0.05)),
        'subsample':         baseline_cfg.get('subsample',        0.8),
        'colsample_bytree':  baseline_cfg.get('colsample_bytree', 0.8),
        'min_child_weight':  baseline_cfg.get('min_child_weight', 5),
        'reg_alpha':         baseline_cfg.get('reg_alpha',        0.1),
        'reg_lambda':        baseline_cfg.get('reg_lambda',       1.0),
        'objective':         'binary:logistic',
        'eval_metric':       'aucpr',
        'scale_pos_weight':  spw,
        'verbosity':         0,
        'seed':              42,
    }

    num_boost_round        = baseline_cfg.get('num_boost_round',       500)
    early_stopping_rounds  = baseline_cfg.get('early_stopping_rounds',  30)

    print(f"\n-> [Params]")
    for k, v in params.items():
        fmt = f"{v:.2f}" if k == 'scale_pos_weight' else str(v)
        print(f"   * {k:<22}: {fmt}")
    print(f"   * num_boost_round      : {num_boost_round}")
    print(f"   * early_stopping_rounds: {early_stopping_rounds}")

    print(f"\n-> [Training] 啟動（最多 {num_boost_round} 棵樹）...")
    t0 = time.perf_counter()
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

    elapsed = time.perf_counter() - t0
    best_round = bst.best_iteration + 1
    best_val_aucpr = evals_result['val']['aucpr'][bst.best_iteration]

    print(f"\n-> [Training Done] 耗時: {elapsed:.2f} 秒")
    print(f"   * 最佳迭代輪數    : {best_round}")
    print(f"   * 最佳 Val AUCPR  : {best_val_aucpr:.4f}")

    return bst


# ══════════════════════════════════════════════════════════════════════════════
# §8  評估（與 tabular_xgboost.py 使用相同 MetricsEvaluator）
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_c1(
        config:     dict,
        bst:        xgb.Booster,
        X_val:      np.ndarray,
        y_val:      np.ndarray,
        X_test:     np.ndarray,
        y_test:     np.ndarray
) -> Dict[str, Any]:
    """
    使用 MetricsEvaluator 計算完整指標組合（與 Baseline A 完全對齊）：
    AUCPR / ROC_AUC / Recall@1% / Recall@5%
    """
    print("\n" + "=" * 70)
    print("[C1 Eval] 評估啟動")
    print("=" * 70)

    for name, y in [('Val', y_val), ('Test', y_test)]:
        n_fraud = int(np.sum(y == 1))
        print(f"-> [{name}] 節點數: {len(y):,} | 詐騙: {n_fraud:,} | "
              f"詐騙率: {n_fraud/len(y)*100:.2f}%")
        if n_fraud == 0:
            print(f"   !! 警告：{name} 集詐騙節點為 0，AUCPR 將輸出 0。")

    d_val  = xgb.DMatrix(X_val)
    d_test = xgb.DMatrix(X_test)

    print("\n-> [Inference] 啟動硬體探針...")
    profiler = HardwareProfiler()
    profiler.start()

    best_ntree = bst.best_iteration + 1
    val_prob   = bst.predict(d_val,  iteration_range=(0, best_ntree))
    test_prob  = bst.predict(d_test, iteration_range=(0, best_ntree))

    metrics_hw = profiler.stop()

    evaluator    = MetricsEvaluator(top_k_ratios=[0.01, 0.05])
    val_metrics  = evaluator.compute_comprehensive_metrics(y_val,  val_prob)
    test_metrics = evaluator.compute_comprehensive_metrics(y_test, test_prob)

    print("\n" + "-" * 60)
    print(" # 效能評估報告 (C1: Signed Graph Features + XGBoost)")
    print("-" * 60)
    print(f"【Validation Set】  (n={len(y_val):,}, fraud={int(np.sum(y_val==1)):,})")
    for k, v in val_metrics.items():
        print(f"  * {k:<14}: {v:.4f}")
    print(f"\n【Test Set】  (n={len(y_test):,}, fraud={int(np.sum(y_test==1)):,})")
    for k, v in test_metrics.items():
        print(f"  * {k:<14}: {v:.4f}")

    print("\n" + "-" * 60)
    print(" # 硬體資源報告")
    print("-" * 60)
    for k, v in metrics_hw.items():
        print(f"  * {k:<18}: {v:.2f} MB")

    print("\n" + "=" * 70)
    print(" [學術定位] C1 相對於 Baseline A 的增益分析：")
    print(f"   AUCPR(Val)  = {val_metrics['AUCPR']:.4f}")
    print(f"   AUCPR(Test) = {test_metrics['AUCPR']:.4f}")
    print(" [下一步] C2 將在此基礎上引入客製化 Focal Loss + Laplacian 正則化。")
    print("=" * 70)

    return {'val': val_metrics, 'test': test_metrics, 'hw': metrics_hw}


# ══════════════════════════════════════════════════════════════════════════════
# §9  主程式入口
# ══════════════════════════════════════════════════════════════════════════════

def run_c1(config_path: str = 'configs/dgraph_fin.yaml') -> Dict:
    """
    C1 完整執行流程。可被 ablation_runner.py 集中呼叫。
    """
    config = load_config(config_path)
    total_nodes = config['dataset']['total_nodes']

    print("\n" + "=" * 70)
    print(" C1：動態符號鄰接矩陣 + XGBoost")
    print(" 定位：在 Baseline A 之上加入 §3.2 圖結構特徵，驗證符號圖對 AUCPR 的增益")
    print("=" * 70)

    # ── §1  資料載入 ──────────────────────────────────────────────────────────
    X_global, y_global, node_birth_times, src_arr, dst_arr, edge_ts = load_raw_data(config)

    # ── §2  OOT 切分 ──────────────────────────────────────────────────────────
    train_idx, val_idx, test_idx = build_oot_splits(config, y_global, node_birth_times)
    _print_split_summary(y_global, train_idx, val_idx, test_idx)

    # ── §3  Auto-profile：找出 Top-K 鑑別特徵（供 MultiDimensionalHeteroOverwriter 使用）──
    # 注意：此步驟只使用 train_idx 節點的標籤，不觸碰 val/test 標籤
    print("\n-> [Auto Profiling] 找出 Top-K 鑑別特徵（僅使用訓練集標籤）...")
    profiler_dsl5 = FeatureDivergenceProfiler(config)
    top_k_indices, profile_metrics = profiler_dsl5.profile_features(
        X_global[train_idx], y_global[train_idx]
    )
    print(f"   * Top-K 特徵索引: {top_k_indices}")
    print(f"   * 發散度分數: {profile_metrics.get('top_k_scores', [])}")

    # 動態注入 Top-K 索引到 config（覆寫 YAML 設定）
    # 若 YAML 已有手動設定的 hetero_anomaly_features，則以手動設定優先
    yaml_hetero_feats = config.get('domain_rules', {}).get('hetero_anomaly_features', [])
    if not yaml_hetero_feats and top_k_indices:
        config.setdefault('domain_rules', {})['hetero_anomaly_features'] = top_k_indices
        print(f"   * 自動注入 hetero_anomaly_features = {top_k_indices}")
    else:
        print(f"   * 使用 YAML 預設 hetero_anomaly_features = {yaml_hetero_feats}")

    # ── §4  為三個分割建立 PIT 快照 + 執行符號權重管線 ───────────────────────
    # cutoff 定義：
    #   train_cutoff = min(birth_time[train_idx])
    #     → 保證訓練集中最早出現的節點，其圖快照也不包含未來邊
    #   val_cutoff   = min(birth_time[val_idx])
    #   test_cutoff  = min(birth_time[test_idx])
    train_cutoff = int(node_birth_times[train_idx].min())
    val_cutoff   = int(node_birth_times[val_idx].min())
    test_cutoff  = int(node_birth_times[test_idx].min())

    print(f"\n-> [PIT Cutoffs] Train: {train_cutoff} | Val: {val_cutoff} | Test: {test_cutoff}")

    # ── Train 快照 ────────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("[Train Snapshot] §3.2.3 PIT CSR 建構")
    csr_train, vr_train, vc_train = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, train_cutoff, total_nodes, config, label="Train"
    )
    print("[Train Snapshot] §3.2.1 + §3.2.2 符號權重管線")
    csr_train, _ = run_signed_weight_pipeline(
        csr_train, vr_train, vc_train, X_global, config, label="Train"
    )

    # ── Val 快照 ──────────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("[Val Snapshot] §3.2.3 PIT CSR 建構")
    csr_val, vr_val, vc_val = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, val_cutoff, total_nodes, config, label="Val"
    )
    print("[Val Snapshot] §3.2.1 + §3.2.2 符號權重管線")
    csr_val, _ = run_signed_weight_pipeline(
        csr_val, vr_val, vc_val, X_global, config, label="Val"
    )

    # ── Test 快照 ─────────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("[Test Snapshot] §3.2.3 PIT CSR 建構")
    csr_test, vr_test, vc_test = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, test_cutoff, total_nodes, config, label="Test"
    )
    print("[Test Snapshot] §3.2.1 + §3.2.2 符號權重管線")
    csr_test, _ = run_signed_weight_pipeline(
        csr_test, vr_test, vc_test, X_global, config, label="Test"
    )

    # ── §5  圖結構特徵萃取 ────────────────────────────────────────────────────
    # train_label_mask：哪些節點的 y 標籤可以用來計算「鄰居詐騙比例」特徵
    # 規則：只允許 train_idx 的節點標籤流入，防止 val/test 標籤洩漏
    train_label_mask = np.zeros(total_nodes, dtype=bool)
    train_label_mask[train_idx] = True

    print("\n" + "─" * 60)
    print("[Graph Feature Extraction] §5 節點級圖結構特徵")

    X_graph_train = extract_graph_features(
        csr_train, train_idx, y_global, train_label_mask, total_nodes, config, label="Train"
    )
    X_graph_val = extract_graph_features(
        csr_val, val_idx, y_global, train_label_mask, total_nodes, config, label="Val"
    )
    X_graph_test = extract_graph_features(
        csr_test, test_idx, y_global, train_label_mask, total_nodes, config, label="Test"
    )

    # ── §6  特徵合併（17 + 7 = 24 維）────────────────────────────────────────
    print("\n-> [Feature Concat] 合併原始特徵 (17 維) + 圖結構特徵 (7 維)")
    X_train_aug = build_augmented_features(X_global, X_graph_train, train_idx)
    X_val_aug   = build_augmented_features(X_global, X_graph_val,   val_idx)
    X_test_aug  = build_augmented_features(X_global, X_graph_test,  test_idx)

    y_train = y_global[train_idx].astype(np.float32)
    y_val   = y_global[val_idx].astype(np.float32)
    y_test  = y_global[test_idx].astype(np.float32)

    print(f"   * X_train_aug: {X_train_aug.shape} | X_val_aug: {X_val_aug.shape} | "
          f"X_test_aug: {X_test_aug.shape}")

    # ── §7  XGBoost 訓練 ──────────────────────────────────────────────────────
    bst = train_c1(config, X_train_aug, y_train, X_val_aug, y_val)

    # ── §8  評估 ──────────────────────────────────────────────────────────────
    results = evaluate_c1(config, bst, X_val_aug, y_val, X_test_aug, y_test)

    from utils.evaluate_integrated import evaluate_c1_extended
    # 取代原本的 evaluate_c1(config, bst, X_val_aug, y_val, X_test_aug, y_test)
    results = evaluate_c1_extended(config, bst, X_val_aug, y_val, X_test_aug, y_test)

    return results


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    config_candidates = [
        'configs/dgraph_fin.yaml',
        os.path.join(os.path.dirname(__file__), 'configs', 'dgraph_fin.yaml'),
    ]
    cfg_path = next((p for p in config_candidates if os.path.exists(p)), None)
    if cfg_path is None:
        print("!! 找不到 configs/dgraph_fin.yaml，請從專案根目錄執行。")
        sys.exit(1)

    run_c1(config_path=cfg_path)
