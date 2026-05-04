# 檔案位置：./train_c2.py  (專案根目錄)
#
# ════════════════════════════════════════════════════════════════════════════════
# C2：動態符號圖拉普拉斯正則化 + Focal Loss + 延遲預測管線
# Checkpoint 2: Signed Graph Laplacian Regularization with Lagged-Approximation Pipeline
# ════════════════════════════════════════════════════════════════════════════════
#
# 研究定位（消融對照序列）
# ─────────────────────────────────────────────────────────────────
#  Baseline A (tabular_xgboost.py)
#    └─ 17 維孤立特徵 + binary:logistic
#  → C1 (train_c1.py)
#    └─ 17 維 + 7 維符號圖衍生特徵 (24 維) + binary:logistic
#  → C2 [本檔案]
#    └─ C1 的 24 維特徵 (不變)
#       + 客製化目標函數 = Focal Loss + 符號圖拉普拉斯正則化項
#       + 延遲預測管線 (EMA Global Cache + Per-Tree Callback)
#       + O(|E|) SpMV 拓樸梯度注入
#  → C3（後續）
#
# 本檔案新增的核心模組（對應論文 §3.3 與 §3.4）
# ─────────────────────────────────────────────────────────────────
#  §3.3.1  符號圖拉普拉斯矩陣之拓樸定義
#          - SignedMatrixValidator        → 物理安全防線 (NaN/Inf/邊界)
#          - AbsoluteDegreeExtractor      → \bar{d}_{ii} = \sum_j |\bar{A}_{ij}|
#          - DiagonalMatrixBuilder        → \bar{D} 稀疏對角矩陣
#          - SignedLaplacianGenerator     → \bar{L} = \bar{D} - \bar{A}
#          - SymmetricNormalizer          → \tilde{L} = \bar{D}^{-1/2}\bar{L}\bar{D}^{-1/2}
#          - SpMVLayoutOptimizer          → CSR 索引排序、剔零、邊界裁剪
#
#  §3.3.2  全局對抗性目標函數之建構
#          Obj^{(t)} = Σ l_focal(y_i, ŷ_i) + Ω(f_t) + (λ/2) ŷ^T \tilde{L} ŷ
#          - FocalLossEngine              → l_focal 一階/二階導數 (DSL7)
#          - SpMVTopologicalEngine        → (λ/2) ŷ^T \tilde{L} ŷ 之梯度貢獻 (DSL7)
#          - GlobalGradientAssembler      → 雙力場融合 + 凸性防護 (DSL7)
#
#  §3.3.3  反過度平滑之微觀證明（透過 LaplacianInterpretabilityAuditor 印證）
#          - 對 hub 節點輸出 row-sum / max_attraction / max_repulsion
#          - 異質邊將 (ŷ_i + ŷ_j)^2 推向極端，徹底解開特徵洗白
#
#  §3.4.1  梯度耦合困境（概念性說明，無對應程式碼）
#
#  §3.4.2  前一輪樹逼近法與數學解耦
#          - EMAGlobalPredictionCacheManager → 全域 ŷ^{(t-1)} Zero-Copy 快取 (DSL8)
#          - GlobalGraphUpdateCallback       → 每棵樹後 model.predict(d_global) 注回快取
#          - 動態 α 排程：前期高度依賴歷史 (alpha_init=0.10)
#                         後期信任當下預測 (alpha_final=0.85)
#
#  §3.4.3  毫秒級 SpMV 引擎與常數化注入管線
#          - LaplacianObjectiveFactory   → 閉包綁定 \tilde{L}, d_bar, λ, active_indices
#          - 每輪 grad/hess 計算僅需 1 次 O(|E|) SpMV，徹底擺脫節點間動態耦合
#
# 工程設計原則
# ─────────────────────────────────────────────────────────────────
#  1. 完全沿用 C1 的 OOT 切分、PIT 快照、符號權重管線、24 維特徵骨幹
#     → 與 C1 數字差異完全歸因於「客製化目標函數」之拓樸正則化效應
#  2. 新增向量化的 extract_graph_features_vectorized，把 C1 中
#     feature-6 (neighbor_fraud_ratio) 的 Python 迴圈替換為 2 次 CSR.dot，
#     讓「對全 3.7M 節點建構 X_global_aug」的時間從分鐘級降至毫秒級
#  3. 訓練 / 全局推論共用 train 快照下的圖特徵（與 \tilde{L} 同源）
#     驗證 / 測試評估則使用各自快照的圖特徵（與 C1 一致，保持時效性）
#  4. λ 閘門：當 \tilde{L}.nnz < min_nnz_threshold 時，λ=0 自動退化為純 Focal Loss
#     → SpMVTopologicalEngine 內部會直接 short-circuit 回零向量
#  5. 全部運算保持 CSR + float32，記憶體上限可控
#
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import scipy.sparse as sp
import xgboost as xgb
import time
import os
import sys
from typing import Tuple, Dict, Any

# ─── 路徑保護 ──────────────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ─── 從 train_c1.py 沿用的模組 ─────────────────────────────────────────────────
# 直接 import C1 的函式而非複製貼上，確保 OOT 切分邏輯絕對對齊（可逐位元比較）
from train_c1 import (
    load_config,
    load_raw_data,
    build_oot_splits,
    _print_split_summary,
    build_pit_snapshot_csr,
    run_signed_weight_pipeline,
    extract_graph_features,        # 保留 C1 版本（含逐節點迴圈）給 train/val/test 子集使用
    build_augmented_features,
    compute_scale_pos_weight,
)

# ─── DSL5：自動鑑別特徵剖析（與 C1 同源）──────────────────────────────────────
from utils.DSL5_signed_graph import FeatureDivergenceProfiler

# ─── DSL6：符號拉普拉斯建構（§3.3.1）──────────────────────────────────────────
from utils.DSL6_signed_laplacian import (
    SignedMatrixValidator,
    AbsoluteDegreeExtractor,
    DiagonalMatrixBuilder,
    SignedLaplacianGenerator,
    SymmetricNormalizer,
    SpMVLayoutOptimizer,
    LaplacianInterpretabilityAuditor,
)

# ─── DSL8：延遲預測快取（§3.4.2）──────────────────────────────────────────────
from utils.DSL8_lagged_caching import (
    EMAGlobalPredictionCacheManager,
    GlobalGraphUpdateCallback,
)

# ─── 模型核心：客製化目標函數工廠（§3.3.2 + §3.4.3）────────────────────────────
from models.laplacian_booster import LaplacianObjectiveFactory

# ─── 評估器（與 C1 共用）──────────────────────────────────────────────────────
from utils.metrics import MetricsEvaluator, HardwareProfiler


# ══════════════════════════════════════════════════════════════════════════════
# §A  全節點向量化圖特徵萃取
#
# C1 的 extract_graph_features 對 feature-6 (neighbor_fraud_ratio) 做了一個
# Python 層級的 for-loop，對 |target| 次數的子集合而言尚可接受。
# 但 C2 的 GlobalGraphUpdateCallback 需要對 N=3.7M 全節點推論，特徵維度必須
# 與訓練集一致 (24 維)，因此我們需要對 3.7M 節點計算圖特徵——逐節點迴圈
# 會耗時數分鐘，必須改為純 SpMV 路徑：
#
#  count(v) = (A^T_binary · 1_{train_label_mask}) [v]
#  sum(v)   = (A^T_binary · y_train_value) [v]
#  ratio(v) = sum(v) / count(v)   if count(v) > 0 else 0
#
# 整段運算 O(|E|)，毫秒等級完成。
# ══════════════════════════════════════════════════════════════════════════════

def extract_graph_features_vectorized(
        csr_mat:          sp.csr_matrix,
        y_global:         np.ndarray,
        train_label_mask: np.ndarray,
        total_nodes:      int,
        label:            str = ""
) -> np.ndarray:
    """
    對全 N 個節點向量化萃取 7 維符號圖特徵（與 C1 extract_graph_features 等價）。

    回傳
    ────
    X_graph : (total_nodes, 7) float32 矩陣
              呼叫端可用 X_graph[node_indices] 取得任一子集
    """
    print(f"\n-> [Graph Feature/Vectorized] [{label}] 對全 {total_nodes:,} 節點計算 7 維特徵...")
    t0 = time.perf_counter()

    csr_T = csr_mat.T.tocsr()
    ones  = np.ones(total_nodes, dtype=np.float32)

    # ── 正/負邊遮罩 (binary indicator graphs) ───────────────────────────────
    csr_pos  = csr_mat.copy(); csr_pos.data  = (csr_pos.data  > 0).astype(np.float32)
    csr_neg  = csr_mat.copy(); csr_neg.data  = (csr_neg.data  < 0).astype(np.float32)
    csr_posT = csr_T.copy();   csr_posT.data = (csr_posT.data > 0).astype(np.float32)
    csr_negT = csr_T.copy();   csr_negT.data = (csr_negT.data < 0).astype(np.float32)

    out_pos = csr_pos.dot(ones);  out_neg = csr_neg.dot(ones)
    in_pos  = csr_posT.dot(ones); in_neg  = csr_negT.dot(ones)

    signed_in_degree  = (in_pos  - in_neg ).astype(np.float32)   # feat 0
    signed_out_degree = (out_pos - out_neg).astype(np.float32)   # feat 1
    in_degree         = (in_pos  + in_neg ).astype(np.float32)   # feat 2
    out_degree        = (out_pos + out_neg).astype(np.float32)   # feat 3

    # ── 符號加權度數（保留 +/- 的 row-sum）─────────────────────────────────
    in_weight_sum  = csr_T.dot(ones).astype(np.float32)          # feat 4
    out_weight_sum = csr_mat.dot(ones).astype(np.float32)        # feat 5

    # ── feat 6: 鄰居詐騙比例（向量化版，取代 C1 的 Python 迴圈）──────────────
    csr_T_bin = csr_T.copy()
    csr_T_bin.data = np.ones_like(csr_T.data, dtype=np.float32)

    train_label_mask_f = train_label_mask.astype(np.float32)
    y_known_value      = (y_global.astype(np.float32) * train_label_mask_f)

    count_known = csr_T_bin.dot(train_label_mask_f).astype(np.float32)
    sum_fraud   = csr_T_bin.dot(y_known_value).astype(np.float32)

    with np.errstate(divide='ignore', invalid='ignore'):
        neighbor_fraud_ratio = np.where(count_known > 0,
                                        sum_fraud / count_known,
                                        0.0).astype(np.float32)

    X_graph = np.column_stack([
        signed_in_degree,
        signed_out_degree,
        in_degree,
        out_degree,
        in_weight_sum,
        out_weight_sum,
        neighbor_fraud_ratio,
    ]).astype(np.float32)

    elapsed = (time.perf_counter() - t0) * 1000
    print(f"   * [{label}] 完成。shape={X_graph.shape} | 耗時: {elapsed:.2f} ms")
    print(f"   * signed_in_degree     均值: {X_graph[:, 0].mean():.4f}")
    print(f"   * neighbor_fraud_ratio 均值: {X_graph[:, 6].mean():.4f}（僅針對訓練標籤可見之節點）")

    return X_graph


# ══════════════════════════════════════════════════════════════════════════════
# §B  §3.3.1  符號圖拉普拉斯建構管線
#
# 完整流程（六道工序 + 一道體檢）：
#   6.1  SignedMatrixValidator        → 物理安全（NaN/Inf/邊界 [-1,1]）
#   6.2  AbsoluteDegreeExtractor      → \bar{d}_{ii} = Σ_j |\bar{A}_{ij}|
#   6.3  DiagonalMatrixBuilder        → \bar{D} 稀疏對角矩陣 (CSR)
#   6.4  SignedLaplacianGenerator     → \bar{L} = \bar{D} − \bar{A}
#   6.5  SymmetricNormalizer          → \tilde{L} = \bar{D}^{-1/2} \bar{L} \bar{D}^{-1/2}
#                                       （Moore-Penrose 偽反矩陣防爆）
#   6.6  SpMVLayoutOptimizer          → eliminate_zeros + sort_indices + clip
#   6.7  LaplacianInterpretabilityAuditor → hub 節點微觀力場剖析（§3.3.3 印證）
# ══════════════════════════════════════════════════════════════════════════════

def build_signed_laplacian(
        csr_signed: sp.csr_matrix,
        config:     dict,
        label:      str = ""
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    將符號鄰接矩陣 \bar{A} 轉為對稱正規化符號拉普拉斯矩陣 \tilde{L}。

    回傳
    ────
    L_tilde : 對稱正規化符號拉普拉斯矩陣 (CSR, float32)
    d_bar   : 絕對度數向量 (N,) float32 — 後續做 Hessian 對角貢獻時用
    """
    print(f"\n--- [{label}] §3.3.1  Signed Graph Laplacian 建構管線啟動 ---")

    # 6.1 物理安全檢驗
    validator = SignedMatrixValidator(config)
    _, _, _, m = validator.validate_and_extract(csr_signed)
    print(f"   [6.1] Validator        | NNZ={m['nnz']:,} | "
          f"range=[{m['min_val']:.4f}, {m['max_val']:.4f}] | "
          f"NaN={m['has_nan']} | Inf={m['has_inf']} | bounds_ok={m['passed_bounds']} | "
          f"耗時: {m['elapsed_ms']:.2f} ms")

    # 6.2 絕對度數萃取
    deg = AbsoluteDegreeExtractor(config)
    d_bar, m = deg.compute_absolute_degree(csr_signed)
    print(f"   [6.2] AbsoluteDegree   | isolated_fixed={m['isolated_nodes_fixed']:,} | "
          f"severe_cancel={m['severe_cancellation_nodes']:,} | "
          f"mean_deg={m['mean_absolute_degree']:.4f} | max_deg={m['max_absolute_degree']:.2f} | "
          f"耗時: {m['elapsed_ms']:.2f} ms")

    # 6.3 對角矩陣建構
    diag = DiagonalMatrixBuilder(config)
    D_bar, m = diag.build_sparse_diagonal(d_bar)
    print(f"   [6.3] DiagonalBuilder  | shape={m['shape']} | nnz={m['nnz']:,} | "
          f"mem={m['memory_mb']:.2f} MB | 耗時: {m['elapsed_ms']:.2f} ms")

    # 6.4 \bar{L} = \bar{D} - \bar{A}
    gen = SignedLaplacianGenerator(config)
    L_bar, m = gen.compute_laplacian(D_bar, csr_signed)
    print(f"   [6.4] LaplacianGen     | nnz={m['nnz']:,} | "
          f"mem={m['final_memory_mb']:.2f} MB | peak={m['peak_memory_mb']:.2f} MB | "
          f"耗時: {m['elapsed_ms']:.2f} ms")

    # 6.5 對稱正規化
    norm = SymmetricNormalizer(config)
    L_tilde, m = norm.normalize(L_bar, d_bar)
    print(f"   [6.5] SymNormalize     | nnz={m['nnz']:,} | valid_nodes={m['valid_nodes']:,} | "
          f"diag_mean(valid)={m['diag_mean_valid']:.4f} | "
          f"range=[{m['mat_min']:.4f}, {m['mat_max']:.4f}] | "
          f"耗時: {m['elapsed_ms']:.2f} ms")

    # 6.6 SpMV 佈局優化（剔零 + 排序 + 裁剪）
    opt = SpMVLayoutOptimizer(config)
    L_tilde, m = opt.optimize(L_tilde)
    print(f"   [6.6] SpMVOptimizer    | final_nnz={m['final_nnz']:,} | "
          f"zeros_eliminated={m.get('zeros_eliminated', 0):,} | "
          f"mem={m['final_memory_mb']:.2f} MB | "
          f"range=[{m['val_min']:.4f}, {m['val_max']:.4f}] | "
          f"耗時: {m['elapsed_ms']:.2f} ms")

    # 6.7 微觀拓樸力場剖析（§3.3.3 反過度平滑的實證）
    auditor = LaplacianInterpretabilityAuditor(config)
    hub_id  = auditor.find_hub_node(L_tilde)
    a       = auditor.audit_node(L_tilde, hub_id)
    print(f"\n   [6.7] §3.3.3 微觀力場剖析 — Hub 節點 #{a['node_id']}")
    print(f"        ├─ degree(off-diag connections) : {a['degree_nnz']:,}")
    print(f"        ├─ diag (自身慣性能量)          : {a['diag_val']:.4f}")
    print(f"        ├─ row_sum (頻譜邊界)           : {a['row_sum']:.4f}")
    print(f"        ├─ 同質吸引邊 (\\bar{{A}}>0): "
          f"{a['attraction_edge_count']:,}  最強={a['max_attraction']:.4f}")
    print(f"        └─ 異質排斥邊 (\\bar{{A}}<0): "
          f"{a['repulsion_edge_count']:,}  最強={a['max_repulsion']:.4f}")
    print(f"        ※ 異質排斥邊會將 (ŷ_i+ŷ_j)² 推向兩極，從根本切斷 GNN 過度平滑")

    print(f"--- [{label}] §3.3.1  Laplacian 管線完成 (\\tilde{{L}}.nnz={L_tilde.nnz:,}) ---")
    return L_tilde, d_bar


# ══════════════════════════════════════════════════════════════════════════════
# §C  λ 閘門：基於圖譜密度的拓樸梯度開關
#
# 動機：在預熱期（warmup）或極稀疏快照下，\tilde{L} 的訊噪比過低，
# 直接注入拓樸梯度只會引入雜訊。我們依 NNZ 門檻決定 λ：
#   nnz(\tilde{L}) <  threshold → λ = 0  → SpMVTopologicalEngine 直接 short-circuit
#   nnz(\tilde{L}) >= threshold → λ = base_lambda（YAML 設定）
# ══════════════════════════════════════════════════════════════════════════════

def determine_lambda_t(L_tilde: sp.csr_matrix, config: dict) -> float:
    gating = config.get('topological_gating', {})
    min_nnz     = int(gating.get('min_nnz_threshold', 5000))
    base_lambda = float(gating.get('lambda_base',
                                   config.get('regularization_gating', {}).get('base_lambda', 0.1)))

    nnz = L_tilde.nnz
    if nnz < min_nnz:
        print(f"   * [λ Gating] NNZ={nnz:,} < threshold={min_nnz:,} "
              f"→ λ=0.0 (warmup, 退化為純 Focal Loss)")
        return 0.0
    print(f"   * [λ Gating] NNZ={nnz:,} ≥ threshold={min_nnz:,} "
          f"→ λ={base_lambda} (拓樸梯度啟動)")
    return base_lambda


# ══════════════════════════════════════════════════════════════════════════════
# §D  C2 訓練主流程：客製化目標函數 + 全局推論回呼
#
# 核心拼裝（§3.4.2 + §3.4.3）：
#   1. EMAGlobalPredictionCacheManager
#        - 預配置 14 MB 連續記憶體池儲存 ŷ^{(t-1)}（全 3.7M 節點 logits）
#        - 動態 α 排程：前期穩健漸進 → 後期高度信任
#   2. LaplacianObjectiveFactory
#        - 閉包綁定 (\tilde{L}, d_bar, λ, active_indices=train_idx, cache_manager)
#        - 每次 grad/hess 呼叫：
#            (a) Focal Loss 局部梯度       → batch 空間
#            (b) λ \tilde{L} ŷ^{(t-1)}    → 全域 SpMV 一次到位
#            (c) Assembler 降維 + 凸性防護 → 餵 XGBoost
#   3. GlobalGraphUpdateCallback
#        - 每棵樹生長完畢後 model.predict(d_global, output_margin=True)
#        - 透過 EMA 注回快取，下一棵樹的拓樸梯度立即可用
# ══════════════════════════════════════════════════════════════════════════════

def train_c2(
        config:        dict,
        X_train_aug:   np.ndarray,
        y_train:       np.ndarray,
        X_val_aug:     np.ndarray,
        y_val:         np.ndarray,
        X_global_aug:  np.ndarray,
        train_idx:     np.ndarray,
        L_tilde:       sp.csr_matrix,
        total_nodes:   int
) -> Tuple[xgb.Booster, EMAGlobalPredictionCacheManager]:
    """
    訓練 C2 模型。
    對應論文 §3.4.2 + §3.4.3 之延遲逼近梯度管線。
    """
    print("\n" + "=" * 70)
    print("[C2 Train] 客製化目標函數 + 拓樸梯度注入啟動")
    print("=" * 70)
    print(f"   * X_train_aug : {X_train_aug.shape}")
    print(f"   * X_val_aug   : {X_val_aug.shape}")
    print(f"   * X_global_aug: {X_global_aug.shape}  ← 給 GlobalGraphUpdateCallback 推論用")
    print(f"   * \\tilde{{L}} NNZ : {L_tilde.nnz:,}")

    # ── DMatrix 建構 ───────────────────────────────────────────────────────────
    dtrain  = xgb.DMatrix(X_train_aug,  label=y_train)
    dval    = xgb.DMatrix(X_val_aug,    label=y_val)
    # dglobal 不需要 label，僅用於 callback 對全節點推論
    dglobal = xgb.DMatrix(X_global_aug)
    print(f"   * DMatrix(train/val/global) 建構完成")

    # ── §3.4.2  EMA 全域快取初始化（14 MB 記憶體池）────────────────────────────
    cache_manager = EMAGlobalPredictionCacheManager(config)
    cache_manager.initialize_window_cache()
    print(f"\n-> [§3.4.2 Cache] EMAGlobalPredictionCacheManager 初始化完成")
    print(f"   * shape           : {cache_manager.f_global.shape}")
    print(f"   * initial_logit   : {cache_manager.initial_logit:.4f}  "
          f"(prior fraud ratio={cache_manager.prior_prob:.4%})")
    print(f"   * EMA α schedule  : {cache_manager.alpha_init:.2f} → {cache_manager.alpha_final:.2f} "
          f"(warmup={cache_manager.warmup_rounds} rounds)")

    # ── λ 閘門 ────────────────────────────────────────────────────────────────
    lambda_t = determine_lambda_t(L_tilde, config)

    # ── §3.4.3  LaplacianObjectiveFactory（閉包綁定 \tilde{L}）─────────────────
    print(f"\n-> [§3.4.3 SpMV] LaplacianObjectiveFactory 閉包綁定...")
    factory = LaplacianObjectiveFactory(
        config         = config,
        L_tilde        = L_tilde,
        cache_manager  = cache_manager,
        lambda_t       = lambda_t,
        active_indices = train_idx.astype(np.int32),
    )
    custom_obj = factory.get_objective()
    print(f"   * active_indices = train_idx ({len(train_idx):,} 節點)")
    print(f"   * λ = {lambda_t}")

    # ── §3.4.2  GlobalGraphUpdateCallback（每樹後注回快取）────────────────────
    update_callback = GlobalGraphUpdateCallback(
        cache_manager = cache_manager,
        dglobal       = dglobal,
        total_nodes   = total_nodes,
    )
    print(f"   * Callback 掛載：每棵樹後 predict(d_global) → EMA 注回快取")

    # ── 超參數（與 C1 對齊；不設 'objective'，由 custom obj 接管）──────────────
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
        # 注意：custom obj 接管時不設 'objective' 字串，但仍需 eval_metric 監控
        'eval_metric':       'aucpr',
        'base_score':        0.5,   # custom obj 下 XGBoost 內部會轉為 logit 0.0
        'verbosity':         0,
        'seed':              42,
        # 不設 scale_pos_weight：類別不平衡由 Focal Loss 的 alpha=0.75 接手
    }

    num_boost_round       = baseline_cfg.get('num_boost_round',       500)
    early_stopping_rounds = baseline_cfg.get('early_stopping_rounds',  30)

    print(f"\n-> [Params]")
    for k, v in params.items():
        print(f"   * {k:<22}: {v}")
    print(f"   * num_boost_round      : {num_boost_round}")
    print(f"   * early_stopping_rounds: {early_stopping_rounds}")
    print(f"   * Custom Objective     : LaplacianObjectiveFactory (Focal + Topo)")

    # ── 訓練啟動 ─────────────────────────────────────────────────────────────
    print(f"\n-> [Training] 啟動（最多 {num_boost_round} 棵樹）...")
    t0 = time.perf_counter()
    evals_result: Dict[str, Any] = {}
    bst = xgb.train(
        params                = params,
        dtrain                = dtrain,
        num_boost_round       = num_boost_round,
        evals                 = [(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds = early_stopping_rounds,
        evals_result          = evals_result,
        verbose_eval          = 50,
        obj                   = custom_obj,
        callbacks             = [update_callback],
    )
    elapsed = time.perf_counter() - t0

    best_round     = bst.best_iteration + 1
    best_val_aucpr = evals_result['val']['aucpr'][bst.best_iteration]

    print(f"\n-> [Training Done] 耗時: {elapsed:.2f} 秒")
    print(f"   * 最佳迭代輪數    : {best_round}")
    print(f"   * 最佳 Val AUCPR  : {best_val_aucpr:.4f}")

    return bst, cache_manager


# ══════════════════════════════════════════════════════════════════════════════
# §E  評估（custom obj 下推論需手動 sigmoid 還原機率）
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_c2(
        config:    dict,
        bst:       xgb.Booster,
        X_val:     np.ndarray,
        y_val:     np.ndarray,
        X_test:    np.ndarray,
        y_test:    np.ndarray
) -> Dict[str, Any]:
    """
    評估 C2。
    重點：custom obj 下 bst.predict() 預設仍會套 sigmoid（XGBoost 推斷該套
    binary:logistic-style 後處理），但為了萬無一失，我們強制 output_margin=True
    取出 raw logits 後手動套 sigmoid，與訓練端的 logit 空間嚴格對齊。
    """
    print("\n" + "=" * 70)
    print("[C2 Eval] 評估啟動 (Focal Loss + Laplacian Regularized Booster)")
    print("=" * 70)

    for name, y in [('Val', y_val), ('Test', y_test)]:
        n_fraud = int(np.sum(y == 1))
        ratio   = n_fraud / len(y) * 100 if len(y) > 0 else 0
        print(f"-> [{name}] 節點數: {len(y):,} | 詐騙: {n_fraud:,} | 詐騙率: {ratio:.2f}%")

    d_val  = xgb.DMatrix(X_val)
    d_test = xgb.DMatrix(X_test)

    print("\n-> [Inference] 啟動硬體探針...")
    profiler = HardwareProfiler()
    profiler.start()

    best_ntree = bst.best_iteration + 1

    # custom obj 下強制 output_margin=True，再手動套 sigmoid
    val_logits  = bst.predict(d_val,  iteration_range=(0, best_ntree), output_margin=True)
    test_logits = bst.predict(d_test, iteration_range=(0, best_ntree), output_margin=True)
    val_prob    = 1.0 / (1.0 + np.exp(-val_logits))
    test_prob   = 1.0 / (1.0 + np.exp(-test_logits))

    metrics_hw = profiler.stop()

    evaluator    = MetricsEvaluator(top_k_ratios=[0.01, 0.05])
    val_metrics  = evaluator.compute_comprehensive_metrics(y_val,  val_prob)
    test_metrics = evaluator.compute_comprehensive_metrics(y_test, test_prob)

    from utils.metrics_extended import ExtendedMetricsEvaluator
    ext_eval = ExtendedMetricsEvaluator(
    top_k_ratios=(0.01, 0.05),
    bootstrap_n=1000,
    ci_alpha=0.05,
    seed=42,
    )
    ext_results = ext_eval.evaluate(y_val, val_prob, y_test, test_prob)
    ext_eval.print_report(ext_results, header="C2 v2 Extended Metrics")
    return ext_results

    # print("\n" + "-" * 60)
    # print(" # 效能評估報告 (C2: Focal Loss + Signed Laplacian Reg)")
    # print("-" * 60)
    # print(f"【Validation Set】  (n={len(y_val):,}, fraud={int(np.sum(y_val==1)):,})")
    #　for k, v in val_metrics.items():
    #     print(f"  * {k:<14}: {v:.4f}")
    # print(f"\n【Test Set】  (n={len(y_test):,}, fraud={int(np.sum(y_test==1)):,})")
    # for k, v in test_metrics.items():
    #     print(f"  * {k:<14}: {v:.4f}")

    # print("\n" + "-" * 60)
    # print(" # 硬體資源報告")
    # print("-" * 60)
    # for k, v in metrics_hw.items():
    #     print(f"  * {k:<18}: {v:.2f} MB")

    # print("\n" + "=" * 70)
    # print(" [學術定位] C2 相對於 C1 的增益分析：")
    # print(f"   AUCPR(Val)  = {val_metrics['AUCPR']:.4f}")
    # print(f"   AUCPR(Test) = {test_metrics['AUCPR']:.4f}")
    # print(" [預期效應] Focal Loss 緩解極端不平衡 + Laplacian 正則化將異質鄰居")
    # print("            推向 logits 兩極，藉此切開詐騙犯與其偽裝的正常節點。")
    # print(" [下一步] C3 將在此基礎上引入時間滑動視窗（PIT 動態圖譜流）。")
    # print("=" * 70)

    # return {'val': val_metrics, 'test': test_metrics, 'hw': metrics_hw}


# ══════════════════════════════════════════════════════════════════════════════
# §F  主程式入口
# ══════════════════════════════════════════════════════════════════════════════

def run_c2(config_path: str = 'configs/dgraph_fin.yaml') -> Dict:
    """
    C2 完整執行流程。
    流程：
      §1 資料載入 → §2 OOT 切分 → §3 Auto-Profile → §4 PIT 三快照 + 符號權重管線
      → §5 \tilde{L} 建構 (DSL6) → §6 全節點向量化圖特徵 → §7 24 維特徵組裝
      → §8 客製化目標函數訓練 → §9 評估
    """
    config      = load_config(config_path)
    total_nodes = config['dataset']['total_nodes']

    print("\n" + "=" * 70)
    print(" C2：動態符號圖拉普拉斯正則化 + Focal Loss + 延遲預測管線")
    print(" 定位：在 C1 的 24 維特徵基礎上，將拓樸先驗從『特徵空間』")
    print("       提升到『梯度空間』，對抗高度異質性詐騙網路。")
    print(" 對應論文章節：§3.3.1 / §3.3.2 / §3.3.3 / §3.4.1 / §3.4.2 / §3.4.3")
    print("=" * 70)

    # ── §1  資料載入 ──────────────────────────────────────────────────────────
    X_global, y_global, node_birth_times, src_arr, dst_arr, edge_ts = load_raw_data(config)

    # ── §2  OOT 切分 ──────────────────────────────────────────────────────────
    train_idx, val_idx, test_idx = build_oot_splits(config, y_global, node_birth_times)
    _print_split_summary(y_global, train_idx, val_idx, test_idx)

    # ── §3  Auto-profile（與 C1 同步）─────────────────────────────────────────
    print("\n-> [Auto Profiling] 找出 Top-K 鑑別特徵（僅使用訓練集標籤）...")
    profiler_dsl5 = FeatureDivergenceProfiler(config)
    top_k_indices, profile_metrics = profiler_dsl5.profile_features(
        X_global[train_idx], y_global[train_idx]
    )
    print(f"   * Top-K 特徵索引: {top_k_indices}")
    print(f"   * 發散度分數: {profile_metrics.get('top_k_scores', [])}")
    yaml_hetero_feats = config.get('domain_rules', {}).get('hetero_anomaly_features', [])
    if not yaml_hetero_feats and top_k_indices:
        config.setdefault('domain_rules', {})['hetero_anomaly_features'] = top_k_indices
        print(f"   * 自動注入 hetero_anomaly_features = {top_k_indices}")
    else:
        print(f"   * 使用 YAML 預設 hetero_anomaly_features = {yaml_hetero_feats}")

    # ── §4  三快照 + 符號權重管線 ─────────────────────────────────────────────
    train_cutoff = int(node_birth_times[train_idx].min())
    val_cutoff   = int(node_birth_times[val_idx].min())
    test_cutoff  = int(node_birth_times[test_idx].min())
    print(f"\n-> [PIT Cutoffs] Train: {train_cutoff} | Val: {val_cutoff} | Test: {test_cutoff}")

    # Train 快照（同時供 \tilde{L} 與全局推論特徵使用）
    print("\n" + "─" * 60)
    print("[Train Snapshot] §3.2.3 PIT CSR 建構")
    csr_train, vr_t, vc_t = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, train_cutoff, total_nodes, config, label="Train"
    )
    print("[Train Snapshot] §3.2.1 + §3.2.2 符號權重管線")
    csr_train, _ = run_signed_weight_pipeline(
        csr_train, vr_t, vc_t, X_global, config, label="Train"
    )

    # Val 快照
    print("\n" + "─" * 60)
    print("[Val Snapshot] §3.2.3 PIT CSR 建構")
    csr_val, vr_v, vc_v = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, val_cutoff, total_nodes, config, label="Val"
    )
    print("[Val Snapshot] §3.2.1 + §3.2.2 符號權重管線")
    csr_val, _ = run_signed_weight_pipeline(
        csr_val, vr_v, vc_v, X_global, config, label="Val"
    )

    # Test 快照
    print("\n" + "─" * 60)
    print("[Test Snapshot] §3.2.3 PIT CSR 建構")
    csr_test, vr_te, vc_te = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, test_cutoff, total_nodes, config, label="Test"
    )
    print("[Test Snapshot] §3.2.1 + §3.2.2 符號權重管線")
    csr_test, _ = run_signed_weight_pipeline(
        csr_test, vr_te, vc_te, X_global, config, label="Test"
    )

    # ── §5  §3.3.1  從訓練快照建構符號拉普拉斯 \tilde{L} ──────────────────────
    print("\n" + "═" * 60)
    L_tilde, d_bar = build_signed_laplacian(csr_train, config, label="Train")
    print("═" * 60)

    # ── §6  圖結構特徵萃取 ────────────────────────────────────────────────────
    train_label_mask = np.zeros(total_nodes, dtype=bool)
    train_label_mask[train_idx] = True

    print("\n" + "─" * 60)
    print("[Graph Feature Extraction] 訓練/驗證/測試三套快照各自萃取（與 C1 一致）")
    X_graph_train = extract_graph_features(
        csr_train, train_idx, y_global, train_label_mask, total_nodes, config, label="Train"
    )
    X_graph_val = extract_graph_features(
        csr_val, val_idx, y_global, train_label_mask, total_nodes, config, label="Val"
    )
    X_graph_test = extract_graph_features(
        csr_test, test_idx, y_global, train_label_mask, total_nodes, config, label="Test"
    )

    # ── §6.5  全節點圖特徵（向量化版，給 GlobalGraphUpdateCallback 使用）──────
    print("\n" + "─" * 60)
    print("[Global Graph Feature] 對全 N 節點向量化計算（與 \\tilde{L} 同源於訓練快照）")
    X_graph_global = extract_graph_features_vectorized(
        csr_train, y_global, train_label_mask, total_nodes, label="Global"
    )

    # ── §7  特徵組裝 (17 + 7 = 24) ───────────────────────────────────────────
    print("\n-> [Feature Concat] 合併原始特徵 (17 維) + 圖結構特徵 (7 維) = 24 維")
    X_train_aug  = build_augmented_features(X_global, X_graph_train, train_idx)
    X_val_aug    = build_augmented_features(X_global, X_graph_val,   val_idx)
    X_test_aug   = build_augmented_features(X_global, X_graph_test,  test_idx)
    X_global_aug = np.concatenate([X_global, X_graph_global], axis=1).astype(np.float32)
    print(f"   * X_train_aug : {X_train_aug.shape}")
    print(f"   * X_val_aug   : {X_val_aug.shape}")
    print(f"   * X_test_aug  : {X_test_aug.shape}")
    print(f"   * X_global_aug: {X_global_aug.shape}  (供 callback 推論)")

    # 釋放暫存圖特徵（X_global_aug 已包含全部所需資訊）
    del X_graph_global

    y_train = y_global[train_idx].astype(np.float32)
    y_val   = y_global[val_idx].astype(np.float32)
    y_test  = y_global[test_idx].astype(np.float32)

    # ── §8  C2 訓練（客製化目標函數 + 回呼）────────────────────────────────────
    bst, cache_manager = train_c2(
        config, X_train_aug, y_train, X_val_aug, y_val,
        X_global_aug, train_idx, L_tilde, total_nodes
    )

    # ── §9  評估 ──────────────────────────────────────────────────────────────
    results = evaluate_c2(config, bst, X_val_aug, y_val, X_test_aug, y_test)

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

    run_c2(config_path=cfg_path)
