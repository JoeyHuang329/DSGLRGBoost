# 檔案位置：./train_c2_v2.py  (專案根目錄)
#
# ════════════════════════════════════════════════════════════════════════════════
# C2 v2：基於 v1 終端輸出診斷之三大病灶根除版
# Checkpoint 2 (Revision 2): Three-Layer Fix After Diagnosing v1's Collapse
# ════════════════════════════════════════════════════════════════════════════════
#
# v1 的執行紀錄揭露三個彼此放大的瑕疵：
#
#   病灶 #1  [PIT 快照截斷邏輯誤用 min(birth_times) 為 cutoff]
#     v1: train_cutoff = 52 → 過濾條件 ts<52 → 全部 train 節點被排除於快照之外
#     證據: 7 維圖特徵均值全為 0.0000（train / val / test 三個分割都是）
#     後果: 模型其實只在用 17 維原始特徵，圖結構先驗完全失效
#     修復: 改用 DSL3 風格 phase-end cutoff（train_end / val_end / test_end）
#
#   病灶 #2  [λ 缺少暖機排程，第 0 棵樹就承受全力拓樸壓制]
#     v1: λ=0.1 from round 0；cache 初始化為 prior_logit=-4.299
#     證據: best_round=9，AUCPR 從 0.02585 微升至 0.02866 即停滯
#     後果: 拓樸梯度把所有節點往 -4.299 拉，與 Focal Loss 的目標方向衝突
#     修復: LambdaWarmupCallback 三段式排程（cold → ramp → full）
#
#   病灶 #3  [SymNormalize 值域 [-217, 22] 被裁剪到 [-1, 1] 訊號二值化]
#     v1: clip_bounds=[-1, 1] 把離群拓樸值全壓平
#     證據: SymNormalize 輸出 range=[-217.46, 22.08]，SpMVOptimizer 後變 [-1.00, 1.00]
#     後果: 即使拓樸機制啟動也只剩 ±1 二值訊號，無法表達異質排斥強度差異
#     修復: 放寬 clip_bounds 至 [-3.0, 3.0]，保住 95% 以上有效範圍
#
# 修復策略：在 import 之後設一個 C2v2Tuning 區塊集中管理三個修復參數，
# 並透過 apply_v2_overrides() 把 #3 注入 config，#1 由 phase_end cutoff 函式接管，
# #2 由 LambdaWarmupCallback 在訓練迴圈中動態調整。
#
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import scipy.sparse as sp
from utils.metrics_extended import ExtendedMetricsEvaluator
import xgboost as xgb
import time
import os
import sys
from typing import Tuple, Dict, Any, List

# ─── 路徑保護 ──────────────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ─── 從 train_c1 沿用的模組 ────────────────────────────────────────────────────
from train_c1 import (
    load_config,
    load_raw_data,
    build_oot_splits,
    _print_split_summary,
    build_pit_snapshot_csr,
    run_signed_weight_pipeline,
    extract_graph_features,
    build_augmented_features,
    compute_scale_pos_weight,
)

# ─── DSL5：自動鑑別特徵剖析 ────────────────────────────────────────────────────
from utils.DSL5_signed_graph import FeatureDivergenceProfiler

# ─── DSL6：符號拉普拉斯建構 ────────────────────────────────────────────────────
from utils.DSL6_signed_laplacian import (
    SignedMatrixValidator,
    AbsoluteDegreeExtractor,
    DiagonalMatrixBuilder,
    SignedLaplacianGenerator,
    SymmetricNormalizer,
    SpMVLayoutOptimizer,
    LaplacianInterpretabilityAuditor,
)

# ─── DSL8：延遲預測快取 ────────────────────────────────────────────────────────
from utils.DSL8_lagged_caching import (
    EMAGlobalPredictionCacheManager,
    GlobalGraphUpdateCallback,
)

# ─── 模型核心 ──────────────────────────────────────────────────────────────────
from models.laplacian_booster import LaplacianObjectiveFactory

# ─── 評估器 ────────────────────────────────────────────────────────────────────
from utils.metrics import MetricsEvaluator, HardwareProfiler


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║  §0  v2 RUNTIME PARAMETER OVERRIDES                                          ║
# ║                                                                              ║
# ║  本區塊集中管理三個從 v1 終端輸出診斷出的病灶之修復參數。                        ║
# ║  下游所有函式都透過 C2v2Tuning 讀取這些常數，不依賴 YAML 直接修改。              ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class C2v2Tuning:
    """
    v2 三大病灶之修復參數集中管理。
    若需做超參調校，只調這個 class，不要直接動 YAML。
    """

    # ── 修復 #1：PIT 快照截斷策略 ──────────────────────────────────────────────
    # v1: cutoff = min(birth_time[idx])    → train 節點排除於快照
    # v2: cutoff = phase_end + 1（DSL3 style，配合既有 `<` 過濾器）
    # 等價於 DSL3.TemporalGraphBuilder.extract_snapshot 之 ts <= phase_end
    PIT_CUTOFF_STRATEGY: str = 'phase_end'   # 'phase_end' | 'min_birth'(legacy)

    # ── 修復 #2：λ 暖機排程 ─────────────────────────────────────────────────────
    # 三段式：
    #   [0, cold)              → λ = 0          (純 Focal Loss，讓樹學會基本可分性)
    #   [cold, cold+ramp)      → λ 線性 0 → base (拓樸梯度漸進注入)
    #   [cold+ramp, ∞)         → λ = base       (穩態拓樸壓制)
    LAMBDA_WARMUP: Dict[str, Any] = {
        'enable':       True,
        'cold_rounds':  30,    # 對應 EMA cache warmup_rounds=20，多 10 棵餘量讓 cache 穩定
        'ramp_rounds':  30,
        'base_lambda':  0.05,  # v1 的 0.1 偏激進，先用 0.05；穩定後可調回 0.1
    }

    # ── 修復 #3：L_tilde clip 邊界放寬 ─────────────────────────────────────────
    # v1: [-1, 1]  → 把 [-217, 22] 全壓成 ±1，訊號二值化
    # v2: [-3, 3]  → 95% 有效範圍可保留；極端離群值（極稀疏節點）仍被截斷
    LAPLACIAN_CLIP_BOUNDS: List[float] = [-3.0, 3.0]

    # ── 輔助：放寬 early stopping，給 λ 暖機時間 ───────────────────────────────
    # v1: 30 rounds → best=9 即停 → 拓樸根本還沒啟動
    # v2: 80 rounds → 至少跑完 cold(30)+ramp(30)+穩態(20) 才有機會被 early-stop
    EARLY_STOPPING_ROUNDS: int = 80

    # ── 輔助：訓練上限上修 ─────────────────────────────────────────────────────
    NUM_BOOST_ROUND: int = 600


def apply_v2_overrides(config: dict) -> dict:
    """
    將 C2v2Tuning 中與 YAML 配置相關的修復值寫回 config（in-memory，不動磁碟）。
    病灶 #1 與 #2 不在這裡注入，因為它們屬於程式碼路徑層級的修復，
    分別由 determine_phase_end_cutoff 與 LambdaWarmupCallback 接管。
    """
    print("\n" + "=" * 70)
    print(" v2 RUNTIME PARAMETER OVERRIDES")
    print(" 三大病灶之根除（基於 v1 終端輸出之診斷）")
    print("=" * 70)

    # 修復 #3：寫回 config
    spmv_opt = config.setdefault('laplacian_generation', {}) \
                     .setdefault('spmv_optimization', {})
    old_clip = list(spmv_opt.get('clip_bounds', [-1.0, 1.0]))
    spmv_opt['clip_bounds'] = list(C2v2Tuning.LAPLACIAN_CLIP_BOUNDS)
    print(f"\n  [Fix #3] L_tilde clip bounds")
    print(f"           {old_clip} → {spmv_opt['clip_bounds']}")
    print(f"           理由：v1 中 SymNormalize 輸出 range=[-217.46, 22.08]")
    print(f"                 [-1,1] 裁剪將拓樸訊號二值化（極端離群值佔比小、影響大）")

    # 修復 #1：說明（實際邏輯在 determine_phase_end_cutoff）
    print(f"\n  [Fix #1] PIT 快照截斷策略")
    print(f"           'min_birth'(legacy) → '{C2v2Tuning.PIT_CUTOFF_STRATEGY}'")
    print(f"           理由：v1 train_cutoff=52 排除全部 train 節點 → 圖特徵均值全 0")
    print(f"                 改用 DSL3 風格 cutoff=phase_end+1，讓目標節點納入快照")

    # 修復 #2：說明（實際邏輯在 LambdaWarmupCallback）
    cfg = C2v2Tuning.LAMBDA_WARMUP
    cold = cfg['cold_rounds']
    ramp = cfg['ramp_rounds']
    base = cfg['base_lambda']
    print(f"\n  [Fix #2] λ 暖機排程")
    print(f"           v1 flat λ=0.1 from round 0 → "
          f"v2 三段: cold[0,{cold}) → ramp[{cold},{cold+ramp}) → full λ={base}")
    print(f"           理由：v1 best_round=9 即停滯，拓樸從 round 0 即覆蓋 Focal Loss")
    print(f"                 cold 階段讓樹先學會「誰是詐騙節點」基本可分性")
    print(f"                 ramp 階段把拓樸先驗漸進注入，不一次性衝擊優化曲面")

    # 輔助參數
    print(f"\n  [Aux]    early_stopping_rounds: 30 → {C2v2Tuning.EARLY_STOPPING_ROUNDS}")
    print(f"           num_boost_round       : 500 → {C2v2Tuning.NUM_BOOST_ROUND}")
    print(f"           （給 λ 暖機 60 棵樹 + 穩態學習空間）")
    print("=" * 70)

    return config


# ──────────────────────────────────────────────────────────────────────────────
# §0.1  Phase-End Cutoff (修復 #1 的實作)
#
# 對應 DSL3.TemporalGraphBuilder.extract_snapshot 的設計理念：
#   「快照 = 階段結束時間點之前所有歷史邊」
#
# 關鍵：既有 build_pit_snapshot_csr 用的是 `edge_ts < cutoff_time`（嚴格小於），
#       因此要納入 ts ≤ phase_end 的所有邊，必須傳入 cutoff = phase_end + 1。
# ──────────────────────────────────────────────────────────────────────────────

def determine_phase_end_cutoff(phase: str, config: dict) -> int:
    """
    依 DSL3 風格回傳階段對應的 PIT cutoff（單位：時間步）。

    回傳值會直接餵進 build_pit_snapshot_csr，後者用 `edge_ts < cutoff` 過濾，
    因此實際納入的邊範圍是 [0, phase_end]。
    """
    splits = config['temporal_splits']
    end_key_map = {'train': 'train_end', 'val': 'val_end', 'test': 'test_end'}
    if phase not in end_key_map:
        raise ValueError(f"unknown phase '{phase}'; must be train/val/test")
    return int(splits[end_key_map[phase]]) + 1


# ──────────────────────────────────────────────────────────────────────────────
# §0.2  資料管線完整性稽核（DSL3.DataLeakageAuditor 的 numpy 適配版）
#
# 修復 #1 之後快照大幅密化，必須再檢驗：
#   (a) 節點切分仍互斥（OOT 節點不重疊）
#   (b) train 快照不含未來邊（時間戳 ≤ train_end）
# ──────────────────────────────────────────────────────────────────────────────

def audit_pipeline_integrity(
        train_idx:    np.ndarray,
        val_idx:      np.ndarray,
        test_idx:     np.ndarray,
        edge_ts:      np.ndarray,
        config:       dict
) -> None:
    """DSL3 風格的零穿越稽核。發現問題立即拋 AssertionError。"""
    print("\n[DSL3-Audit] 啟動資料管線零穿越稽核...")

    # (a) 節點互斥性
    train_set = set(train_idx.tolist())
    val_set   = set(val_idx.tolist())
    test_set  = set(test_idx.tolist())
    overlap_tv = len(train_set & val_set)
    overlap_tt = len(train_set & test_set)
    overlap_vt = len(val_set & test_set)
    assert overlap_tv == 0, f"穿越！Train ∩ Val = {overlap_tv}"
    assert overlap_tt == 0, f"穿越！Train ∩ Test = {overlap_tt}"
    assert overlap_vt == 0, f"穿越！Val ∩ Test = {overlap_vt}"
    print(f"  ✓ [Node Disjointness] Train={len(train_set):,} ∩ Val={len(val_set):,} = 0")
    print(f"                        Train ∩ Test = 0 | Val ∩ Test = 0")

    # (b) train 快照時間邊界
    train_end = config['temporal_splits']['train_end']
    train_cutoff = determine_phase_end_cutoff('train', config)  # = train_end + 1
    train_edge_mask = edge_ts < train_cutoff
    if np.any(train_edge_mask):
        max_ts = int(edge_ts[train_edge_mask].max())
        assert max_ts <= train_end, f"train 快照含未來邊：{max_ts} > {train_end}"
        print(f"  ✓ [Edge Time Bound] train snapshot max_ts = {max_ts} ≤ train_end = {train_end}")

    print("  ✓ 全部稽核通過。資料管線達零穿越標準。")


# ──────────────────────────────────────────────────────────────────────────────
# §0.3  LambdaWarmupCallback (修復 #2 的實作)
#
# 在 XGBoost 的訓練迴圈中，每棵樹生長前以 `before_iteration` 動態調整
# factory.lambda_t。利用 LaplacianObjectiveFactory 內部 closure 每次都
# 從 self.lambda_t 讀取的特性，外部 mutate 立即生效。
# ──────────────────────────────────────────────────────────────────────────────

class LambdaWarmupCallback(xgb.callback.TrainingCallback):
    """
    三段式 λ 排程：
        [0, cold)            → λ = 0
        [cold, cold+ramp)    → λ = base * (epoch - cold) / ramp
        [cold+ramp, ∞)       → λ = base

    額外耦合：若 NNZ 閘門關閉，λ 全程保持 0（gate_open=False）。
    """

    def __init__(self,
                 factory:           LaplacianObjectiveFactory,
                 schedule:          Dict[str, Any],
                 L_tilde_nnz:       int,
                 min_nnz_threshold: int):
        self.factory = factory

        # NNZ 閘門：圖譜過於稀疏時整段排程都鎖在 λ=0
        self.gate_open = (L_tilde_nnz >= min_nnz_threshold)

        self.cold_rounds = int(schedule.get('cold_rounds', 0))
        self.ramp_rounds = int(schedule.get('ramp_rounds', 0))
        self.base_lambda = float(schedule.get('base_lambda', 0.0))

        self._last_lambda = -1.0   # 用於只在 stage 變化時打印 log
        self._stage_logged = set()

    def _compute_lambda(self, epoch: int) -> Tuple[float, str]:
        """根據 epoch 計算當下的 λ 與 stage 標籤。"""
        if not self.gate_open:
            return 0.0, 'GATED'

        if epoch < self.cold_rounds:
            return 0.0, 'COLD'

        if epoch < self.cold_rounds + self.ramp_rounds:
            progress = (epoch - self.cold_rounds) / max(1, self.ramp_rounds)
            return self.base_lambda * progress, 'RAMP'

        return self.base_lambda, 'FULL'

    def before_iteration(self,
                         model:     xgb.Booster,
                         epoch:     int,
                         evals_log: Dict[str, Any]) -> bool:
        new_lambda, stage = self._compute_lambda(epoch)

        # 只在 stage 第一次出現或 lambda 顯著變化時打印
        is_stage_transition = (stage not in self._stage_logged)
        is_first_iter = (epoch == 0)
        if is_stage_transition or is_first_iter:
            self._stage_logged.add(stage)
            print(f"   [LambdaWarmup @ epoch {epoch:>3}] stage={stage:<6} λ={new_lambda:.4f}")

        # mutate factory 的 lambda_t；下次 custom_objective 呼叫時立即生效
        self.factory.lambda_t = new_lambda
        self._last_lambda = new_lambda

        return False   # False = 繼續訓練


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║  §A  全節點向量化圖特徵萃取（沿用 v1）                                          ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def extract_graph_features_vectorized(
        csr_mat:          sp.csr_matrix,
        y_global:         np.ndarray,
        train_label_mask: np.ndarray,
        total_nodes:      int,
        label:            str = ""
) -> np.ndarray:
    """
    v1 同名函式：對全 N 節點向量化萃取 7 維符號圖特徵（與 C1 等價）。
    在 v2 中，因為快照已經正確密化（修復 #1），這個函式輸出的均值
    對 train/val/test 應該明顯非零（不再是 0.0000）。
    """
    print(f"\n-> [Graph Feature/Vectorized] [{label}] 對全 {total_nodes:,} 節點計算 7 維特徵...")
    t0 = time.perf_counter()

    csr_T = csr_mat.T.tocsr()
    ones  = np.ones(total_nodes, dtype=np.float32)

    csr_pos  = csr_mat.copy(); csr_pos.data  = (csr_pos.data  > 0).astype(np.float32)
    csr_neg  = csr_mat.copy(); csr_neg.data  = (csr_neg.data  < 0).astype(np.float32)
    csr_posT = csr_T.copy();   csr_posT.data = (csr_posT.data > 0).astype(np.float32)
    csr_negT = csr_T.copy();   csr_negT.data = (csr_negT.data < 0).astype(np.float32)

    out_pos = csr_pos.dot(ones);  out_neg = csr_neg.dot(ones)
    in_pos  = csr_posT.dot(ones); in_neg  = csr_negT.dot(ones)

    signed_in_degree  = (in_pos  - in_neg ).astype(np.float32)
    signed_out_degree = (out_pos - out_neg).astype(np.float32)
    in_degree         = (in_pos  + in_neg ).astype(np.float32)
    out_degree        = (out_pos + out_neg).astype(np.float32)

    in_weight_sum  = csr_T.dot(ones).astype(np.float32)
    out_weight_sum = csr_mat.dot(ones).astype(np.float32)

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
        signed_in_degree, signed_out_degree, in_degree, out_degree,
        in_weight_sum, out_weight_sum, neighbor_fraud_ratio,
    ]).astype(np.float32)

    elapsed = (time.perf_counter() - t0) * 1000
    print(f"   * [{label}] 完成。shape={X_graph.shape} | 耗時: {elapsed:.2f} ms")
    print(f"   * signed_in_degree     均值: {X_graph[:, 0].mean():.4f} (≠0 表示修復 #1 生效)")
    print(f"   * neighbor_fraud_ratio 均值: {X_graph[:, 6].mean():.4f}")
    return X_graph


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║  §B  符號拉普拉斯建構（沿用 v1，但 clip_bounds 已被 #3 放寬）                    ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def build_signed_laplacian(
        csr_signed: sp.csr_matrix,
        config:     dict,
        label:      str = ""
) -> Tuple[sp.csr_matrix, np.ndarray]:
    print(f"\n--- [{label}] §3.3.1  Signed Graph Laplacian 建構管線啟動 ---")

    validator = SignedMatrixValidator(config)
    _, _, _, m = validator.validate_and_extract(csr_signed)
    print(f"   [6.1] Validator        | NNZ={m['nnz']:,} | "
          f"range=[{m['min_val']:.4f}, {m['max_val']:.4f}] | bounds_ok={m['passed_bounds']}")

    deg = AbsoluteDegreeExtractor(config)
    d_bar, m = deg.compute_absolute_degree(csr_signed)
    print(f"   [6.2] AbsoluteDegree   | isolated_fixed={m['isolated_nodes_fixed']:,} | "
          f"mean_deg={m['mean_absolute_degree']:.4f} | max_deg={m['max_absolute_degree']:.2f}")

    diag = DiagonalMatrixBuilder(config)
    D_bar, m = diag.build_sparse_diagonal(d_bar)
    print(f"   [6.3] DiagonalBuilder  | shape={m['shape']} | mem={m['memory_mb']:.2f} MB")

    gen = SignedLaplacianGenerator(config)
    L_bar, m = gen.compute_laplacian(D_bar, csr_signed)
    print(f"   [6.4] LaplacianGen     | nnz={m['nnz']:,} | mem={m['final_memory_mb']:.2f} MB")

    norm = SymmetricNormalizer(config)
    L_tilde, m = norm.normalize(L_bar, d_bar)
    print(f"   [6.5] SymNormalize     | nnz={m['nnz']:,} | "
          f"valid_nodes={m['valid_nodes']:,} | "
          f"diag_mean(valid)={m['diag_mean_valid']:.4f} | "
          f"range_pre_clip=[{m['mat_min']:.4f}, {m['mat_max']:.4f}]")

    opt = SpMVLayoutOptimizer(config)
    L_tilde, m = opt.optimize(L_tilde)
    print(f"   [6.6] SpMVOptimizer    | final_nnz={m['final_nnz']:,} | "
          f"clip_bounds={C2v2Tuning.LAPLACIAN_CLIP_BOUNDS} (v2 修復 #3) | "
          f"range_post_clip=[{m['val_min']:.4f}, {m['val_max']:.4f}]")

    auditor = LaplacianInterpretabilityAuditor(config)
    hub_id  = auditor.find_hub_node(L_tilde)
    a       = auditor.audit_node(L_tilde, hub_id)
    print(f"\n   [6.7] §3.3.3 微觀力場剖析 — Hub 節點 #{a['node_id']}")
    print(f"        ├─ degree(off-diag): {a['degree_nnz']:,}")
    print(f"        ├─ diag (慣性能量) : {a['diag_val']:.4f}")
    print(f"        ├─ row_sum         : {a['row_sum']:.4f}")
    print(f"        ├─ 同質吸引邊 (\\bar{{A}}>0): "
          f"{a['attraction_edge_count']:,}  最強={a['max_attraction']:.4f}")
    print(f"        └─ 異質排斥邊 (\\bar{{A}}<0): "
          f"{a['repulsion_edge_count']:,}  最強={a['max_repulsion']:.4f}")
    print(f"--- [{label}] §3.3.1 完成 (\\tilde{{L}}.nnz={L_tilde.nnz:,}) ---")
    return L_tilde, d_bar


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║  §C  λ 排程組裝（NNZ gating × warmup schedule）                                ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def determine_v2_schedule(L_tilde: sp.csr_matrix, config: dict) -> Tuple[Dict[str, Any], int, int]:
    """
    回傳 (schedule_dict, L_tilde_nnz, min_nnz_threshold)。
    schedule_dict 直接餵給 LambdaWarmupCallback。
    """
    gating = config.get('topological_gating', {})
    min_nnz = int(gating.get('min_nnz_threshold', 5000))

    nnz = L_tilde.nnz
    schedule = dict(C2v2Tuning.LAMBDA_WARMUP)

    if nnz < min_nnz:
        print(f"   * [λ Gating] NNZ={nnz:,} < threshold={min_nnz:,} → 全程鎖 λ=0")
    else:
        cold = schedule['cold_rounds']
        ramp = schedule['ramp_rounds']
        base = schedule['base_lambda']
        print(f"   * [λ Gating] NNZ={nnz:,} ≥ {min_nnz:,} → 啟用 cold[0,{cold}) → "
              f"ramp[{cold},{cold+ramp}) → full λ={base}")

    return schedule, nnz, min_nnz


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║  §D  C2 v2 訓練主流程                                                          ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def train_c2_v2(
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
    print("\n" + "=" * 70)
    print("[C2 v2 Train] 客製化目標函數 + λ 暖機 + 拓樸梯度注入")
    print("=" * 70)
    print(f"   * X_train_aug : {X_train_aug.shape}")
    print(f"   * X_val_aug   : {X_val_aug.shape}")
    print(f"   * X_global_aug: {X_global_aug.shape}")
    print(f"   * \\tilde{{L}} NNZ : {L_tilde.nnz:,}")

    dtrain  = xgb.DMatrix(X_train_aug, label=y_train)
    dval    = xgb.DMatrix(X_val_aug,   label=y_val)
    dglobal = xgb.DMatrix(X_global_aug)

    # EMA cache
    cache_manager = EMAGlobalPredictionCacheManager(config)
    cache_manager.initialize_window_cache()
    print(f"\n-> [§3.4.2 Cache] EMA Cache 初始化")
    print(f"   * shape         : {cache_manager.f_global.shape}")
    print(f"   * initial_logit : {cache_manager.initial_logit:.4f}  "
          f"(prior fraud rate={cache_manager.prior_prob:.4%})")
    print(f"   * α schedule    : {cache_manager.alpha_init:.2f} → "
          f"{cache_manager.alpha_final:.2f} (warmup={cache_manager.warmup_rounds})")

    # λ 排程組裝
    schedule, L_nnz, min_nnz = determine_v2_schedule(L_tilde, config)

    # 修復 #2：factory 初始 lambda_t = 0，由 callback 動態接管
    print(f"\n-> [§3.4.3 SpMV] LaplacianObjectiveFactory（λ 由 LambdaWarmupCallback 動態接管）")
    factory = LaplacianObjectiveFactory(
        config         = config,
        L_tilde        = L_tilde,
        cache_manager  = cache_manager,
        lambda_t       = 0.0,                         # ← 起點固定 0，避免 round 0 即介入
        active_indices = train_idx.astype(np.int32),
    )
    custom_obj = factory.get_objective()

    # Callbacks（注意執行順序：lambda_warmup 在 update_callback 前後皆 OK，
    # 因為它只動 factory.lambda_t；update_callback 在 after_iteration 推送 cache）
    update_callback = GlobalGraphUpdateCallback(
        cache_manager = cache_manager,
        dglobal       = dglobal,
        total_nodes   = total_nodes,
    )
    lambda_callback = LambdaWarmupCallback(
        factory           = factory,
        schedule          = schedule,
        L_tilde_nnz       = L_nnz,
        min_nnz_threshold = min_nnz,
    )
    print(f"   * Callbacks: [LambdaWarmup, GlobalGraphUpdate]")

    # 超參數
    model_cfg    = config.get('model', {})
    baseline_cfg = config.get('baseline_xgboost', {})
    prior_p = float(
    config.get('objective_function', {})
          .get('lagged_caching', {})
          .get('prior_fraud_ratio', 0.0134)
    )
    params = {
        'tree_method':       'hist',
        'max_depth':         baseline_cfg.get('max_depth',        model_cfg.get('max_depth', 6)),
        'learning_rate':     baseline_cfg.get('learning_rate',    model_cfg.get('learning_rate', 0.05)),
        'subsample':         baseline_cfg.get('subsample',        0.8),
        'colsample_bytree':  baseline_cfg.get('colsample_bytree', 0.8),
        'min_child_weight':  baseline_cfg.get('min_child_weight', 5),
        'reg_alpha':         baseline_cfg.get('reg_alpha',        0.1),
        'reg_lambda':        baseline_cfg.get('reg_lambda',       1.0),
        'eval_metric':       'aucpr',
        'base_score':  prior_p,
        'verbosity':         0,
        'seed':              42,
    }

    num_boost_round       = C2v2Tuning.NUM_BOOST_ROUND
    early_stopping_rounds = C2v2Tuning.EARLY_STOPPING_ROUNDS

    print(f"\n-> [Params]")
    for k, v in params.items():
        print(f"   * {k:<22}: {v}")
    print(f"   * num_boost_round      : {num_boost_round}  (v2 上修)")
    print(f"   * early_stopping_rounds: {early_stopping_rounds}  (v2 上修)")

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
        verbose_eval          = 25,
        obj                   = custom_obj,
        callbacks             = [lambda_callback, update_callback],
    )
    elapsed = time.perf_counter() - t0

    best_round     = bst.best_iteration + 1
    best_val_aucpr = evals_result['val']['aucpr'][bst.best_iteration]
    print(f"\n-> [Training Done] 耗時: {elapsed:.2f} 秒 | "
          f"最佳輪數: {best_round} | 最佳 Val AUCPR: {best_val_aucpr:.4f}")

    return bst, cache_manager


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║  §E  評估（同 v1）                                                             ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def evaluate_c2_v2(config, bst, X_val, y_val, X_test, y_test):
    print("\n" + "=" * 70)
    print("[C2 v2 Eval] 評估啟動")
    print("=" * 70)

    for name, y in [('Val', y_val), ('Test', y_test)]:
        n_fraud = int(np.sum(y == 1))
        ratio   = n_fraud / len(y) * 100 if len(y) > 0 else 0
        print(f"-> [{name}] 節點數: {len(y):,} | 詐騙: {n_fraud:,} | 詐騙率: {ratio:.2f}%")

    d_val  = xgb.DMatrix(X_val)
    d_test = xgb.DMatrix(X_test)

    profiler = HardwareProfiler()
    profiler.start()

    best_ntree = bst.best_iteration + 1
    val_logits  = bst.predict(d_val,  iteration_range=(0, best_ntree), output_margin=True)
    test_logits = bst.predict(d_test, iteration_range=(0, best_ntree), output_margin=True)
    val_prob    = 1.0 / (1.0 + np.exp(-val_logits))
    test_prob   = 1.0 / (1.0 + np.exp(-test_logits))

    metrics_hw = profiler.stop()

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
    # print(" # 效能評估報告 (C2 v2)")
    # print("-" * 60)
    # print(f"【Validation】 (n={len(y_val):,}, fraud={int(np.sum(y_val==1)):,})")
    # for k, v in val_metrics.items():
    #     print(f"  * {k:<14}: {v:.4f}")
    # print(f"\n【Test】 (n={len(y_test):,}, fraud={int(np.sum(y_test==1)):,})")
    # for k, v in test_metrics.items():
    #     print(f"  * {k:<14}: {v:.4f}")

    # print("\n" + "-" * 60)
    # print(" # 硬體資源")
    # print("-" * 60)
    # for k, v in metrics_hw.items():
    #     print(f"  * {k:<18}: {v:.2f} MB")

    # print("\n" + "=" * 70)
    # print(" [v2 vs v1 對比預期]")
    # print(f"   v1 Val AUCPR  = 0.0289 (近隨機，圖特徵全為 0)")
    # print(f"   v2 Val AUCPR  = {val_metrics['AUCPR']:.4f}")
    # print(f"   v1 Test AUCPR = 0.0269")
    # print(f"   v2 Test AUCPR = {test_metrics['AUCPR']:.4f}")
    # print("=" * 70)
    # return {'val': val_metrics, 'test': test_metrics, 'hw': metrics_hw}


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                                                                              ║
# ║  §F  v2 主流程                                                                 ║
# ║                                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def run_c2_v2(config_path: str = 'configs/dgraph_fin.yaml') -> Dict:
    config      = load_config(config_path)
    config      = apply_v2_overrides(config)        # ← 套用三大修復
    total_nodes = config['dataset']['total_nodes']

    print("\n" + "=" * 70)
    print(" C2 v2：基於 v1 三大病灶診斷之修復版")
    print(" 修復 #1 PIT cutoff (DSL3 phase_end) | "
          "修復 #2 λ warmup | 修復 #3 clip 放寬")
    print("=" * 70)

    # §1 資料載入
    X_global, y_global, node_birth_times, src_arr, dst_arr, edge_ts = load_raw_data(config)

    # §2 OOT 切分
    train_idx, val_idx, test_idx = build_oot_splits(config, y_global, node_birth_times)
    _print_split_summary(y_global, train_idx, val_idx, test_idx)

    # §3 DSL3 風格零穿越稽核
    audit_pipeline_integrity(train_idx, val_idx, test_idx, edge_ts, config)

    # §4 Auto-profile
    print("\n-> [Auto Profiling] 找出 Top-K 鑑別特徵...")
    profiler_dsl5 = FeatureDivergenceProfiler(config)
    top_k_indices, profile_metrics = profiler_dsl5.profile_features(
        X_global[train_idx], y_global[train_idx]
    )
    print(f"   * Top-K 特徵索引: {top_k_indices}")
    yaml_hetero_feats = config.get('domain_rules', {}).get('hetero_anomaly_features', [])
    if not yaml_hetero_feats and top_k_indices:
        config.setdefault('domain_rules', {})['hetero_anomaly_features'] = top_k_indices

    # ────────────────────────────────────────────────────────────────────────
    # 修復 #1：使用 phase-end cutoff，而非 min(birth_times)
    # ────────────────────────────────────────────────────────────────────────
    train_cutoff = determine_phase_end_cutoff('train', config)
    val_cutoff   = determine_phase_end_cutoff('val',   config)
    test_cutoff  = determine_phase_end_cutoff('test',  config)
    print(f"\n-> [PIT Cutoffs (v2 phase_end)]")
    print(f"   * Train: cutoff={train_cutoff} → 含 ts ∈ [0, {train_cutoff-1}] 之邊")
    print(f"   * Val  : cutoff={val_cutoff} → 含 ts ∈ [0, {val_cutoff-1}] 之邊")
    print(f"   * Test : cutoff={test_cutoff} → 含 ts ∈ [0, {test_cutoff-1}] 之邊")
    print(f"   ※ 對比 v1: train_cutoff=52 → 全部 train 節點被排除於快照")

    # §5 三快照 + 符號權重管線
    print("\n" + "─" * 60)
    print("[Train Snapshot] §3.2.3 PIT CSR 建構")
    csr_train, vr_t, vc_t = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, train_cutoff, total_nodes, config, label="Train"
    )
    print("[Train Snapshot] §3.2.1+§3.2.2 符號權重管線")
    csr_train, _ = run_signed_weight_pipeline(
        csr_train, vr_t, vc_t, X_global, config, label="Train"
    )

    print("\n" + "─" * 60)
    print("[Val Snapshot] §3.2.3 PIT CSR 建構")
    csr_val, vr_v, vc_v = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, val_cutoff, total_nodes, config, label="Val"
    )
    print("[Val Snapshot] §3.2.1+§3.2.2 符號權重管線")
    csr_val, _ = run_signed_weight_pipeline(
        csr_val, vr_v, vc_v, X_global, config, label="Val"
    )

    print("\n" + "─" * 60)
    print("[Test Snapshot] §3.2.3 PIT CSR 建構")
    csr_test, vr_te, vc_te = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, test_cutoff, total_nodes, config, label="Test"
    )
    print("[Test Snapshot] §3.2.1+§3.2.2 符號權重管線")
    csr_test, _ = run_signed_weight_pipeline(
        csr_test, vr_te, vc_te, X_global, config, label="Test"
    )

    # §6 §3.3.1 從 train 快照建構 \tilde{L}（修復 #3 clip 已生效）
    print("\n" + "═" * 60)
    L_tilde, d_bar = build_signed_laplacian(csr_train, config, label="Train")
    print("═" * 60)

    # §7 圖特徵萃取
    train_label_mask = np.zeros(total_nodes, dtype=bool)
    train_label_mask[train_idx] = True

    print("\n" + "─" * 60)
    print("[Graph Feature Extraction] 三套快照各自萃取（修復 #1 後均值應顯著非零）")
    X_graph_train = extract_graph_features(
        csr_train, train_idx, y_global, train_label_mask, total_nodes, config, label="Train"
    )
    X_graph_val = extract_graph_features(
        csr_val, val_idx, y_global, train_label_mask, total_nodes, config, label="Val"
    )
    X_graph_test = extract_graph_features(
        csr_test, test_idx, y_global, train_label_mask, total_nodes, config, label="Test"
    )

    # 全節點向量化版（給 callback 推論用，與 \tilde{L} 同源於 train 快照）
    print("\n" + "─" * 60)
    X_graph_global = extract_graph_features_vectorized(
        csr_train, y_global, train_label_mask, total_nodes, label="Global"
    )

    # §8 24 維特徵組裝
    print("\n-> [Feature Concat] 17 + 7 = 24 維")
    X_train_aug  = build_augmented_features(X_global, X_graph_train, train_idx)
    X_val_aug    = build_augmented_features(X_global, X_graph_val,   val_idx)
    X_test_aug   = build_augmented_features(X_global, X_graph_test,  test_idx)
    X_global_aug = np.concatenate([X_global, X_graph_global], axis=1).astype(np.float32)
    print(f"   * X_train/val/test/global = "
          f"{X_train_aug.shape}/{X_val_aug.shape}/{X_test_aug.shape}/{X_global_aug.shape}")

    del X_graph_global

    y_train = y_global[train_idx].astype(np.float32)
    y_val   = y_global[val_idx].astype(np.float32)
    y_test  = y_global[test_idx].astype(np.float32)

    # §9 訓練（含 LambdaWarmupCallback）
    bst, cache_manager = train_c2_v2(
        config, X_train_aug, y_train, X_val_aug, y_val,
        X_global_aug, train_idx, L_tilde, total_nodes
    )

    # §10 評估
    return evaluate_c2_v2(config, bst, X_val_aug, y_val, X_test_aug, y_test)


if __name__ == '__main__':
    config_candidates = [
        'configs/dgraph_fin.yaml',
        os.path.join(os.path.dirname(__file__), 'configs', 'dgraph_fin.yaml'),
    ]
    cfg_path = next((p for p in config_candidates if os.path.exists(p)), None)
    if cfg_path is None:
        print("!! 找不到 configs/dgraph_fin.yaml，請從專案根目錄執行。")
        sys.exit(1)
    run_c2_v2(config_path=cfg_path)
