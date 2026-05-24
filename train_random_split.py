# 檔案位置：./train_random_split.py  (專案根目錄)
#
# ════════════════════════════════════════════════════════════════════════════════
#  DSGLRGBoost — 原論文式隨機切分版本（含背景節點開關）  ★ v2：λ 排程修正 + 掃描 ★
#  Paper-Faithful Random-Split Pipeline · Background-Node Toggle · Regime-Aware λ
# ════════════════════════════════════════════════════════════════════════════════
#
#  v1 → v2 修正動機（基於實測終端輸出之診斷）
#  ─────────────────────────────────────────────────────────────────
#  v1 直接沿用 train_v3.train_c2_v2，其 λ 排程 (cold=30,ramp=30,full@60) 是
#  為 PIT regime (best_round≈203) 調的。但 random/transductive 全圖 regime 下，
#  模型在 ~13-24 epoch 即收斂，best_round 落在 λ=0 冷區 →「被選中的模型其實
#  完全沒有用到 graph-Laplacian regularization」，等同 XGBoost+圖特徵。這使
#  random-split 那一欄的數字無法歸因於本方法的核心元件。
#
#  v2 的三項修正
#  ─────────────────────────────────────────────────────────────────
#   [Fix-A] λ 排程改由 config 驅動且 regime-aware：縮短冷區 (cold=5,ramp=10)，
#           使 λ 在收斂窗內生效，讓正則化確實參與選模。
#   [Fix-B] λ 掃描 (lambda_sweep)：含 λ=0 對照組，逐一訓練並列出 λ-response 表，
#           誠實判定「transductive regime 下是否有任何 λ 帶來增益」。
#   [Fix-C] 介入守門診斷 (Engagement Guard)：若 best_round 仍落在 λ=0 區，
#           大聲警告——避免再次把「λ=0 的模型」當成 DSGLRGBoost 上報。
#
#  ※ 重要立場：本修正「不是」要強迫 λ 看起來有效，而是讓實驗誠實、可解讀。
#    依 v1 的訓練曲線（λ 開啟後 train/val AUCPR 同步下滑＝過度正則化），
#    很可能結論是「全圖 regime 下小 λ 中性、大 λ 有害」；該對比本身即為發現：
#    PIT regime 圖特徵弱 → 拓樸先驗互補（λ 有益）；transductive regime 圖特徵強
#    → 拓樸先驗冗餘且過度平滑稀有正類（λ 無益）。
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import scipy.sparse as sp
import xgboost as xgb
import time
import os
import sys
from typing import Tuple, Dict, Any, List

# ─── 路徑保護 ──────────────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ─── 沿用 train_c1 的資料/建圖/特徵基礎建設 ───────────────────────────────────
from train_c1 import (
    load_config,
    build_pit_snapshot_csr,
    run_signed_weight_pipeline,
    extract_graph_features,
    build_augmented_features,
)
# ─── 沿用 train_v3 的拉普拉斯建構、向量化特徵、評估、調參常數、λ Callback ──────
from train_v3 import (
    C2v2Tuning,
    build_signed_laplacian,
    extract_graph_features_vectorized,
    evaluate_c2_v2,
    LambdaWarmupCallback,
)
# ─── DSL 模組 ──────────────────────────────────────────────────────────────────
from utils.DSL5_signed_graph import FeatureDivergenceProfiler
from utils.DSL8_lagged_caching import EMAGlobalPredictionCacheManager, GlobalGraphUpdateCallback
from models.laplacian_booster import LaplacianObjectiveFactory
# ─── DSL3b：隨機切分 + 背景節點開關 ────────────────────────────────────────────
from utils.DSL3b_random_split import prepare_random_split


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §1  資料載入（隨機切分版：額外回傳 npz 路徑供 mask 載入）                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def load_raw_data_static(config: dict) -> Tuple[np.ndarray, np.ndarray,
                                                np.ndarray, np.ndarray, np.ndarray, str]:
    """載入 dgraphfin.npz → (X, y, src, dst, edge_ts, npz_path)。不依賴 temporal_splits。"""
    npz_path = config['dataset']['raw_data_path']
    print(f"\n-> [Memory] 載入原始資料：{npz_path}")
    t0 = time.perf_counter()
    with np.load(npz_path) as data:
        X_raw       = data['x'].astype(np.float32)
        y_raw       = np.asarray(data['y'])
        edge_index  = np.asarray(data['edge_index'])
        edge_ts_raw = np.asarray(data['edge_timestamp']).astype(np.int32)
    print(f"   * 耗時: {time.perf_counter() - t0:.2f} 秒")
    print(f"   * X 形狀: {X_raw.shape} | y 形狀: {y_raw.shape} | 邊數: {edge_ts_raw.shape[0]:,}")

    if edge_index.shape[0] == 2:
        src_arr, dst_arr = edge_index[0].astype(np.int32), edge_index[1].astype(np.int32)
    else:
        src_arr, dst_arr = edge_index[:, 0].astype(np.int32), edge_index[:, 1].astype(np.int32)

    config.setdefault('dataset', {})['total_nodes'] = int(X_raw.shape[0])
    return X_raw, y_raw, src_arr, dst_arr, edge_ts_raw, npz_path


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §2  靜態全圖符號鄰接矩陣（transductive：不做時間截斷）                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def build_static_signed_graph(src_f, dst_f, ts_f, X_global, total_nodes, config) -> sp.csr_matrix:
    print("\n" + "═" * 60)
    print("[Static Graph] 建立單一靜態全圖符號鄰接矩陣 (transductive)")
    print("═" * 60)
    if len(ts_f) == 0:
        print("   !! 過濾後邊數為 0，回傳空矩陣（請檢查背景節點設定）。")
        return sp.csr_matrix((total_nodes, total_nodes), dtype=np.float32)
    full_cutoff = int(ts_f.max()) + 1
    print(f"   * 全圖 cutoff = max_ts+1 = {full_cutoff}（納入全部 {len(ts_f):,} 條邊）")
    csr_static, v_rows, v_cols = build_pit_snapshot_csr(
        src_f, dst_f, ts_f, full_cutoff, total_nodes, config, label="Static")
    csr_static, _ = run_signed_weight_pipeline(
        csr_static, v_rows, v_cols, X_global, config, label="Static")
    return csr_static


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §3  先驗校準 & §4 clip 修復（沿用 v1）                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def calibrate_train_prior(config: dict, y_train: np.ndarray) -> float:
    n_pos = int(np.sum(y_train == 1)); n = len(y_train)
    prior_p = float(np.clip(n_pos / n if n > 0 else 0.0134, 1e-6, 1.0 - 1e-6))
    lc = config.setdefault('objective_function', {}).setdefault('lagged_caching', {})
    old = lc.get('prior_fraud_ratio', None); lc['prior_fraud_ratio'] = prior_p
    print("\n-> [Prior Calibration] 依實際 train 標籤校準先驗")
    print(f"   * train 節點: {n:,} | 詐騙: {n_pos:,} | 實際詐騙率: {prior_p:.4%}")
    print(f"   * prior_fraud_ratio: {old} → {prior_p:.6f}")
    return prior_p


def apply_clip_override(config: dict) -> None:
    spmv = config.setdefault('laplacian_generation', {}).setdefault('spmv_optimization', {})
    old = list(spmv.get('clip_bounds', [-1.0, 1.0]))
    spmv['clip_bounds'] = list(C2v2Tuning.LAPLACIAN_CLIP_BOUNDS)
    print(f"\n-> [Fix #3] \\tilde{{L}} clip bounds: {old} → {spmv['clip_bounds']}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §5  訓練核心（config 驅動 λ 排程 + 介入守門診斷）   ★ v2 新增 ★               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def _build_schedule(sched_cfg: dict, base_lambda: float) -> Dict[str, Any]:
    return {
        'enable':      True,
        'cold_rounds': int(sched_cfg.get('cold_rounds', 5)),
        'ramp_rounds': int(sched_cfg.get('ramp_rounds', 10)),
        'base_lambda': float(base_lambda),
    }


def _phase_of_round(rnd: int, schedule: Dict[str, Any]) -> str:
    cold, ramp = schedule['cold_rounds'], schedule['ramp_rounds']
    if rnd < cold:
        return "COLD (λ=0)"
    if rnd < cold + ramp:
        return "RAMP (λ partial)"
    return f"FULL (λ={schedule['base_lambda']})"


def _build_params(config: dict, prior_p: float) -> dict:
    model_cfg = config.get('model', {})
    baseline_cfg = config.get('baseline_xgboost', {})
    lr_override = config.get('topological_regularization', {}).get('learning_rate_override', None)
    lr = lr_override if lr_override is not None else \
        baseline_cfg.get('learning_rate', model_cfg.get('learning_rate', 0.05))
    return {
        'tree_method':      'hist',
        'max_depth':        baseline_cfg.get('max_depth',        model_cfg.get('max_depth', 6)),
        'learning_rate':    lr,
        'subsample':        baseline_cfg.get('subsample',        0.8),
        'colsample_bytree': baseline_cfg.get('colsample_bytree', 0.8),
        'min_child_weight': baseline_cfg.get('min_child_weight', 5),
        'reg_alpha':        baseline_cfg.get('reg_alpha',        0.1),
        'reg_lambda':       baseline_cfg.get('reg_lambda',       1.0),
        'eval_metric':      'aucpr',
        'base_score':       prior_p,
        'verbosity':        0,
        'seed':             42,
    }


def train_one_lambda(config: dict,
                     dtrain: xgb.DMatrix, dval: xgb.DMatrix, dglobal: xgb.DMatrix,
                     train_idx: np.ndarray, L_tilde: sp.csr_matrix, total_nodes: int,
                     base_lambda: float, sched_cfg: dict,
                     num_boost_round: int, early_stopping_rounds: int,
                     prior_p: float, verbose: bool = True
                     ) -> Dict[str, Any]:
    """以單一 base_lambda 訓練一個 DSGLRGBoost 模型；回傳含 best_round / 所處 λ-phase 的結果包。"""
    schedule = _build_schedule(sched_cfg, base_lambda)

    # 每次訓練都用「全新」EMA 快取（避免跨 λ 污染）
    cache = EMAGlobalPredictionCacheManager(config)
    cache.initialize_window_cache()

    factory = LaplacianObjectiveFactory(
        config=config, L_tilde=L_tilde, cache_manager=cache,
        lambda_t=0.0, active_indices=train_idx.astype(np.int32))
    custom_obj = factory.get_objective()

    min_nnz = int(config.get('topological_gating', {}).get('min_nnz_threshold', 5000))
    lambda_cb = LambdaWarmupCallback(factory, schedule, L_tilde.nnz, min_nnz)
    update_cb = GlobalGraphUpdateCallback(cache, dglobal, total_nodes)

    params = _build_params(config, prior_p)
    evals_result: Dict[str, Any] = {}
    bst = xgb.train(
        params=params, dtrain=dtrain, num_boost_round=num_boost_round,
        evals=[(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds=early_stopping_rounds, evals_result=evals_result,
        verbose_eval=(25 if verbose else False),
        obj=custom_obj, callbacks=[lambda_cb, update_cb])

    best_round = int(bst.best_iteration)            # 0-indexed，與 callback 的 epoch 對齊
    best_val   = float(evals_result['val']['aucpr'][best_round])
    phase      = _phase_of_round(best_round, schedule)
    return {'bst': bst, 'best_round': best_round, 'best_val_aucpr': best_val,
            'phase': phase, 'schedule': schedule, 'evals_result': evals_result}


def _engagement_guard(result: Dict[str, Any]) -> None:
    """若被選中的模型落在 λ=0 區，明確警告：此結果不可歸因於 graph-Laplacian regularization。"""
    print("\n" + "!" * 70)
    if result['phase'].startswith("COLD"):
        print(" [ENGAGEMENT GUARD ⚠]  best_round 落在 λ=0 冷區！")
        print(" 被選中的模型『完全沒有』使用 graph-Laplacian regularization，")
        print(" 等同 XGBoost + 圖特徵。請勿將此數字當作 DSGLRGBoost 上報。")
        print(" 建議：縮短 cold_rounds / 調降 learning_rate / 啟用 lambda_sweep 找有效 λ。")
    else:
        print(f" [ENGAGEMENT GUARD ✓]  best_round={result['best_round']+1} "
              f"位於 {result['phase']} → 正則化確實參與了選模。")
    print("!" * 70)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §6  λ 掃描（含 λ=0 對照組）                       ★ v2 新增 ★                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def run_lambda_sweep(config, X_train_aug, y_train, X_val_aug, y_val,
                     X_test_aug, y_test, X_global_aug,
                     train_idx, L_tilde, total_nodes, prior_p) -> Dict:
    tr_cfg = config.get('topological_regularization', {})
    sw = tr_cfg.get('lambda_sweep', {})
    values: List[float] = list(sw.get('values', [0.0, 0.005, 0.01, 0.02, 0.05]))
    esr = int(sw.get('early_stopping_rounds', 60))
    nbr = int(tr_cfg.get('num_boost_round', 600))

    print("\n" + "=" * 70)
    print(f" [λ-SWEEP] 掃描 base_lambda ∈ {values}（含 0.0 = XGBoost+graph 對照）")
    print("=" * 70)

    # DMatrix 與 \tilde{L} 不隨 λ 改變 → 一次建好重複使用
    dtrain  = xgb.DMatrix(X_train_aug, label=y_train)
    dval    = xgb.DMatrix(X_val_aug,   label=y_val)
    dglobal = xgb.DMatrix(X_global_aug)

    rows, best = [], None
    for lam in values:
        t0 = time.perf_counter()
        res = train_one_lambda(config, dtrain, dval, dglobal, train_idx, L_tilde,
                               total_nodes, lam, sw, nbr, esr, prior_p, verbose=False)
        dt = time.perf_counter() - t0
        rows.append((lam, res['best_round'] + 1, res['phase'], res['best_val_aucpr'], dt))
        tag = "  (control)" if lam == 0.0 else ""
        print(f"   λ={lam:<6} | best_round={res['best_round']+1:<4} | {res['phase']:<18} "
              f"| val_AUCPR={res['best_val_aucpr']:.4f} | {dt:5.1f}s{tag}")
        if best is None or res['best_val_aucpr'] > best['best_val_aucpr']:
            best = {**res, 'base_lambda': lam}

    # λ-response 表
    print("\n" + "-" * 70)
    print(" λ-RESPONSE TABLE（val AUCPR vs base_lambda）")
    print("-" * 70)
    ctrl = next((r for r in rows if r[0] == 0.0), None)
    for lam, br, phase, bv, _ in rows:
        delta = ""
        if ctrl is not None and lam != 0.0:
            d = bv - ctrl[3]
            delta = f"  (Δ vs λ=0: {d:+.4f}, {'增益' if d > 0 else '無益/有害'})"
        marker = "  <== best" if lam == best['base_lambda'] else ""
        print(f"   λ={lam:<6} val_AUCPR={bv:.4f}  best_round={br:<4} {phase:<18}{delta}{marker}")
    print("-" * 70)

    if best['base_lambda'] == 0.0:
        print(" [結論] 最佳 λ = 0.0：transductive regime 下，graph-Laplacian regularization")
        print("        未帶來增益（圖特徵已飽和訊號）。建議論文據此論述「regime 差異」。")
    else:
        print(f" [結論] 最佳 λ = {best['base_lambda']}：正則化於 transductive regime 帶來增益。")
    _engagement_guard(best)

    # 以 best-λ 模型評估 test
    print("\n" + "=" * 70)
    print(f" 以 best-λ = {best['base_lambda']} 模型進行最終評估")
    print("=" * 70)
    results = evaluate_c2_v2(config, best['bst'], X_val_aug, y_val, X_test_aug, y_test)
    results['_sweep'] = {'best_lambda': best['base_lambda'],
                         'best_round': best['best_round'] + 1,
                         'phase': best['phase'], 'rows': rows}
    return results


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §7  主流程                                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
def run_random_split(config_path: str = 'configs/dgraph_fin.yaml') -> Dict:
    config = load_config(config_path)
    apply_clip_override(config)

    rs_cfg    = config.get('split_strategy', {}).get('random_split', {})
    remove_bg = bool(rs_cfg.get('remove_background_nodes', False))
    tr_cfg    = config.get('topological_regularization', {})

    print("\n" + "=" * 70)
    print(" DSGLRGBoost — 隨機切分管線 v2 (regime-aware λ)")
    print(f" 背景節點: {'移除 (REMOVE, 重現論文 §5.3)' if remove_bg else '保留 (KEEP)'}")
    print("=" * 70)

    # §1 載入
    X_global, y_global, src_arr, dst_arr, edge_ts, npz_path = load_raw_data_static(config)
    total_nodes = config['dataset']['total_nodes']

    # §2 切分 + 背景節點處理 + 稽核
    split = prepare_random_split(config, y_global, src_arr, dst_arr, edge_ts, npz_path)
    train_idx, val_idx, test_idx = split['train_idx'], split['val_idx'], split['test_idx']
    src_f, dst_f, ts_f = split['src_f'], split['dst_f'], split['ts_f']

    # §3 先驗校準（僅 train 標籤）
    y_train = y_global[train_idx].astype(np.float32)
    y_val   = y_global[val_idx].astype(np.float32)
    y_test  = y_global[test_idx].astype(np.float32)
    prior_p = calibrate_train_prior(config, y_train)

    # §4 自動鑑別特徵剖析（僅 train 標籤）
    print("\n-> [Auto Profiling] 找出 Top-K 鑑別特徵（僅使用訓練集標籤）...")
    top_k_indices, _ = FeatureDivergenceProfiler(config).profile_features(
        X_global[train_idx], y_global[train_idx])
    print(f"   * Top-K 特徵索引: {top_k_indices}")
    if not config.get('domain_rules', {}).get('hetero_anomaly_features', []) and top_k_indices:
        config.setdefault('domain_rules', {})['hetero_anomaly_features'] = top_k_indices

    # §5 靜態全圖符號鄰接矩陣 → \tilde{L}
    csr_static = build_static_signed_graph(src_f, dst_f, ts_f, X_global, total_nodes, config)
    L_tilde, d_bar = build_signed_laplacian(csr_static, config, label="Static")

    # §6 節點級圖特徵（鄰居標籤特徵僅用 train 標籤）
    train_label_mask = np.zeros(total_nodes, dtype=bool); train_label_mask[train_idx] = True
    print("\n" + "─" * 60)
    print("[Graph Feature Extraction] 三個分割共用同一張靜態符號圖")
    X_graph_train = extract_graph_features(csr_static, train_idx, y_global, train_label_mask, total_nodes, config, "Train")
    X_graph_val   = extract_graph_features(csr_static, val_idx,   y_global, train_label_mask, total_nodes, config, "Val")
    X_graph_test  = extract_graph_features(csr_static, test_idx,  y_global, train_label_mask, total_nodes, config, "Test")
    print("\n" + "─" * 60)
    X_graph_global = extract_graph_features_vectorized(csr_static, y_global, train_label_mask, total_nodes, "Global")

    # §7 24 維特徵組裝
    print("\n-> [Feature Concat] 17 + 7 = 24 維")
    X_train_aug  = build_augmented_features(X_global, X_graph_train, train_idx)
    X_val_aug    = build_augmented_features(X_global, X_graph_val,   val_idx)
    X_test_aug   = build_augmented_features(X_global, X_graph_test,  test_idx)
    X_global_aug = np.concatenate([X_global, X_graph_global], axis=1).astype(np.float32)
    print(f"   * train/val/test/global = "
          f"{X_train_aug.shape}/{X_val_aug.shape}/{X_test_aug.shape}/{X_global_aug.shape}")
    del X_graph_global

    # §8 訓練：sweep 或 單次（regime-aware 排程）
    if bool(tr_cfg.get('lambda_sweep', {}).get('enable', False)):
        return run_lambda_sweep(config, X_train_aug, y_train, X_val_aug, y_val,
                                X_test_aug, y_test, X_global_aug,
                                train_idx.astype(np.int32), L_tilde, total_nodes, prior_p)

    # ── 單次執行（regime-aware 排程）──────────────────────────────────────────
    sched_cfg = tr_cfg.get('lambda_schedule', {})
    base_lambda = float(sched_cfg.get('base_lambda', 0.01))
    nbr = int(tr_cfg.get('num_boost_round', 600))
    esr = int(tr_cfg.get('early_stopping_rounds', 80))

    print("\n" + "=" * 70)
    print(f"[Train] 單次訓練 | base_lambda={base_lambda} | "
          f"schedule cold={sched_cfg.get('cold_rounds',5)} ramp={sched_cfg.get('ramp_rounds',10)}")
    print("=" * 70)
    dtrain  = xgb.DMatrix(X_train_aug, label=y_train)
    dval    = xgb.DMatrix(X_val_aug,   label=y_val)
    dglobal = xgb.DMatrix(X_global_aug)
    res = train_one_lambda(config, dtrain, dval, dglobal, train_idx.astype(np.int32),
                           L_tilde, total_nodes, base_lambda, sched_cfg, nbr, esr, prior_p)
    print(f"\n-> [Training Done] 最佳輪數: {res['best_round']+1} | "
          f"所處 λ-phase: {res['phase']} | 最佳 Val AUCPR: {res['best_val_aucpr']:.4f}")
    _engagement_guard(res)
    return evaluate_c2_v2(config, res['bst'], X_val_aug, y_val, X_test_aug, y_test)


# ──────────────────────────────────────────────────────────────────────────────
# 附註（嚴格 inductive 變體）：見 v1 檔末說明；如需可補對應 train-only callback。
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
    run_random_split(config_path=cfg_path)
