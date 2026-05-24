# 檔案位置：./train_random_split.py  (專案根目錄)
#
# ════════════════════════════════════════════════════════════════════════════════
#  DSGLRGBoost — 原論文式隨機切分版本（含背景節點開關）
#  Paper-Faithful Random-Split Pipeline with a Background-Node Toggle
# ════════════════════════════════════════════════════════════════════════════════
#
#  本檔目的
#  ─────────────────────────────────────────────────────────────────
#  train_v3.py 採「時序 OOT 硬切分」以嚴防動態圖未來邊洩漏；但這與原
#  DGraph 論文的「隨機 70/15/15 固定切分」不可直接比較。本檔提供一條
#  與原論文對齊的 transductive 管線，並保留 DSGLRGBoost 的全部方法論
#  （符號圖 → 符號拉普拉斯 → Focal+Laplacian 客製目標 → EMA 延遲快取）。
#
#  與 train_v3 的三點關鍵差異
#  ─────────────────────────────────────────────────────────────────
#   (1) 切分：讀 dgraphfin.npz 內建 train/valid/test_mask（或後備分層隨機），
#       而非依節點誕生時間硬切（見 utils/DSL3b_random_split.py）。
#   (2) 建圖：建立「單一靜態全圖」符號鄰接矩陣（cutoff = max_ts+1，等同不截斷），
#       三個分割共用同一張 \tilde{L}。這與原論文 GCN/SAGE/TGAT 的 transductive
#       設定一致：可見全圖結構與全節點特徵，只隱藏 val/test 標籤。
#   (3) 背景節點開關：remove_background_nodes = True/False，重現原論文 §5.3。
#
#  防洩漏立場（transductive，與原論文 baseline 同框架）
#  ─────────────────────────────────────────────────────────────────
#  隨機切分與時間無關，故「未來邊」不是問題；真正要防的是「val/test 標籤」。
#    - 鄰居詐騙率特徵：僅吃 train_label_mask（train 標籤）；
#    - Focal 梯度：僅作用於 active_indices = train_idx；
#    - base_score / EMA 先驗：僅由 train 標籤校準；
#    - 拓樸正則化耦合的是「預測值 f_global」（非標籤），等同 GCN 訊息傳遞。
#  ※ 若需更嚴格的 inductive 變體（連 val/test 的「預測」都不得回流），見檔末附註。
#
#  沿用模組（零重寫，確保與 train_v3 的方法論完全一致）
#  ─────────────────────────────────────────────────────────────────
#   train_c1 :  load_config, build_pit_snapshot_csr, run_signed_weight_pipeline,
#               extract_graph_features, build_augmented_features
#   train_v3 :  build_signed_laplacian, extract_graph_features_vectorized,
#               train_c2_v2, evaluate_c2_v2, C2v2Tuning
#   DSL5/6/8 + models.laplacian_booster :  符號圖 / 拉普拉斯 / 快取 / 目標函數
#   DSL3b    :  隨機切分 + 背景節點開關（本管線新增）
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import scipy.sparse as sp
import time
import os
import sys
from typing import Tuple, Dict, Any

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

# ─── 沿用 train_v3 的拉普拉斯建構、向量化特徵、訓練/評估主流程、調參常數 ──────
from train_v3 import (
    C2v2Tuning,
    build_signed_laplacian,
    extract_graph_features_vectorized,
    train_c2_v2,
    evaluate_c2_v2,
)

# ─── DSL5：自動鑑別特徵剖析（與 train_v3 相同，僅用 train 標籤）────────────────
from utils.DSL5_signed_graph import FeatureDivergenceProfiler

# ─── DSL3b：隨機切分 + 背景節點開關 ────────────────────────────────────────────
from utils.DSL3b_random_split import prepare_random_split


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §1  資料載入（隨機切分版：額外回傳 npz 路徑供 mask 載入）                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def load_raw_data_static(config: dict) -> Tuple[np.ndarray, np.ndarray,
                                                np.ndarray, np.ndarray, np.ndarray, str]:
    """
    載入 dgraphfin.npz，回傳 (X_global, y_global, src_arr, dst_arr, edge_ts, npz_path)。

    與 train_c1.load_raw_data 不同：本函式「不」推算節點誕生時間，也不依賴
    temporal_splits（隨機切分用不到時間軸），並額外回傳 npz_path 供官方 mask 載入。
    """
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

    if edge_index.shape[0] == 2:               # (2, |E|)
        src_arr = edge_index[0].astype(np.int32)
        dst_arr = edge_index[1].astype(np.int32)
    else:                                       # (|E|, 2)
        src_arr = edge_index[:, 0].astype(np.int32)
        dst_arr = edge_index[:, 1].astype(np.int32)

    # 對齊 config 的 total_nodes（與 X 列數一致）
    config.setdefault('dataset', {})['total_nodes'] = int(X_raw.shape[0])

    return X_raw, y_raw, src_arr, dst_arr, edge_ts_raw, npz_path


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §2  靜態全圖符號鄰接矩陣建構（transductive：不做時間截斷）                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def build_static_signed_graph(src_f: np.ndarray,
                              dst_f: np.ndarray,
                              ts_f:  np.ndarray,
                              X_global: np.ndarray,
                              total_nodes: int,
                              config: dict) -> sp.csr_matrix:
    """
    以「全部（已過濾）邊」建立單一靜態符號圖。
    手法：沿用 train_c1.build_pit_snapshot_csr，但把 cutoff 設為 max(ts)+1，
    使其 `edge_ts < cutoff` 過濾器納入「所有」邊 —— 即一張不截斷的全圖快照。
    隨後跑同一條符號權重管線（cosine → 同質/異質覆寫 → 溫度縮放 → 注回 CSR）。
    """
    print("\n" + "═" * 60)
    print("[Static Graph] 建立單一靜態全圖符號鄰接矩陣 (transductive)")
    print("═" * 60)

    if len(ts_f) == 0:
        print("   !! 過濾後邊數為 0，回傳空矩陣（請檢查背景節點設定）。")
        return sp.csr_matrix((total_nodes, total_nodes), dtype=np.float32)

    full_cutoff = int(ts_f.max()) + 1   # 等同「不截斷」，納入所有邊
    print(f"   * 全圖 cutoff = max_ts+1 = {full_cutoff}（納入全部 {len(ts_f):,} 條邊）")

    csr_static, v_rows, v_cols = build_pit_snapshot_csr(
        src_f, dst_f, ts_f, full_cutoff, total_nodes, config, label="Static"
    )
    csr_static, _ = run_signed_weight_pipeline(
        csr_static, v_rows, v_cols, X_global, config, label="Static"
    )
    return csr_static


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §3  先驗校準（base_score / EMA initial_logit 依「實際 train 詐騙率」校準）       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def calibrate_train_prior(config: dict, y_train: np.ndarray) -> float:
    """
    隨機切分的 train 詐騙率與時序切分不同，且應只由 train 標籤決定。
    本函式計算實際 train 先驗，覆寫 config 中的 prior_fraud_ratio，
    使 train_c2_v2 的 base_score 與 EMA 快取 initial_logit 同步校準。
    """
    n_pos = int(np.sum(y_train == 1))
    n = len(y_train)
    prior_p = n_pos / n if n > 0 else 0.0134
    prior_p = float(np.clip(prior_p, 1e-6, 1.0 - 1e-6))

    lc = config.setdefault('objective_function', {}).setdefault('lagged_caching', {})
    old = lc.get('prior_fraud_ratio', None)
    lc['prior_fraud_ratio'] = prior_p

    print("\n-> [Prior Calibration] 依實際 train 標籤校準先驗")
    print(f"   * train 節點: {n:,} | 詐騙: {n_pos:,} | 實際詐騙率: {prior_p:.4%}")
    print(f"   * prior_fraud_ratio: {old} → {prior_p:.6f}（base_score & EMA initial_logit 同步）")
    return prior_p


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §4  v2 clip 修復（沿用 train_v3 #3：放寬 \tilde{L} 截斷邊界）                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def apply_clip_override(config: dict) -> None:
    """套用 train_v3 病灶 #3 修復：把 SymNormalize 後的 clip 邊界放寬，避免訊號二值化。"""
    spmv = config.setdefault('laplacian_generation', {}) \
                 .setdefault('spmv_optimization', {})
    old = list(spmv.get('clip_bounds', [-1.0, 1.0]))
    spmv['clip_bounds'] = list(C2v2Tuning.LAPLACIAN_CLIP_BOUNDS)
    print(f"\n-> [Fix #3] \\tilde{{L}} clip bounds: {old} → {spmv['clip_bounds']}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  §5  主流程                                                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def run_random_split(config_path: str = 'configs/dgraph_fin.yaml') -> Dict:
    config = load_config(config_path)
    apply_clip_override(config)

    rs_cfg = config.get('split_strategy', {}).get('random_split', {})
    remove_bg = bool(rs_cfg.get('remove_background_nodes', False))

    print("\n" + "=" * 70)
    print(" DSGLRGBoost — 原論文式隨機切分管線 (Random Split, transductive)")
    print(f" 背景節點: {'移除 (REMOVE, 重現論文 §5.3)' if remove_bg else '保留 (KEEP)'}")
    print("=" * 70)

    # ── §1 資料載入 ────────────────────────────────────────────────────────────
    X_global, y_global, src_arr, dst_arr, edge_ts, npz_path = load_raw_data_static(config)
    total_nodes = config['dataset']['total_nodes']

    # ── §2 切分 + 背景節點處理 + 零洩漏稽核（DSL3b）─────────────────────────────
    split = prepare_random_split(config, y_global, src_arr, dst_arr, edge_ts, npz_path)
    train_idx = split['train_idx']
    val_idx   = split['val_idx']
    test_idx  = split['test_idx']
    src_f, dst_f, ts_f = split['src_f'], split['dst_f'], split['ts_f']

    # ── §3 先驗校準（僅用 train 標籤）─────────────────────────────────────────
    y_train = y_global[train_idx].astype(np.float32)
    y_val   = y_global[val_idx].astype(np.float32)
    y_test  = y_global[test_idx].astype(np.float32)
    calibrate_train_prior(config, y_train)

    # ── §4 自動鑑別特徵剖析（僅用 train 標籤，與 train_v3 一致）──────────────────
    print("\n-> [Auto Profiling] 找出 Top-K 鑑別特徵（僅使用訓練集標籤）...")
    profiler = FeatureDivergenceProfiler(config)
    top_k_indices, _ = profiler.profile_features(X_global[train_idx], y_global[train_idx])
    print(f"   * Top-K 特徵索引: {top_k_indices}")
    yaml_hetero = config.get('domain_rules', {}).get('hetero_anomaly_features', [])
    if not yaml_hetero and top_k_indices:
        config.setdefault('domain_rules', {})['hetero_anomaly_features'] = top_k_indices

    # ── §5 靜態全圖符號鄰接矩陣（單一 \tilde{L} 之來源）─────────────────────────
    csr_static = build_static_signed_graph(
        src_f, dst_f, ts_f, X_global, total_nodes, config
    )

    # ── §6 由靜態圖建構符號拉普拉斯 \tilde{L}（clip #3 已生效）──────────────────
    L_tilde, d_bar = build_signed_laplacian(csr_static, config, label="Static")

    # ── §7 節點級圖特徵萃取（鄰居標籤特徵僅用 train 標籤 → 防洩漏）──────────────
    train_label_mask = np.zeros(total_nodes, dtype=bool)
    train_label_mask[train_idx] = True

    print("\n" + "─" * 60)
    print("[Graph Feature Extraction] 三個分割共用同一張靜態符號圖")
    X_graph_train = extract_graph_features(
        csr_static, train_idx, y_global, train_label_mask, total_nodes, config, label="Train")
    X_graph_val = extract_graph_features(
        csr_static, val_idx, y_global, train_label_mask, total_nodes, config, label="Val")
    X_graph_test = extract_graph_features(
        csr_static, test_idx, y_global, train_label_mask, total_nodes, config, label="Test")

    # 全節點向量化版（供 GlobalGraphUpdateCallback 每輪推論刷新 f_global）
    print("\n" + "─" * 60)
    X_graph_global = extract_graph_features_vectorized(
        csr_static, y_global, train_label_mask, total_nodes, label="Global")

    # ── §8 24 維特徵組裝（17 原始 + 7 符號圖）──────────────────────────────────
    print("\n-> [Feature Concat] 17 + 7 = 24 維")
    X_train_aug  = build_augmented_features(X_global, X_graph_train, train_idx)
    X_val_aug    = build_augmented_features(X_global, X_graph_val,   val_idx)
    X_test_aug   = build_augmented_features(X_global, X_graph_test,  test_idx)
    X_global_aug = np.concatenate([X_global, X_graph_global], axis=1).astype(np.float32)
    print(f"   * train/val/test/global = "
          f"{X_train_aug.shape}/{X_val_aug.shape}/{X_test_aug.shape}/{X_global_aug.shape}")
    del X_graph_global

    # ── §9 訓練（重用 train_v3.train_c2_v2：Focal+Laplacian 客製目標 + λ 暖機）──
    #     active_indices = train_idx，row 順序與 X_train_aug / y_train 嚴格對齊。
    bst, cache_manager = train_c2_v2(
        config, X_train_aug, y_train, X_val_aug, y_val,
        X_global_aug, train_idx.astype(np.int32), L_tilde, total_nodes
    )

    # ── §10 評估（重用 train_v3.evaluate_c2_v2：val 挑 threshold → 套 test）─────
    return evaluate_c2_v2(config, bst, X_val_aug, y_val, X_test_aug, y_test)


# ──────────────────────────────────────────────────────────────────────────────
# 附註：如何切換為「嚴格 inductive」變體
# ──────────────────────────────────────────────────────────────────────────────
#  目前為 transductive（與原論文 GCN/SAGE/TGAT 同框架，公平對照）。若審稿人
#  要求 inductive（連 val/test 的「預測」都不得回流至 train 的拓樸梯度），可：
#    1. 在 §5 之後，建立 train-only 子圖：把 participation_mask 再 AND 上
#       「節點 ∈ train_idx」，重新過濾邊並重建 \tilde{L}（只剩 train↔train 邊）；
#    2. 將 X_global_aug / dglobal / f_global 限制在 train_idx 範圍；
#       GlobalGraphUpdateCallback 改為只推論 train 子集。
#  此變體會明顯弱化拓樸訊號（DGraph 多數 target 靠背景/跨集節點 2-hop 連通），
#  故預設不啟用；如需，告知即可補上對應 callback。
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
