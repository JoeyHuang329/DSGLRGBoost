# 檔案位置： ./models/baselines/tabular_xgboost.py
#
# ════════════════════════════════════════════════════════════════════════════════
# 11.3 基準對照 A：純表格王者模型實證 (Pure Tabular XGBoost Baseline)
# ════════════════════════════════════════════════════════════════════════════════
#
# 工程設計原則
# ────────────
# 1. 資料切分邏輯與 train.py 完全對齊：
#    - 使用相同的 _derive_node_birth_times() 推算 node birth time
#    - 使用相同的 temporal_splits 設定（warmup_end / train_end / val_end / test_end）
#    - 使用相同的 is_labeled（只評估 label ∈ {0, 1} 的節點）
#
# 2. 絕對禁止任何圖拓樸資訊介入：
#    - 不載入邊界資料用於特徵工程
#    - 不掛載 LaplacianObjectiveWrapper 或任何客製化目標函數
#    - 訓練資料僅使用原始 17 維孤立節點特徵 X
#
# 3. 公平性保障：
#    - scale_pos_weight 補償類別不平衡（等效於 Focal Loss 的 alpha 作用）
#    - Early Stopping 以 Val AUCPR 為準則，防止過擬合
#    - 使用 ExtendedMetricsEvaluator 計算完整論文級指標組合
#
# 4. 評估指標升級（v2：整合 metrics_extended）
#    舊版（MetricsEvaluator）  →  新版（ExtendedMetricsEvaluator）
#    ─────────────────────────    ────────────────────────────────────────
#    AUCPR / ROC_AUC               同上
#    Recall@1% / Recall@5%         同上
#    ─                             Precision / Recall（最佳 F1 閾值下）
#    ─                             F1 point estimate
#    ─                             F1 95% CI（percentile bootstrap, n=1000）
#    ─                             Confusion Matrix（TP / FP / FN / TN）
#
#    閾值策略：val 集 PR 曲線最大 F1 點 → 同步套用至 val + test
#              （嚴格避免在 test 上選閾值的循環論證）
#
# 目的
# ────
# 記錄「僅依賴 17 維孤立特徵」的各項指標上限，作為後續評估圖拓樸正則化帶來
# 增益的底線（Ablation Study: w/o Graph）。
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
import time
import os
import sys
from typing import Tuple, Dict, Any

# ─── 共用工具 ─────────────────────────────────────────────────────────────────
# 確保無論從專案根目錄或 models/baselines/ 執行，import 路徑都正確
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from utils.metrics import HardwareProfiler
from utils.metrics_extended import ExtendedMetricsEvaluator


# ══════════════════════════════════════════════════════════════════════════════
# 輔助函式（與 train.py 完全對齊）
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
    """
    從邊界時間戳記推算每個節點的 birth time（首次出現在任意邊的時間戳）。
    與 train.py 邏輯完全一致，確保切分結果可重現且互相對齊。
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
    print(f"   * 孤立節點 (birth time={warmup_placeholder}): {np.sum(isolated_mask):,}")
    print(f"   * 有效節點: {np.sum(~isolated_mask):,}")

    return node_birth_times


def load_raw_data(config: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    從 dgraphfin.npz 載入原始資料，並推算 node_birth_times。
    回傳: (X_global, y_global, node_birth_times, src_arr, dst_arr)
    """
    npz_path    = config.get('dataset', {}).get('raw_data_path', 'data/raw/dgraphfin.npz')
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)
    warmup_end  = config['temporal_splits']['warmup_end']

    print(f"-> [Memory] 載入資料：{npz_path}")
    t0 = time.perf_counter()
    with np.load(npz_path) as data:
        X_raw               = data['x'].astype(np.float32)   # float32 節省記憶體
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
        warmup_placeholder=warmup_end  # 孤立節點 = warmup_end，確保被 OOT 過濾
    )

    return X_raw, y_raw, node_birth_times, src_arr, dst_arr


def build_oot_splits(
        config:           dict,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    依照與 train.py 完全相同的 temporal_splits 設定，產生 Train / Val / Test 節點索引。

    切分定義
    --------
    Train : warmup_end < birth_time <= train_end  且 label ∈ {0, 1}
    Val   : train_end  < birth_time <= val_end    且 label ∈ {0, 1}
    Test  : val_end    < birth_time <= test_end   且 label ∈ {0, 1}

    注意：unlabeled 節點（label=2/3/...）全部排除在訓練與評估之外。
    """
    warmup_end = config['temporal_splits']['warmup_end']
    train_end  = config['temporal_splits']['train_end']
    val_end    = config['temporal_splits']['val_end']
    test_end   = config['temporal_splits']['test_end']

    is_labeled = np.isin(y_global, [0, 1])

    train_mask = is_labeled & (node_birth_times > warmup_end) & (node_birth_times <= train_end)
    val_mask   = is_labeled & (node_birth_times > train_end)  & (node_birth_times <= val_end)
    test_mask  = is_labeled & (node_birth_times > val_end)    & (node_birth_times <= test_end)

    train_idx = np.where(train_mask)[0]
    val_idx   = np.where(val_mask)[0]
    test_idx  = np.where(test_mask)[0]

    return train_idx, val_idx, test_idx


def _print_split_summary(
        y_global:  np.ndarray,
        train_idx: np.ndarray,
        val_idx:   np.ndarray,
        test_idx:  np.ndarray) -> None:
    """印出 Train / Val / Test 的節點數量與詐騙比例。"""
    def _fmt(name, idx):
        y = y_global[idx]
        n_fraud = int(np.sum(y == 1))
        ratio   = n_fraud / len(idx) * 100 if len(idx) > 0 else 0
        print(f"   * {name:<6}: {len(idx):>9,} 節點 | 詐騙: {n_fraud:>6,} ({ratio:.2f}%)")

    print("\n-> [Split Summary] OOT 切分結果（與 train.py 對齊）：")
    _fmt("Train", train_idx)
    _fmt("Val",   val_idx)
    _fmt("Test",  test_idx)


# ══════════════════════════════════════════════════════════════════════════════
# 核心訓練邏輯（不變動）
# ══════════════════════════════════════════════════════════════════════════════

def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    """
    計算 XGBoost 的 scale_pos_weight：負類數量 / 正類數量。
    用於補償極端類別不平衡，等效功能類似 Focal Loss 的 alpha 參數。
    """
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    if n_pos == 0:
        raise ValueError("訓練集中詐騙節點數為 0，無法計算 scale_pos_weight。")
    spw = n_neg / n_pos
    print(f"   * 負類 (正常): {n_neg:,} | 正類 (詐騙): {n_pos:,}")
    print(f"   * scale_pos_weight = {spw:.2f}  (≈ {n_neg}/{n_pos})")
    return spw


def train_baseline(
        config:    dict,
        X_global:  np.ndarray,
        y_global:  np.ndarray,
        train_idx: np.ndarray,
        val_idx:   np.ndarray) -> xgb.Booster:
    """
    訓練純表格 XGBoost。

    禁止事項
    --------
    - 不使用 LaplacianObjectiveWrapper 或任何客製化目標函數
    - 不引入任何圖拓樸特徵（度數、鄰居統計等）
    - 輸入僅為原始 17 維節點特徵 X

    超參數設計
    ----------
    - 目標函數：binary:logistic（原生二元交叉熵，等效 logistic regression loss）
    - 類別不平衡：scale_pos_weight（補償詐騙樣本稀少）
    - Early Stopping：以 Val AUCPR 為準則（監控 aucpr，等效 average_precision_score）
    - eval_metric：aucpr（XGBoost 原生支援，計算 Precision-Recall AUC）
    """
    print("\n" + "=" * 70)
    print("[Baseline Train] 純表格 XGBoost 訓練啟動")
    print("=" * 70)

    X_train = X_global[train_idx]
    y_train = y_global[train_idx].astype(np.float32)
    X_val   = X_global[val_idx]
    y_val   = y_global[val_idx].astype(np.float32)

    print(f"\n-> [Data] 訓練集形狀: X={X_train.shape}, y={y_train.shape}")
    print(f"-> [Data] 驗證集形狀: X={X_val.shape}, y={y_val.shape}")
    print(f"\n-> [Class Balance] 計算 scale_pos_weight...")
    spw = compute_scale_pos_weight(y_train)

    # ─── DMatrix 建構 ─────────────────────────────────────────────────────────
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval   = xgb.DMatrix(X_val,   label=y_val)

    # ─── 超參數設定 ───────────────────────────────────────────────────────────
    model_cfg = config.get('model', {})
    baseline_cfg = config.get('baseline_xgboost', {})

    params = {
        # 基礎架構
        'tree_method':       'hist',          # CPU 直方圖加速，與 train.py 一致
        'max_depth':         baseline_cfg.get('max_depth',       model_cfg.get('max_depth', 6)),
        'learning_rate':     baseline_cfg.get('learning_rate',   model_cfg.get('learning_rate', 0.05)),
        'n_estimators':      baseline_cfg.get('n_estimators',    500),
        'subsample':         baseline_cfg.get('subsample',       0.8),
        'colsample_bytree':  baseline_cfg.get('colsample_bytree', 0.8),
        'min_child_weight':  baseline_cfg.get('min_child_weight', 5),
        'reg_alpha':         baseline_cfg.get('reg_alpha',       0.1),
        'reg_lambda':        baseline_cfg.get('reg_lambda',      1.0),

        # 目標函數（純原生 logistic，禁止使用任何客製化 obj）
        'objective':         'binary:logistic',
        'eval_metric':       'aucpr',          # Precision-Recall AUC，對應 AUCPR

        # 類別不平衡補償
        'scale_pos_weight':  spw,

        # 系統
        'verbosity':         0,
        'seed':              42,
    }

    num_boost_round       = baseline_cfg.get('num_boost_round',       500)
    early_stopping_rounds = baseline_cfg.get('early_stopping_rounds',  30)

    print(f"\n-> [Params]")
    for k, v in params.items():
        if k != 'scale_pos_weight':
            print(f"   * {k:<22}: {v}")
        else:
            print(f"   * {k:<22}: {v:.2f}")
    print(f"   * num_boost_round      : {num_boost_round}")
    print(f"   * early_stopping_rounds: {early_stopping_rounds}")

    # ─── 訓練 ─────────────────────────────────────────────────────────────────
    print(f"\n-> [Training] 啟動訓練（最多 {num_boost_round} 棵樹）...")
    t_train_start = time.perf_counter()

    evals_result = {}
    bst = xgb.train(
        params                = params,
        dtrain                = dtrain,
        num_boost_round       = num_boost_round,
        evals                 = [(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds = early_stopping_rounds,
        evals_result          = evals_result,
        verbose_eval          = 50,    # 每 50 棵樹印一次進度
    )

    train_elapsed = time.perf_counter() - t_train_start
    best_round    = bst.best_iteration + 1
    best_val_aucpr = evals_result['val']['aucpr'][bst.best_iteration]

    print(f"\n-> [Training Done] 耗時: {train_elapsed:.2f} 秒")
    print(f"   * 最佳迭代輪數 (Best Round)     : {best_round}")
    print(f"   * 最佳 Val AUCPR (XGBoost 原生) : {best_val_aucpr:.4f}")

    return bst


# ══════════════════════════════════════════════════════════════════════════════
# 評估函式（升級至 ExtendedMetricsEvaluator）
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_baseline(
        config:    dict,
        bst:       xgb.Booster,
        X_global:  np.ndarray,
        y_global:  np.ndarray,
        val_idx:   np.ndarray,
        test_idx:  np.ndarray) -> Dict[str, Any]:
    """
    使用 ExtendedMetricsEvaluator 計算完整論文級評估指標。

    相較舊版 evaluate_baseline（MetricsEvaluator）新增：
      - Precision / Recall（在 val PR 曲線最佳 F1 閾值下）
      - F1 point estimate
      - F1 95% CI（percentile bootstrap, n_iter=1000）
      - Confusion Matrix（TP / FP / FN / TN）

    閾值策略
    --------
    閾值由 val 集 PR 曲線最大 F1 點決定，再套用至 val + test。
    此為高度不平衡分類的標準協議——嚴格避免在 test 上選閾值的循環論證。

    推論說明
    --------
    binary:logistic 目標函數下，bst.predict() 直接輸出機率 ∈ (0, 1)，
    無需 sigmoid 轉換（此點與 C2 的 custom obj 不同）。

    回傳
    ----
    {
      'val':       { AP, AUCPR, ROC_AUC, Precision, Recall, F1,
                     F1_mean_bs, F1_95CI_lo, F1_95CI_hi,
                     TP, FP, FN, TN, Recall@1%, Recall@5% },
      'test':      { 同上 },
      'hw':        { 硬體記憶體統計 },
      'threshold': float,   ← val PR 曲線最佳 F1 閾值
    }
    """
    print("\n" + "=" * 70)
    print("[Baseline Eval Extended] 純表格 XGBoost 擴充評估啟動")
    print("=" * 70)

    y_val_true  = y_global[val_idx]
    y_test_true = y_global[test_idx]

    # ── 防呆：若詐騙節點為 0 提前警告 ────────────────────────────────────────
    for name, y in [('Val', y_val_true), ('Test', y_test_true)]:
        n_fraud = int(np.sum(y == 1))
        print(f"-> [{name}] 節點數: {len(y):,} | 詐騙: {n_fraud:,} | "
              f"詐騙率: {n_fraud/len(y)*100:.2f}%")
        if n_fraud == 0:
            print(f"   !! 警告：{name} 集詐騙節點為 0，AUCPR 與 F1 將輸出 0。")

    # ── 推論 ─────────────────────────────────────────────────────────────────
    # binary:logistic → predict() 直接輸出機率，無需 sigmoid 轉換
    d_val  = xgb.DMatrix(X_global[val_idx])
    d_test = xgb.DMatrix(X_global[test_idx])

    print(f"\n-> [Inference] 啟動硬體探針，執行純表格推論...")
    profiler = HardwareProfiler()
    profiler.start()

    best_ntree = bst.best_iteration + 1
    val_prob   = bst.predict(d_val,  iteration_range=(0, best_ntree))
    test_prob  = bst.predict(d_test, iteration_range=(0, best_ntree))

    hw_metrics = profiler.stop()

    # ── 擴充指標計算 ─────────────────────────────────────────────────────────
    # 從 config 讀取 bootstrap 設定（若無則使用合理預設值）
    eval_cfg = config.get('evaluation', {})
    evaluator = ExtendedMetricsEvaluator(
        top_k_ratios = tuple(eval_cfg.get('top_k_ratios', [0.01, 0.05])),
        bootstrap_n  = int(eval_cfg.get('bootstrap_n',   1000)),
        ci_alpha     = float(eval_cfg.get('ci_alpha',    0.05)),
        seed         = int(eval_cfg.get('seed',          42)),
    )

    print("\n-> [ExtendedMetrics] 計算擴充指標（含 bootstrap CI，請稍候）...")
    results = evaluator.evaluate(
        y_val   = y_val_true.astype(np.int8),
        p_val   = val_prob,
        y_test  = y_test_true.astype(np.int8),
        p_test  = test_prob,
    )

    val_r  = results['val']
    test_r = results['test']
    thr    = results['threshold_value']

    # ── 列印報告（使用 ExtendedMetricsEvaluator 的標準格式）─────────────────
    ExtendedMetricsEvaluator.print_report(
        results,
        header="效能評估報告 (Baseline A: Pure Tabular XGBoost)"
    )

    # ── 硬體資源報告 ─────────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print(" # 硬體資源吃載報告 (Hardware Profiling)")
    print("-" * 60)
    for k, v in hw_metrics.items():
        print(f"  * {k:<18}: {v:.2f} MB")

    # ── 學術定位摘要 ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" [學術定位] 此結果為 Ablation Study 底線：")
    print(f"   AUCPR(Val)       = {val_r['AP']:.4f}  ← 純 17 維孤立特徵的 AUCPR 上限")
    print(f"   AUCPR(Test)      = {test_r['AP']:.4f}  ← 圖拓樸正則化的 AUCPR 對照基準")
    print(f"   F1(Val,  point)  = {val_r['F1']:.4f}  "
          f"95%CI [{val_r['F1_95CI_lo']:.4f}, {val_r['F1_95CI_hi']:.4f}]")
    print(f"   F1(Test, point)  = {test_r['F1']:.4f}  "
          f"95%CI [{test_r['F1_95CI_lo']:.4f}, {test_r['F1_95CI_hi']:.4f}]")
    print(f"   Threshold        = {thr:.4f}  (strategy: {results['threshold_strategy']})")
    print(" [下一步] DSLRGBoost 的各項指標若超過此值，即可論證圖資訊帶來顯著增益。")
    print("=" * 70)

    return {
        'val':       val_r,
        'test':      test_r,
        'hw':        hw_metrics,
        'threshold': thr,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 主程式入口
# ══════════════════════════════════════════════════════════════════════════════

def run_baseline(config_path: str = 'configs/dgraph_fin.yaml') -> Dict:
    """
    完整執行 Baseline A（純表格 XGBoost）並回傳評估結果字典。
    可被外部呼叫（例如從根目錄的 ablation_runner.py 集中管理）。
    """
    config = load_config(config_path)

    print("\n" + "=" * 70)
    print(" Baseline A：純表格 XGBoost (Pure Tabular Baseline)")
    print(" 定位：證明 17 維孤立特徵面對 95.03% 偽裝時的極限")
    print("=" * 70)

    # ─── 資料載入 ─────────────────────────────────────────────────────────────
    X_global, y_global, node_birth_times, _, _ = load_raw_data(config)

    # ─── OOT 切分（與 train.py 完全對齊）─────────────────────────────────────
    train_idx, val_idx, test_idx = build_oot_splits(config, y_global, node_birth_times)
    _print_split_summary(y_global, train_idx, val_idx, test_idx)

    # ─── 訓練 ─────────────────────────────────────────────────────────────────
    bst = train_baseline(config, X_global, y_global, train_idx, val_idx)

    # ─── 評估 ─────────────────────────────────────────────────────────────────
    results = evaluate_baseline(
        config, bst, X_global, y_global, val_idx, test_idx
    )

    return results


if __name__ == '__main__':
    # 支援從專案根目錄執行：python3 models/baselines/tabular_xgboost.py
    # 也支援從 models/baselines/ 目錄執行：python3 tabular_xgboost.py
    config_candidates = [
        'configs/dgraph_fin.yaml',
        '../../configs/dgraph_fin.yaml',
    ]
    cfg_path = next((p for p in config_candidates if os.path.exists(p)), None)
    if cfg_path is None:
        print("!! 找不到 configs/dgraph_fin.yaml，請從專案根目錄執行。")
        sys.exit(1)

    run_baseline(config_path=cfg_path)
