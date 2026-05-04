# utils/evaluate_integrated.py
#
# ════════════════════════════════════════════════════════════════════════════════
# 整合版評估模組：ExtendedMetricsEvaluator ← train_c1 / train_c2
#
# 設計原則
# ─────────────────────────────────────────────────────────────────────────────
#  本模組以「drop-in replacement」的方式，將 train_c1.py::evaluate_c1()
#  與 train_c2.py::evaluate_dsglr_gboost() 升級為使用 ExtendedMetricsEvaluator，
#  同時補足下列論文級評估指標：
#
#    Baseline（舊 MetricsEvaluator）        新增（ExtendedMetricsEvaluator）
#    ──────────────────────────────         ─────────────────────────────────────
#    AUCPR (AP)                              同上，顯式斷言 AUCPR ≡ AP
#    ROC_AUC                                 同上
#    Recall@1% / Recall@5%                   同上（top_k_ratios 可配置）
#    ─                                       Precision / Recall（最佳 F1 閾值下）
#    ─                                       F1 point estimate
#    ─                                       F1 95% CI（percentile bootstrap, n=1000）
#    ─                                       Confusion Matrix (TP / FP / FN / TN)
#
#  閾值策略：val 集 PR 曲線最大 F1 點 → 同步套用至 val + test
#            （嚴格避免在 test 上挑閾值的循環論證）
#
# 工程銜接說明
# ─────────────────────────────────────────────────────────────────────────────
#  C1 差異：XGBoost binary:logistic → bst.predict() 直出機率
#            → 無需 sigmoid 轉換，可直接餵 evaluator
#
#  C2 差異：custom objective (Focal + Laplacian) → bst.predict(output_margin=True)
#            輸出 raw logit → 需手動 sigmoid → 再餵 evaluator
#            這一步已在 train_c2.py::evaluate_dsglr_gboost() 做了，
#            本模組的 evaluate_c2_extended() 保持相同行為，明確標示。
#
#  兩組共用：ExtendedMetricsEvaluator.evaluate(y_val, p_val, y_test, p_test)
#            統一介面，不需分支，降低未來維護負擔。
#
# 使用方式
# ─────────────────────────────────────────────────────────────────────────────
#  在 train_c1.py 中，將 evaluate_c1() 呼叫替換為：
#      from utils.evaluate_integrated import evaluate_c1_extended
#      results = evaluate_c1_extended(config, bst, X_val_aug, y_val, X_test_aug, y_test)
#
#  在 train_c2.py 中，將 evaluate_dsglr_gboost() 呼叫替換為：
#      from utils.evaluate_integrated import evaluate_c2_extended
#      results = evaluate_c2_extended(config, bst, X_global, y_global, val_idx, test_idx)
#
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import xgboost as xgb
from typing import Dict, Any, Optional

from utils.metrics import HardwareProfiler
from utils.metrics_extended import ExtendedMetricsEvaluator


# ══════════════════════════════════════════════════════════════════════════════
# 內部輔助：推論 + 硬體探針（兩組共用邏輯）
# ══════════════════════════════════════════════════════════════════════════════

def _infer_probabilities_c1(
        bst:    xgb.Booster,
        X_val:  np.ndarray,
        X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    C1 推論：binary:logistic → predict() 直接輸出機率 ∈ (0, 1)。
    無需 sigmoid 轉換。

    回傳：(val_prob, test_prob, hw_metrics)
    """
    d_val  = xgb.DMatrix(X_val)
    d_test = xgb.DMatrix(X_test)

    profiler = HardwareProfiler()
    profiler.start()

    best_ntree = bst.best_iteration + 1
    val_prob   = bst.predict(d_val,  iteration_range=(0, best_ntree))
    test_prob  = bst.predict(d_test, iteration_range=(0, best_ntree))

    hw_metrics = profiler.stop()
    return val_prob, test_prob, hw_metrics


def _infer_probabilities_c2(
        bst:      xgb.Booster,
        X_val:    np.ndarray,
        X_test:   np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    C2 推論：custom objective (Focal + Laplacian) → predict(output_margin=True)
    輸出 raw logit → 手動 sigmoid → 機率 ∈ (0, 1)。

    AUCPR 是 ranking-based，sigmoid 為單調遞增，故 ranking 不變、AUCPR 數值相同。
    但 threshold-dependent 指標（Precision / Recall / F1 / Confusion Matrix）
    必須在 probability space 上操作，因此這一步是必要的。

    回傳：(val_prob, test_prob, hw_metrics)
    """
    d_val  = xgb.DMatrix(X_val)
    d_test = xgb.DMatrix(X_test)

    profiler = HardwareProfiler()
    profiler.start()

    best_ntree = bst.best_iteration + 1
    # output_margin=True 明確要求輸出 raw margin (logit)，意圖清晰
    val_logit  = bst.predict(d_val,  iteration_range=(0, best_ntree), output_margin=True)
    test_logit = bst.predict(d_test, iteration_range=(0, best_ntree), output_margin=True)

    # 數值穩定的 sigmoid（clip 防止 exp overflow）
    val_prob  = 1.0 / (1.0 + np.exp(-np.clip(val_logit,  -50.0, 50.0)))
    test_prob = 1.0 / (1.0 + np.exp(-np.clip(test_logit, -50.0, 50.0)))

    hw_metrics = profiler.stop()
    return val_prob, test_prob, hw_metrics


def _build_evaluator(config: dict) -> ExtendedMetricsEvaluator:
    """從 config 讀取 bootstrap 參數，建構 ExtendedMetricsEvaluator。"""
    eval_cfg = config.get('evaluation', {})
    return ExtendedMetricsEvaluator(
        top_k_ratios = tuple(eval_cfg.get('top_k_ratios', [0.01, 0.05])),
        bootstrap_n  = int(eval_cfg.get('bootstrap_n',   1000)),
        ci_alpha     = float(eval_cfg.get('ci_alpha',    0.05)),
        seed         = int(eval_cfg.get('seed',          42)),
    )


def _print_hw_report(hw_metrics: Dict[str, float]) -> None:
    print("\n" + "-" * 60)
    print(" # 硬體資源報告 (Hardware Profiling)")
    print("-" * 60)
    for k, v in hw_metrics.items():
        print(f"  * {k:<18}: {v:.2f} MB")


# ══════════════════════════════════════════════════════════════════════════════
# C1 整合評估函式
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_c1_extended(
        config:  dict,
        bst:     xgb.Booster,
        X_val:   np.ndarray,
        y_val:   np.ndarray,
        X_test:  np.ndarray,
        y_test:  np.ndarray,
) -> Dict[str, Any]:
    """
    C1 完整評估（drop-in replacement for train_c1.evaluate_c1）。

    新增指標：Precision / Recall / F1（point + 95% CI）/ Confusion Matrix。
    閾值：val 集 PR 曲線最佳 F1 點（避免在 test 上選閾值）。

    參數
    ────
    config   : 從 dgraph_fin.yaml 讀取的設定字典
    bst      : 訓練完成的 xgb.Booster（binary:logistic 目標）
    X_val    : 驗證集特徵矩陣（C1 為 24 維增強特徵）
    y_val    : 驗證集標籤（0/1，float32 或 int）
    X_test   : 測試集特徵矩陣
    y_test   : 測試集標籤

    回傳
    ────
    {
      'val':       { AP, AUCPR, ROC_AUC, Precision, Recall, F1,
                     F1_mean_bs, F1_95CI_lo, F1_95CI_hi,
                     TP, FP, FN, TN, Recall@1%, Recall@5%, ... },
      'test':      { 同上 },
      'hw':        { 硬體記憶體統計 },
      'threshold': float,
    }
    """
    print("\n" + "=" * 70)
    print("[C1 Eval Extended] 擴充評估啟動")
    print("=" * 70)

    # ── 資料概況 ──────────────────────────────────────────────────────────────
    for name, y in [('Val', y_val), ('Test', y_test)]:
        n_fraud = int(np.sum(y == 1))
        print(f"-> [{name}] 節點數: {len(y):,} | 詐騙: {n_fraud:,} | "
              f"詐騙率: {n_fraud/len(y)*100:.2f}%")
        if n_fraud == 0:
            print(f"   !! 警告：{name} 集詐騙節點為 0，AUCPR 與 F1 將輸出 0。")

    # ── 推論（C1：binary:logistic 直接輸出機率）──────────────────────────────
    print("\n-> [Inference] 啟動硬體探針，執行推論...")
    val_prob, test_prob, hw_metrics = _infer_probabilities_c1(bst, X_val, X_test)

    # ── 擴充評估 ─────────────────────────────────────────────────────────────
    # 閾值從 val 的 PR 曲線最大 F1 點決定，同步套用到 val + test
    print("\n-> [ExtendedMetrics] 計算擴充指標（含 bootstrap CI，請稍候）...")
    evaluator = _build_evaluator(config)
    results   = evaluator.evaluate(
        y_val   = y_val.astype(np.int8),
        p_val   = val_prob,
        y_test  = y_test.astype(np.int8),
        p_test  = test_prob,
    )

    # ── 列印報告 ─────────────────────────────────────────────────────────────
    ExtendedMetricsEvaluator.print_report(
        results,
        header="效能評估報告 (C1: Signed Graph Features + XGBoost)"
    )
    _print_hw_report(hw_metrics)

    # ── 學術定位摘要 ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" [學術定位] C1 相對於 Baseline A 的增益分析")
    val_r  = results['val']
    test_r = results['test']
    print(f"   AUCPR(Val)       = {val_r['AP']:.4f}")
    print(f"   AUCPR(Test)      = {test_r['AP']:.4f}")
    print(f"   F1(Val,  point)  = {val_r['F1']:.4f}  "
          f"95%CI [{val_r['F1_95CI_lo']:.4f}, {val_r['F1_95CI_hi']:.4f}]")
    print(f"   F1(Test, point)  = {test_r['F1']:.4f}  "
          f"95%CI [{test_r['F1_95CI_lo']:.4f}, {test_r['F1_95CI_hi']:.4f}]")
    print(f"   Threshold        = {results['threshold_value']:.4f} "
          f"(strategy: {results['threshold_strategy']})")
    print(" [下一步] C2 將在此基礎上引入客製化 Focal Loss + Laplacian 正則化。")
    print("=" * 70)

    # ── 組合最終回傳字典（向下相容舊格式 + 新欄位）───────────────────────────
    return {
        'val':       val_r,
        'test':      test_r,
        'hw':        hw_metrics,
        'threshold': results['threshold_value'],
    }


# ══════════════════════════════════════════════════════════════════════════════
# C2 整合評估函式
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_c2_extended(
        config:   dict,
        bst:      xgb.Booster,
        X_global: np.ndarray,
        y_global: np.ndarray,
        val_idx:  np.ndarray,
        test_idx: np.ndarray,
) -> Dict[str, Any]:
    """
    C2 完整評估（drop-in replacement for train_c2.evaluate_dsglr_gboost）。

    C2 的關鍵差異（相對 C1）：
      1. custom objective → bst.predict(output_margin=True) 輸出 raw logit
         → 需手動 sigmoid → 機率，這一步在 _infer_probabilities_c2() 完成。
      2. 特徵仍為原始 17 維（X_global 切片），不是 C1 的 24 維增強特徵。
      3. 閾值策略與 C1 相同：val PR 曲線最佳 F1。

    參數
    ────
    config   : 從 dgraph_fin.yaml 讀取的設定字典
    bst      : 訓練完成的 xgb.Booster（custom Focal+Laplacian 目標）
    X_global : 全局節點特徵矩陣（N, 17）
    y_global : 全局節點標籤
    val_idx  : 驗證集節點索引（由 build_oot_splits 回傳）
    test_idx : 測試集節點索引

    回傳
    ────
    {
      'val':       { AP, AUCPR, ROC_AUC, Precision, Recall, F1,
                     F1_mean_bs, F1_95CI_lo, F1_95CI_hi,
                     TP, FP, FN, TN, Recall@1%, Recall@5%, ... },
      'test':      { 同上 },
      'hw':        { 硬體記憶體統計 },
      'threshold': float,
    }
    """
    print("\n" + "=" * 70)
    print(" [C2 Eval Extended] Stage D：擴充評估啟動")
    print("=" * 70)

    # ── 切出 val / test 標籤 ─────────────────────────────────────────────────
    y_val_true  = y_global[val_idx]
    y_test_true = y_global[test_idx]

    for name, y in [('Val', y_val_true), ('Test', y_test_true)]:
        n_fraud = int(np.sum(y == 1))
        ratio   = n_fraud / len(y) * 100 if len(y) > 0 else 0.0
        print(f"-> [{name}] 節點數: {len(y):,} | 詐騙: {n_fraud:,} ({ratio:.2f}%)")
        if n_fraud == 0:
            print(f"   !! 警告：{name} 集詐騙節點為 0，AUCPR 與 F1 將輸出 0。")

    # ── 推論（C2：custom obj → logit → sigmoid → prob）───────────────────────
    # C2 的目標函數為 Focal Loss + Laplacian 正則化（custom obj），
    # XGBoost 在此模式下 predict() 預設輸出 raw margin（logit），
    # 必須明確呼叫 output_margin=True 並手動 sigmoid 轉換為機率。
    # 注意：AUCPR 為 ranking-based 指標，sigmoid 是單調變換故 AUCPR 數值不受影響；
    #       但 Precision / Recall / F1 / Confusion Matrix 是 threshold-dependent，
    #       必須在 probability space 操作，故此步驟不可省略。
    print("\n-> [Inference] 啟動硬體探針，執行 logit 推論並 sigmoid 轉換...")
    X_val  = X_global[val_idx]
    X_test = X_global[test_idx]
    val_prob, test_prob, hw_metrics = _infer_probabilities_c2(bst, X_val, X_test)

    # ── 擴充評估 ─────────────────────────────────────────────────────────────
    print("\n-> [ExtendedMetrics] 計算擴充指標（含 bootstrap CI，請稍候）...")
    evaluator = _build_evaluator(config)
    results   = evaluator.evaluate(
        y_val   = y_val_true.astype(np.int8),
        p_val   = val_prob,
        y_test  = y_test_true.astype(np.int8),
        p_test  = test_prob,
    )

    # ── 列印報告 ─────────────────────────────────────────────────────────────
    ExtendedMetricsEvaluator.print_report(
        results,
        header="效能評估報告 (C2: Static Signed Laplacian + Custom Focal+Lap Obj)"
    )
    _print_hw_report(hw_metrics)

    # ── 學術定位摘要 ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(" [學術定位] C2 相對於 Baseline A / C1 的比較：")
    val_r  = results['val']
    test_r = results['test']
    print(f"   AUCPR(Val)       = {val_r['AP']:.4f}")
    print(f"   AUCPR(Test)      = {test_r['AP']:.4f}")
    print(f"   F1(Val,  point)  = {val_r['F1']:.4f}  "
          f"95%CI [{val_r['F1_95CI_lo']:.4f}, {val_r['F1_95CI_hi']:.4f}]")
    print(f"   F1(Test, point)  = {test_r['F1']:.4f}  "
          f"95%CI [{test_r['F1_95CI_lo']:.4f}, {test_r['F1_95CI_hi']:.4f}]")
    print(f"   Threshold        = {results['threshold_value']:.4f} "
          f"(strategy: {results['threshold_strategy']})")
    print(" [比較對象] Baseline A（純表格 XGBoost）、C1（+圖結構特徵）")
    print(" [預期]     C2 若 > Baseline A，即可論證『靜態符號圖拓樸正則化』有效，")
    print("            並為 C3（PIT 滑動視窗）提供信心基線。")
    print("=" * 70)

    # ── 組合最終回傳字典（向下相容舊格式 + 新欄位）───────────────────────────
    return {
        'val':       val_r,
        'test':      test_r,
        'hw':        hw_metrics,
        'threshold': results['threshold_value'],
    }
