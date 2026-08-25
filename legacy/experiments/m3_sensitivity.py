"""
experiments/m3_sensitivity.py — M3 雙軸參數敏感度掃描
========================================================
跨 τ_percentile × λ_neg_peak 雙軸 grid sweep。
回答的問題：「DSL Dual 在這個資料集上的天花板在哪裡」。

優化：
  - τ 在外層迴圈：每個 τ 重算邊權重 + 重建 DualChannelEngine（昂貴）
  - λ_neg 在內層迴圈：同一 engine 重用，只換 schedule + objective + trainer
  - 訓練縮短：num_boost_round=400 + early_stopping=40
    （既有 M3 best_round 都在 43~55，沒有犧牲訊號）

輸出：
  - stdout：每個配置的即時報告 + 最終彙整表
  - CSV：outputs/m3_sensitivity_sweep.csv（給論文 supplementary 用）

執行：
    python -m experiments.m3_sensitivity
    python -m experiments.m3_sensitivity --quick   # 只跑 τ=20 的單行
"""

import os
import sys
import csv
import argparse
from typing import List, Dict, Any, Optional

import numpy as np

from experiments.data_pipeline import DataPipeline
from models.DS62_engine_dual import DualChannelEngine
from models.DS72_edge_inference_cosine import FeatureCosineInferrer
from models.DS80_losses import WeightedBinaryCrossEntropy
from models.DS83_objective_dual import DualChannelDSLObjective
from models.DS92_trainer_dsl_dual import DSLDualTrainer
from utils.DS51_evaluation import evaluate_full
from utils.DS52_schedules import LinearWarmupSchedule, LinearGrowthSchedule


# ── 預設掃描格點 ─────────────────────────────────────────────────────
DEFAULT_TAUS         = [10, 20, 30]
DEFAULT_LAMBDA_NEGS  = [5e-3, 1e-2, 5e-2, 1e-1, 5e-1, 1.0]
DEFAULT_LAMBDA_POS   = 1e-3
DEFAULT_ALPHA        = 4.0


def _make_engine_for_tau(pipe: DataPipeline, tau: float, alpha: float):
    """
    建構特定 τ 下的 weights + engine（昂貴）。
    Returns: (engine, weights, inferrer_report_dict)
    """
    inferrer = FeatureCosineInferrer(
        edge_rows        = pipe.edge_rows,
        edge_cols        = pipe.edge_cols,
        raw_features     = pipe.X_raw_for_edges,
        labels           = pipe.labels,
        node_birth_times = pipe.node_birth_times,
        train_end        = pipe.config['temporal_splits']['train_end'],
        tau_percentile   = tau,
        alpha            = alpha,
        label_neg_value  = -1.0,
        label_pos_value  = +1.0,
    )
    weights = inferrer.infer()
    report  = inferrer.report(weights)

    engine = DualChannelEngine(
        row_indices=pipe.edge_rows,
        col_indices=pipe.edge_cols,
        weights=weights,
        num_nodes=pipe.num_nodes,
        epsilon=1e-8,
        symmetrize=True,
    )
    return engine, weights, report


def _train_one(
    pipe: DataPipeline,
    engine: DualChannelEngine,
    lambda_pos_peak: float,
    lambda_neg_peak: float,
    num_boost_round: int = 400,
    early_stopping: int  = 40,
) -> Dict[str, Any]:
    """
    在已建好的 engine 上跑一次完整訓練 + 評估。
    呼叫前請先 engine.reset_ema_cache()。
    """
    engine.reset_ema_cache()

    objective = DualChannelDSLObjective(
        engine              = engine,
        train_node_indices  = pipe.train_node_indices,
        base_loss           = WeightedBinaryCrossEntropy(pos_weight=78.0),
        lambda_pos_schedule = LinearWarmupSchedule(peak=lambda_pos_peak, warmup_steps=100),
        lambda_neg_schedule = LinearWarmupSchedule(peak=lambda_neg_peak, warmup_steps=100),
        ema_alpha_schedule  = LinearGrowthSchedule(start=0.3, growth_rate=0.012, ceiling=0.9),
    )

    trainer = DSLDualTrainer(
        objective             = objective,
        num_boost_round       = num_boost_round,
        early_stopping_rounds = early_stopping,
        log_period            = 200,   # 不要每 50 輪都印（sweep 期間太吵）
        label                 = f"sweep λn={lambda_neg_peak:g}",
    )
    trainer.train(pipe.X_train, pipe.y_train, pipe.X_val, pipe.y_val)

    preds_val  = trainer.predict_proba(pipe.X_val)
    preds_test = trainer.predict_proba(pipe.X_test)
    m_val  = evaluate_full('val',  pipe.y_val,  preds_val,  threshold=None,    verbose=False)
    m_test = evaluate_full('test', pipe.y_test, preds_test, threshold=m_val['threshold'], verbose=False)

    return {
        'val_AP':     m_val['AP'],
        'val_AUC':    m_val['ROC_AUC'],
        'test_AP':    m_test['AP'],
        'test_AUC':   m_test['ROC_AUC'],
        'test_F1':    m_test['F1_point'],
        'best_round': trainer.best_iteration,
    }


def run_sweep(
    pipe: Optional[DataPipeline] = None,
    taus: List[float]            = DEFAULT_TAUS,
    lambda_negs: List[float]     = DEFAULT_LAMBDA_NEGS,
    lambda_pos_peak: float       = DEFAULT_LAMBDA_POS,
    alpha: float                 = DEFAULT_ALPHA,
    num_boost_round: int         = 400,
    early_stopping: int          = 40,
    output_csv: Optional[str]    = 'outputs/m3_sensitivity_sweep.csv',
) -> List[Dict[str, Any]]:
    """執行雙軸掃描；回傳每個配置的結果字典 list。"""
    if pipe is None:
        pipe = DataPipeline().load()

    print(f"\n{'═'*80}")
    print(f"  M3 Sensitivity Sweep")
    print(f"{'═'*80}")
    print(f"  τ_percentiles : {taus}")
    print(f"  λ_neg_peaks   : {lambda_negs}")
    print(f"  λ_pos_peak    : {lambda_pos_peak:g}  (固定)")
    print(f"  alpha (tanh)  : {alpha}             (固定)")
    print(f"  總配置數      : {len(taus) * len(lambda_negs)}")

    results: List[Dict[str, Any]] = []
    total   = len(taus) * len(lambda_negs)
    idx     = 0

    for tau in taus:
        # ── 外層：每個 τ 重建 engine（昂貴一次） ─────────────────
        print(f"\n{'─'*80}\n  建構 τ={tau} 的 engine + edge weights")
        print(f"{'─'*80}")
        engine, weights, infer_report = _make_engine_for_tau(pipe, tau, alpha)
        neg_ratio = float((weights < 0).mean())
        engine_diag = engine.diagnostics()
        print(f"  neg_ratio={neg_ratio:.3f}  "
              f"isolated_pos={engine_diag['isolated_pos']:,}  "
              f"isolated_neg={engine_diag['isolated_neg']:,}")

        for lambda_neg in lambda_negs:
            idx += 1
            print(f"\n  [{idx}/{total}] τ={tau:>4}  λ_neg={lambda_neg:>8.2e}", flush=True)

            metrics = _train_one(
                pipe, engine,
                lambda_pos_peak=lambda_pos_peak,
                lambda_neg_peak=lambda_neg,
                num_boost_round=num_boost_round,
                early_stopping=early_stopping,
            )

            row = {
                'tau':              tau,
                'lambda_pos_peak':  lambda_pos_peak,
                'lambda_neg_peak':  lambda_neg,
                'neg_ratio':        neg_ratio,
                'isolated_neg':     engine_diag['isolated_neg'],
                **metrics,
            }
            results.append(row)

            print(f"      val_AP={metrics['val_AP']:.4f}  "
                  f"test_AP={metrics['test_AP']:.4f}  "
                  f"test_AUC={metrics['test_AUC']:.4f}  "
                  f"best={metrics['best_round']:>3}")

    # ── 彙整表 ─────────────────────────────────────────────────────
    _print_summary(results)

    # ── CSV ──────────────────────────────────────────────────────
    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\n  CSV saved: {output_csv}")

    return results


def _print_summary(results: List[Dict[str, Any]]) -> None:
    """雙軸表格化輸出 + 最佳配置標記。"""
    print(f"\n\n{'═'*80}")
    print(f"  M3 Sensitivity Sweep — 完整結果")
    print(f"{'═'*80}")
    print(f"  {'τ':>4} {'λ_neg':>10} {'val_AP':>8} {'test_AP':>8} "
          f"{'test_AUC':>9} {'test_F1':>8} {'best_rd':>7} {'neg%':>6}")
    print(f"  {'─'*4} {'─'*10} {'─'*8} {'─'*8} {'─'*9} {'─'*8} {'─'*7} {'─'*6}")

    best_val_idx = max(range(len(results)), key=lambda i: results[i]['val_AP'])
    best_test_idx = max(range(len(results)), key=lambda i: results[i]['test_AP'])

    for i, r in enumerate(results):
        markers = []
        if i == best_val_idx:  markers.append('★val')
        if i == best_test_idx: markers.append('★test')
        marker_str = '  ' + ' '.join(markers) if markers else ''
        print(f"  {r['tau']:>4} {r['lambda_neg_peak']:>10.2e} "
              f"{r['val_AP']:>8.4f} {r['test_AP']:>8.4f} "
              f"{r['test_AUC']:>9.4f} {r['test_F1']:>8.4f} "
              f"{r['best_round']:>7} {r['neg_ratio']*100:>5.1f}%{marker_str}")

    # 比較對舊 M3 / Baseline 的相對位置
    best_val  = results[best_val_idx]
    best_test = results[best_test_idx]
    print(f"\n  Best by val_AP : τ={best_val['tau']}  λ_neg={best_val['lambda_neg_peak']:.2e}")
    print(f"                   val_AP={best_val['val_AP']:.4f}  "
          f"test_AP={best_val['test_AP']:.4f}  test_AUC={best_val['test_AUC']:.4f}")
    print(f"  Best by test_AP: τ={best_test['tau']}  λ_neg={best_test['lambda_neg_peak']:.2e}")
    print(f"                   val_AP={best_test['val_AP']:.4f}  "
          f"test_AP={best_test['test_AP']:.4f}  test_AUC={best_test['test_AUC']:.4f}")

    # 之前的 baseline 數字（M0=0.0446, M2=0.0448, M3_orig=0.0450）
    print(f"\n  參考點：M0={0.0446:.4f}  M2={0.0448:.4f}  M3_orig={0.0450:.4f}")
    print(f"  最佳 Δ vs M0    = {best_test['test_AP'] - 0.0446:+.4f}")
    print(f"  最佳 Δ vs M3_orig = {best_test['test_AP'] - 0.0450:+.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true',
                        help='只跑 τ=20 一個外層（6 個配置 vs 18）')
    parser.add_argument('--num-boost-round', type=int, default=400)
    parser.add_argument('--early-stopping', type=int, default=40)
    parser.add_argument('--output-csv', type=str,
                        default='outputs/m3_sensitivity_sweep.csv')
    args = parser.parse_args()

    taus = [20] if args.quick else DEFAULT_TAUS
    run_sweep(
        taus=taus,
        num_boost_round=args.num_boost_round,
        early_stopping=args.early_stopping,
        output_csv=args.output_csv,
    )


if __name__ == '__main__':
    main()
