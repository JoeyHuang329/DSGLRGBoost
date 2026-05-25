"""
experiments/m3_dsl_dual.py — DSL Dual-Channel + Feature-inferred Negative Edges (M3)
======================================================================================
- 邊權重來源：FeatureCosineInferrer（cosine + 動態 τ + label 覆寫）
- 引擎：DualChannelEngine（正負邊獨立度數歸一化）
- 損失：WeightedBinaryCrossEntropy
- 排程：λ_pos peak=1e-3、λ_neg peak=5e-3（負通道放大 5×）

執行：
    python -m experiments.m3_dsl_dual
"""

from experiments.data_pipeline import DataPipeline
from models.DS62_engine_dual import DualChannelEngine
from models.DS72_edge_inference_cosine import FeatureCosineInferrer
from models.DS80_losses import WeightedBinaryCrossEntropy
from models.DS83_objective_dual import DualChannelDSLObjective
from models.DS92_trainer_dsl_dual import DSLDualTrainer
from utils.DS51_evaluation import evaluate_full
from utils.DS52_schedules import LinearWarmupSchedule, LinearGrowthSchedule


def run(pipe: DataPipeline = None, tau_percentile: float = 20.0, alpha: float = 4.0,
        lambda_pos_peak: float = 1e-3, lambda_neg_peak: float = 5e-3) -> dict:
    if pipe is None:
        pipe = DataPipeline().load()

    # ── (1) 推斷邊權重（cosine + dynamic τ + label 覆寫） ──────────
    inferrer = FeatureCosineInferrer(
        edge_rows        = pipe.edge_rows,
        edge_cols        = pipe.edge_cols,
        raw_features     = pipe.X_raw_for_edges,
        labels           = pipe.labels,
        node_birth_times = pipe.node_birth_times,
        train_end        = pipe.config['temporal_splits']['train_end'],
        tau_percentile   = tau_percentile,
        alpha            = alpha,
        label_neg_value  = -1.0,
        label_pos_value  = +1.0,
    )
    weights = inferrer.infer()
    inferrer.print_report(weights)

    # ── (2) 建雙通道引擎 ───────────────────────────────────────────
    engine = DualChannelEngine(
        row_indices=pipe.edge_rows,
        col_indices=pipe.edge_cols,
        weights=weights,
        num_nodes=pipe.num_nodes,
        epsilon=1e-8,
        symmetrize=True,
    )
    print(f"\n[Engine] {engine.diagnostics()}")

    # ── (3) Schedules + Loss + Objective ──────────────────────────
    lambda_pos_sched = LinearWarmupSchedule(peak=lambda_pos_peak, warmup_steps=100)
    lambda_neg_sched = LinearWarmupSchedule(peak=lambda_neg_peak, warmup_steps=100)
    ema_alpha_sched  = LinearGrowthSchedule(start=0.3, growth_rate=0.012, ceiling=0.9)
    base_loss        = WeightedBinaryCrossEntropy(pos_weight=78.0)

    print(f"\n[Schedules] λ_pos: {lambda_pos_sched.describe()}")
    print(f"            λ_neg: {lambda_neg_sched.describe()}")
    print(f"            EMA α: {ema_alpha_sched.describe()}")

    objective = DualChannelDSLObjective(
        engine              = engine,
        train_node_indices  = pipe.train_node_indices,
        base_loss           = base_loss,
        lambda_pos_schedule = lambda_pos_sched,
        lambda_neg_schedule = lambda_neg_sched,
        ema_alpha_schedule  = ema_alpha_sched,
    )

    # ── (4) 訓練 ──────────────────────────────────────────────────
    trainer = DSLDualTrainer(
        objective=objective,
        num_boost_round=800,
        early_stopping_rounds=50,
        log_period=50,
        label="M3-DualSimNeg",
    )
    trainer.train(pipe.X_train, pipe.y_train, pipe.X_val, pipe.y_val)

    # ── (5) 評估 ──────────────────────────────────────────────────
    preds_train = trainer.predict_proba(pipe.X_train)
    preds_val   = trainer.predict_proba(pipe.X_val)
    preds_test  = trainer.predict_proba(pipe.X_test)

    print(f"\n{'═'*70}")
    print(f"  M3 DSL (Dual + Sim Neg) 完整評估報表 (best_round={trainer.best_iteration})")
    print(f"{'═'*70}")

    metrics_val   = evaluate_full('val',   pipe.y_val,   preds_val,   threshold=None)
    thr           = metrics_val['threshold']
    metrics_train = evaluate_full('train', pipe.y_train, preds_train, threshold=thr)
    metrics_test  = evaluate_full('test',  pipe.y_test,  preds_test,  threshold=thr)

    print(f"\n  best_round  = {trainer.best_iteration}")
    print(f"  best_val_AP = {metrics_val['AP']:.4f}")

    return {
        'model':   trainer.model,
        'trainer': trainer,
        'engine':  engine,
        'val':     metrics_val,
        'train':   metrics_train,
        'test':    metrics_test,
    }


if __name__ == '__main__':
    run()
