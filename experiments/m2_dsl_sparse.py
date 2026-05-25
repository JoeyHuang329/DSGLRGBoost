"""
experiments/m2_dsl_sparse.py — DSL Single-Channel + Sparse Signed Edges (M2)
=============================================================================
- 邊權重來源：LabelBasedInferrer（純 label 跨類別 → -1）
- 引擎：SingleChannelEngine
- 損失：WeightedBinaryCrossEntropy
- 排程：λ LinearWarmup peak=1e-3 / EMA α LinearGrowth

執行：
    python -m experiments.m2_dsl_sparse
"""

from experiments.data_pipeline import DataPipeline
from models.DS61_engine_single import SingleChannelEngine
from models.DS71_edge_inference_label import LabelBasedInferrer
from models.DS80_losses import WeightedBinaryCrossEntropy
from models.DS82_objective_single import SingleChannelDSLObjective
from models.DS91_trainer_dsl import DSLTrainer
from utils.DS51_evaluation import evaluate_full
from utils.DS52_schedules import LinearWarmupSchedule, LinearGrowthSchedule


def run(pipe: DataPipeline = None) -> dict:
    if pipe is None:
        pipe = DataPipeline().load()

    # ── (1) 推斷邊權重 ────────────────────────────────────────────
    inferrer = LabelBasedInferrer(
        edge_rows        = pipe.edge_rows,
        edge_cols        = pipe.edge_cols,
        labels           = pipe.labels,
        node_birth_times = pipe.node_birth_times,
        train_end        = pipe.config['temporal_splits']['train_end'],
        pos_value        = +1.0,
        neg_value        = -1.0,
        default_value    = +1.0,
    )
    weights = inferrer.infer()
    inferrer.print_report(weights)

    # ── (2) 建單通道引擎 ───────────────────────────────────────────
    engine = SingleChannelEngine(
        row_indices=pipe.edge_rows,
        col_indices=pipe.edge_cols,
        weights=weights,
        num_nodes=pipe.num_nodes,
        epsilon=1e-8,
        symmetrize=True,
    )
    print(f"\n[Engine] {engine.diagnostics()}")

    # ── (3) Schedules + Loss + Objective ──────────────────────────
    lambda_sched    = LinearWarmupSchedule(peak=1e-3, warmup_steps=100, floor=1e-6)
    ema_alpha_sched = LinearGrowthSchedule(start=0.3, growth_rate=0.012, ceiling=0.9)
    base_loss       = WeightedBinaryCrossEntropy(pos_weight=78.0)

    objective = SingleChannelDSLObjective(
        engine             = engine,
        train_node_indices = pipe.train_node_indices,
        base_loss          = base_loss,
        lambda_schedule    = lambda_sched,
        ema_alpha_schedule = ema_alpha_sched,
    )

    # ── (4) 訓練 ──────────────────────────────────────────────────
    trainer = DSLTrainer(
        objective=objective,
        num_boost_round=800,
        early_stopping_rounds=50,
        log_period=50,
        label="M2-SparseSigned",
    )
    trainer.train(pipe.X_train, pipe.y_train, pipe.X_val, pipe.y_val)

    # ── (5) 評估 ──────────────────────────────────────────────────
    preds_train = trainer.predict_proba(pipe.X_train)
    preds_val   = trainer.predict_proba(pipe.X_val)
    preds_test  = trainer.predict_proba(pipe.X_test)

    print(f"\n{'═'*70}")
    print(f"  M2 DSL (Sparse Signed) 完整評估報表 (best_round={trainer.best_iteration})")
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
