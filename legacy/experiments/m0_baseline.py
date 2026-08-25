"""
experiments/m0_baseline.py — Pure LightGBM Baseline (M0)
==========================================================
無任何拓樸正則化，純 LightGBM + scale_pos_weight。
重現舊版「Pure LightGBM Baseline（無任何自定義）」結果。

執行：
    python -m experiments.m0_baseline
"""

from experiments.data_pipeline import DataPipeline
from models.DS90_trainer_baseline import BaselineLightGBMTrainer
from utils.DS51_evaluation import evaluate_full


def run(pipe: DataPipeline = None) -> dict:
    """
    Returns
    -------
    dict: {'model': ..., 'val': metrics_val, 'train': metrics_train, 'test': metrics_test}
    """
    if pipe is None:
        pipe = DataPipeline().load()

    trainer = BaselineLightGBMTrainer()
    trainer.train(pipe.X_train, pipe.y_train, pipe.X_val, pipe.y_val)

    preds_train = trainer.predict_proba(pipe.X_train)
    preds_val   = trainer.predict_proba(pipe.X_val)
    preds_test  = trainer.predict_proba(pipe.X_test)

    print(f"\n{'═'*70}")
    print(f"  M0 Baseline 完整評估報表 (best_round={trainer.best_iteration})")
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
        'val':     metrics_val,
        'train':   metrics_train,
        'test':    metrics_test,
    }


if __name__ == '__main__':
    run()
