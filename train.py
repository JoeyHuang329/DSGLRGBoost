"""
DSGLRGBoost — LightGBM + 動態符號圖拉普拉斯正則化
====================================================
Main orchestrator (post-refactor)。

新架構：
    experiments/data_pipeline.py    — 一次性資料準備
    experiments/m0_baseline.py      — M0 Pure LightGBM Baseline
    experiments/m2_dsl_sparse.py    — M2 DSL Single-Channel + Sparse Signed
    experiments/m3_dsl_dual.py      — M3 DSL Dual-Channel + Feature-Cosine Neg
    experiments/compare_all.py      — 三方一次跑完 + 對比表

    models/DS60_engine_base.py      — BaseLaplacianEngine (ABC)
    models/DS61_engine_single.py    — SingleChannelEngine
    models/DS62_engine_dual.py      — DualChannelEngine

    models/DS70_edge_inference_base.py   — BaseEdgeInferrer (ABC)
    models/DS71_edge_inference_label.py  — LabelBasedInferrer
    models/DS72_edge_inference_cosine.py — FeatureCosineInferrer

    models/DS80_losses.py           — BaseLoss / WeightedBCE / FocalLoss
    models/DS81_objective_base.py   — BaseDSLObjective (ABC, template method)
    models/DS82_objective_single.py — SingleChannelDSLObjective
    models/DS83_objective_dual.py   — DualChannelDSLObjective

    models/DS90_trainer_baseline.py — BaselineLightGBMTrainer
    models/DS91_trainer_dsl.py      — DSLTrainer
    models/DS92_trainer_dsl_dual.py — DSLDualTrainer

    utils/DS50_neighbor_features.py — build_neighbor_features
    utils/DS51_evaluation.py        — evaluate_full / pr_auc_eval
    utils/DS52_schedules.py         — LinearWarmup / LinearGrowth / Constant

舊版單檔架構請見：
    legacy/README.md    (附 git 還原指南)

執行：
    python train.py                  # 跑 compare_all（三方對比）
    python -m experiments.m0_baseline  # 只跑 M0
    python -m experiments.m2_dsl_sparse
    python -m experiments.m3_dsl_dual
"""

from experiments.compare_all import run as run_compare_all


if __name__ == "__main__":
    run_compare_all()
