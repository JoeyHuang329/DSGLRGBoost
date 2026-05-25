"""
experiments/compare_all.py — 三方對比 (M0 / M2 / M3)
======================================================
共用同一個 DataPipeline、一次性跑完三組配置，輸出對比表。

執行：
    python -m experiments.compare_all
"""

from experiments.data_pipeline import DataPipeline
from experiments import m0_baseline, m2_dsl_sparse, m3_dsl_dual


def run() -> dict:
    print(f"\n{'═'*70}")
    print(f"  Compare All: M0 vs M2 vs M3")
    print(f"{'═'*70}")

    # 共用同一份資料（避免重複 IO + 確保切分一致）
    pipe = DataPipeline().load()

    # ── 依序跑三組 ────────────────────────────────────────────────
    print(f"\n\n{'#'*70}\n# M0 Baseline\n{'#'*70}")
    m0 = m0_baseline.run(pipe)

    print(f"\n\n{'#'*70}\n# M2 DSL Sparse-Signed (single-channel)\n{'#'*70}")
    m2 = m2_dsl_sparse.run(pipe)

    print(f"\n\n{'#'*70}\n# M3 DSL Dual + Feature-Cosine Negative Edges\n{'#'*70}")
    m3 = m3_dsl_dual.run(pipe)

    # ── 對比摘要表 ────────────────────────────────────────────────
    print(f"\n\n{'═'*70}")
    print(f"  三方對比摘要 (Test 集)")
    print(f"{'═'*70}")
    print(f"  {'模型':<28} {'Test AP':>10} {'Test AUC':>10} {'best_round':>12}")
    print(f"  {'─'*28} {'─'*10} {'─'*10} {'─'*12}")
    for label, result in [
        ('M0 Baseline',              m0),
        ('M2 DSL (sparse signed)',   m2),
        ('M3 DSL (dual + sim neg)',  m3),
    ]:
        t = result['test']
        br = result['trainer'].best_iteration
        print(f"  {label:<28} {t['AP']:>10.4f} {t['ROC_AUC']:>10.4f} {br:>12}")

    print(f"\n  Δ M2 − M0  : "
          f"AP {m2['test']['AP'] - m0['test']['AP']:+.4f}  "
          f"AUC {m2['test']['ROC_AUC'] - m0['test']['ROC_AUC']:+.4f}")
    print(f"  Δ M3 − M0  : "
          f"AP {m3['test']['AP'] - m0['test']['AP']:+.4f}  "
          f"AUC {m3['test']['ROC_AUC'] - m0['test']['ROC_AUC']:+.4f}")
    print(f"  Δ M3 − M2  : "
          f"AP {m3['test']['AP'] - m2['test']['AP']:+.4f}  "
          f"AUC {m3['test']['ROC_AUC'] - m2['test']['ROC_AUC']:+.4f}")

    return {'m0': m0, 'm2': m2, 'm3': m3, 'pipe': pipe}


if __name__ == '__main__':
    run()
