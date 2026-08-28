"""Phase 8 多種子彙總：mean±std、配對 t 檢定、方向一致性。

用法（於 repo 根目錄）：python scripts/phase8/aggregate.py

讀取三處 training_report.json：
- data/phase8/seed<k>/<ds>/<proto>/               5-arm ablation（小場景，600 輪）
- data/phase8_dual/seed<k>/<ds>/<proto>/          dual r=1 full（λ=0.005）
- data/phase8_dgf/<arm>/seed<k>/dgraphfin/oot/    DGF 三 arm（vanilla/wo_laplacian/full）

輸出：
- logs/phase8/phase8_summary.csv  （場景 × arm：逐 seed 值與 mean/std）
- logs/phase8/phase8_tests.csv    （配對比較：Δ mean、t、p、同向 k/n）
- stdout：markdown 表（貼進交接文件／彙整文件用）
"""
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.environ.get("DSGLRG_ROOT", os.getcwd())
SEEDS = [42, 7, 13, 21, 99]
ARMS = ["vanilla", "wo_laplacian", "wo_signs", "wo_mu", "full"]
SCEN = [("elliptic", "oot"), ("elliptic", "random"),
        ("amazon", "random"), ("yelpchi", "random"),
        ("dgraphfin", "oot"), ("dgraphfin", "random")]


def load(path):
    with open(path) as f:
        return json.load(f)


def metrics_of(a):
    return {
        "val_AP": a["val"]["AP"], "test_AP": a["test"]["AP"],
        "test_AUC": a["test"]["ROC_AUC"],
        "best_round": a["best_round"],
        "degenerate": a.get("trainer", {}).get("degeneracy", {}).get("is_degenerate", False),
    }


def collect():
    rows = []  # (scen, arm, seed, metric_dict)
    for ds, proto in SCEN:
        for s in SEEDS:
            p = f"{ROOT}/data/phase8/seed{s}/{ds}/{proto}/training_report.json"
            if os.path.exists(p):
                for arm, a in load(p)["arms"].items():
                    rows.append((f"{ds}/{proto}", arm, s, metrics_of(a)))
            pd_ = f"{ROOT}/data/phase8_dual/seed{s}/{ds}/{proto}/training_report.json"
            if os.path.exists(pd_):
                rows.append((f"{ds}/{proto}", "dual_r1", s,
                             metrics_of(load(pd_)["arms"]["full"])))
    # DGF 三 arm（單 arm 各自 out-root）
    for arm in ARMS:
        for s in SEEDS:
            p = f"{ROOT}/data/phase8_dgf/{arm}/seed{s}/dgraphfin/oot/training_report.json"
            if os.path.exists(p):
                rows.append(("dgraphfin/oot", arm, s, metrics_of(load(p)["arms"][arm])))
    return rows


def main():
    rows = collect()
    by = defaultdict(dict)  # (scen, arm) -> {seed: metrics}
    for scen, arm, s, m in rows:
        by[(scen, arm)][s] = m

    os.makedirs(f"{ROOT}/logs/phase8", exist_ok=True)
    import csv
    with open(f"{ROOT}/logs/phase8/phase8_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "arm", "n_seeds",
                    "test_AP_mean", "test_AP_std",
                    "val_AP_mean", "val_AP_std",
                    "test_AUC_mean", "test_AUC_std",
                    "best_round_mean", "n_degenerate",
                    "per_seed_test_AP"])
        for (scen, arm), d in sorted(by.items()):
            ss = [s for s in SEEDS if s in d]
            ap = np.array([d[s]["test_AP"] for s in ss])
            vap = np.array([d[s]["val_AP"] for s in ss])
            auc = np.array([d[s]["test_AUC"] for s in ss])
            rd = np.array([d[s]["best_round"] for s in ss])
            ndeg = sum(bool(d[s]["degenerate"]) for s in ss)
            w.writerow([scen, arm, len(ss),
                        f"{ap.mean():.5f}", f"{ap.std(ddof=1):.5f}" if len(ss) > 1 else "",
                        f"{vap.mean():.5f}", f"{vap.std(ddof=1):.5f}" if len(ss) > 1 else "",
                        f"{auc.mean():.4f}", f"{auc.std(ddof=1):.4f}" if len(ss) > 1 else "",
                        f"{rd.mean():.0f}", ndeg,
                        ";".join(f"{s}:{d[s]['test_AP']:.5f}" for s in ss)])

    comps = [("Phi", "wo_laplacian", "vanilla"),
             ("Laplacian", "full", "wo_laplacian"),
             ("signs", "full", "wo_signs"),
             ("mu", "full", "wo_mu"),
             ("dual_vs_singlefull", "dual_r1", "full"),
             ("dual_vs_woLap", "dual_r1", "wo_laplacian")]
    lines = []
    with open(f"{ROOT}/logs/phase8/phase8_tests.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "comparison", "metric", "n",
                    "delta_mean", "delta_std", "t", "p", "same_direction"])
        for scen in sorted({s for s, _ in by}):
            for name, a1, a0 in comps:
                d1, d0 = by.get((scen, a1)), by.get((scen, a0))
                if not d1 or not d0:
                    continue
                ss = [s for s in SEEDS if s in d1 and s in d0]
                if len(ss) < 2:
                    continue
                for metric in ("test_AP", "test_AUC"):
                    x1 = np.array([d1[s][metric] for s in ss])
                    x0 = np.array([d0[s][metric] for s in ss])
                    dl = x1 - x0
                    t, p = stats.ttest_rel(x1, x0)
                    same = int(max((dl > 0).sum(), (dl < 0).sum()))
                    w.writerow([scen, name, metric, len(ss),
                                f"{dl.mean():+.5f}", f"{dl.std(ddof=1):.5f}",
                                f"{t:.3f}", f"{p:.4f}", f"{same}/{len(ss)}"])
                    if metric == "test_AP":
                        lines.append((scen, name, dl.mean(), p, same, len(ss)))

    print("\n## 多種子主表（test AP mean±std, n seeds）\n")
    scens = sorted({s for s, _ in by})
    arms = ARMS + ["dual_r1"]
    print("| arm | " + " | ".join(scens) + " |")
    print("|---|" + "---|" * len(scens))
    for arm in arms:
        cells = []
        for scen in scens:
            d = by.get((scen, arm))
            if not d:
                cells.append("—")
                continue
            ss = [s for s in SEEDS if s in d]
            ap = np.array([d[s]["test_AP"] for s in ss])
            cells.append(f"{ap.mean():.4f}±{ap.std(ddof=1):.4f} (n={len(ss)})"
                         if len(ss) > 1 else f"{ap.mean():.4f} (n=1)")
        print(f"| {arm} | " + " | ".join(cells) + " |")
    print("\n## 配對檢定（test AP）\n")
    print("| scenario | comparison | Δ mean | p | 同向 |")
    print("|---|---|---|---|---|")
    for scen, name, dm, p, same, n in lines:
        print(f"| {scen} | {name} | {dm:+.5f} | {p:.4f} | {same}/{n} |")


if __name__ == "__main__":
    main()
