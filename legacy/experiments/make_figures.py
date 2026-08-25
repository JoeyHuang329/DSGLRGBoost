"""
experiments/make_figures.py — 期末報告視覺化圖表
==================================================
讀 outputs/m3_sensitivity_sweep.csv 與內建的 M0/M2 數字，
產生兩張報告等級的 matplotlib 圖：

  1. Sensitivity heatmap            outputs/figures/fig_sensitivity_heatmap.png
  2. Three-way model comparison     outputs/figures/fig_model_comparison.png

執行：
    python -m experiments.make_figures
"""

import os
import sys
from typing import Dict, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                 # 無 GUI 環境也能跑
import matplotlib.pyplot as plt


# ── 固定的對照組數字（從 compare_all.py 主輸出記錄） ──────────────────
M0_RESULTS = {
    'label':     'M0\nPure LightGBM',
    'test_AP':   0.0446,
    'test_AUC':  0.7840,
    'test_F1':   0.0875,
    'best_round': 55,
}
M2_RESULTS = {
    'label':     'M2\nDSL Single-ch\n+ sparse signed',
    'test_AP':   0.0448,
    'test_AUC':  0.7925,
    'test_F1':   0.0904,
    'best_round': 45,
}
# M3 best 來自 sensitivity sweep
M3_RESULTS = {
    'label':     'M3\nDSL Dual-ch\n+ feature-cosine',
    'test_AP':   0.0474,
    'test_AUC':  0.7925,
    'test_F1':   0.0898,
    'best_round': 86,
}


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
# Figure 1: Sensitivity heatmap
# ══════════════════════════════════════════════════════════════════════

def plot_sensitivity_heatmap(
    csv_path: str = 'outputs/m3_sensitivity_sweep.csv',
    output_path: str = 'outputs/figures/fig_sensitivity_heatmap.png',
    metric: str = 'test_AP',
) -> None:
    """
    Sensitivity sweep heatmap：τ_percentile × λ_neg_peak 雙軸。
    """
    if not os.path.exists(csv_path):
        print(f"  ⚠ 找不到 {csv_path}，請先跑 python -m experiments.m3_sensitivity")
        return

    df = pd.read_csv(csv_path)
    pivot = df.pivot_table(
        index='tau', columns='lambda_neg_peak', values=metric, aggfunc='first'
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(pivot.values, cmap='viridis', aspect='auto')

    # 軸刻度
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels([f"{x:.0e}" for x in pivot.columns])
    ax.set_yticklabels([f"τ={int(t)}" for t in pivot.index])
    ax.set_xlabel(r'$\lambda_{\mathrm{neg}}$ peak (log scale)', fontsize=11)
    ax.set_ylabel(r'$\tau$ percentile', fontsize=11)
    ax.set_title(
        f'M3 Dual-Channel DSL Sensitivity Sweep ({metric})',
        fontsize=12, fontweight='bold',
    )

    # 每格標註數值，並用顏色對比避免讀不清
    vmin, vmax = pivot.values.min(), pivot.values.max()
    mid = (vmin + vmax) / 2
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            color = 'white' if val < mid else 'black'
            ax.text(j, i, f"{val:.4f}", ha='center', va='center',
                    color=color, fontsize=9)

    # 標記 best test_AP 的格子
    best_i, best_j = np.unravel_index(np.argmax(pivot.values), pivot.shape)
    ax.add_patch(plt.Rectangle(
        (best_j - 0.45, best_i - 0.45), 0.9, 0.9,
        fill=False, edgecolor='red', linewidth=3,
    ))

    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(metric, fontsize=10)

    # 標註 baseline
    fig.text(
        0.5, -0.02,
        f"Baseline references: M0 AP = {M0_RESULTS['test_AP']:.4f}   "
        f"M2 AP = {M2_RESULTS['test_AP']:.4f}   "
        f"Best AP highlighted in red box",
        ha='center', fontsize=9, style='italic', color='dimgray',
    )

    plt.tight_layout()
    _ensure_dir(os.path.dirname(output_path))
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {output_path}")


# ══════════════════════════════════════════════════════════════════════
# Figure 2: Three-way model comparison
# ══════════════════════════════════════════════════════════════════════

def plot_model_comparison(
    output_path: str = 'outputs/figures/fig_model_comparison.png',
) -> None:
    """
    三方對比：M0 / M2 / M3 在 Test AP / ROC-AUC / F1 上的並列條形圖。
    """
    models  = [M0_RESULTS, M2_RESULTS, M3_RESULTS]
    metrics = ['test_AP', 'test_AUC', 'test_F1']
    titles  = ['Test AP (Average Precision)', 'Test ROC-AUC', 'Test F1 (best threshold)']
    colors  = ['#888888', '#3a7ebf', '#d96f3a']    # gray, blue, orange

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    for ax, metric, title in zip(axes, metrics, titles):
        labels = [m['label'] for m in models]
        values = [m[metric] for m in models]
        bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.8)

        # 條頂數值
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.4f}",
                ha='center', va='bottom', fontsize=10, fontweight='bold',
            )

        # 與 baseline 的 Δ 標註（從 M2、M3 標）
        baseline = values[0]
        for i in [1, 2]:
            delta = values[i] - baseline
            sign = '+' if delta >= 0 else ''
            ax.text(
                bars[i].get_x() + bars[i].get_width() / 2,
                bars[i].get_height() * 0.5,
                f"Δ {sign}{delta:.4f}",
                ha='center', va='center', fontsize=9,
                color='white', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.4, edgecolor='none'),
            )

        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylim(0, max(values) * 1.15)
        ax.grid(axis='y', alpha=0.3)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', labelsize=9)

    fig.suptitle(
        'Three-Way Comparison on DGraph-Fin (single seed=42, OOT split)',
        fontsize=13, fontweight='bold', y=1.02,
    )

    plt.tight_layout()
    _ensure_dir(os.path.dirname(output_path))
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {output_path}")


# ══════════════════════════════════════════════════════════════════════
# Figure 3: λ_neg curve at τ=20（額外贈品，方便講 sweet spot）
# ══════════════════════════════════════════════════════════════════════

def plot_lambda_curve(
    csv_path: str = 'outputs/m3_sensitivity_sweep.csv',
    output_path: str = 'outputs/figures/fig_lambda_curve.png',
) -> None:
    """λ_neg 對 test_AP / test_AUC 的曲線（fix τ=20）。"""
    if not os.path.exists(csv_path):
        print(f"  ⚠ 找不到 {csv_path}")
        return

    df = pd.read_csv(csv_path)
    df = df[df['tau'] == 20].sort_values('lambda_neg_peak')

    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    color1 = '#d96f3a'
    ax1.set_xscale('log')
    ax1.plot(df['lambda_neg_peak'], df['test_AP'], 'o-',
             color=color1, linewidth=2.2, markersize=8, label='Test AP')
    ax1.set_xlabel(r'$\lambda_{\mathrm{neg}}$ peak (log scale)', fontsize=11)
    ax1.set_ylabel('Test AP', color=color1, fontsize=11)
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, alpha=0.3)

    # 標記 M0 / M2 baseline 水平線
    ax1.axhline(M0_RESULTS['test_AP'], color='gray',  linestyle='--', linewidth=1, alpha=0.7)
    ax1.text(df['lambda_neg_peak'].iloc[0] * 1.2, M0_RESULTS['test_AP'],
             f"M0 baseline = {M0_RESULTS['test_AP']:.4f}",
             fontsize=8, color='gray', verticalalignment='bottom')

    ax2 = ax1.twinx()
    color2 = '#3a7ebf'
    ax2.plot(df['lambda_neg_peak'], df['test_AUC'], 's--',
             color=color2, linewidth=1.8, markersize=7, label='Test ROC-AUC')
    ax2.set_ylabel('Test ROC-AUC', color=color2, fontsize=11)
    ax2.tick_params(axis='y', labelcolor=color2)

    # 標出 best test_AP
    best_idx = df['test_AP'].idxmax()
    best_lam = df.loc[best_idx, 'lambda_neg_peak']
    best_ap  = df.loc[best_idx, 'test_AP']
    ax1.annotate(
        f'★ best: λ={best_lam:g}\n  AP={best_ap:.4f}',
        xy=(best_lam, best_ap), xytext=(best_lam * 5, best_ap + 0.001),
        arrowprops=dict(arrowstyle='->', color='black'),
        fontsize=9, fontweight='bold',
    )

    plt.title(r'$\lambda_{\mathrm{neg}}$ Sensitivity at $\tau$=20',
              fontsize=12, fontweight='bold')
    plt.tight_layout()
    _ensure_dir(os.path.dirname(output_path))
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ {output_path}")


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    print("\n[make_figures] 生成期末報告視覺化...")
    plot_model_comparison()
    plot_sensitivity_heatmap()
    plot_lambda_curve()
    print("\n[make_figures] 完成。檔案位於 outputs/figures/\n")


if __name__ == '__main__':
    main()
