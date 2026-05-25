# 檔案位置：./train_gnn.py  (專案根目錄)
#
# ════════════════════════════════════════════════════════════════════════════════
#  GNN Baseline Runner — GCN / GraphSAGE under DSGLRGBoost's OOT/PIT protocol
# ════════════════════════════════════════════════════════════════════════════════
#
#  目的
#  ─────────────────────────────────────────────────────────────────
#  以本研究的「時序 OOT 切分 + phase-end PIT 快照」評估原 DGraph-Fin 論文比較過的
#  同質性 GNN（本檔處理 GCN、GraphSAGE；GAT 等後續加入），使其與 DSGLRGBoost 在
#  「完全相同的反穿越紀律、相同的節點切分、相同的評估協議」下對照。
#
#  與 train_v3 對齊之處
#  ─────────────────────────────────────────────────────────────────
#  * 切分 / 載入：透過 TemporalGraphDataModule 重用 train_c1 之 load_raw_data /
#    build_oot_splits（無 xgboost 環境則用等價內建實作）。
#  * 評估協議：沿用 utils.metrics_extended.ExtendedMetricsEvaluator —
#    threshold 由 val 的 PR 曲線最大 F1 點決定，再套用至 val + test；
#    主指標 AUCPR，並報告 ROC-AUC / Precision / Recall / F1(95% CI) / Recall@K /
#    Confusion Matrix。輸出格式與 train_v3.evaluate_c2_v2 一致，可直接併入論文表格。
#  * 硬體探針：沿用 utils.metrics.HardwareProfiler 量測推論期峰值記憶體。
#
#  訊息傳遞 regime（--setting）
#  ─────────────────────────────────────────────────────────────────
#    pit_inductive（預設）：train/val/test 各自在 G^(T_train)/G^(T_val)/G^(T_test)
#                          上前傳，未來邊物理截斷 → 零穿越，與我方主方法同視野。
#    transductive        ：三階段一律在 full graph G^(T_test) 上前傳（節點切分仍時序）
#                          → 結構性洩漏的消融對照，用以量化「全圖可見」帶來的虛高。
#
#  執行範例
#  ─────────────────────────────────────────────────────────────────
#    python train_gnn.py --model gcn        --setting pit_inductive
#    python train_gnn.py --model graphsage  --setting pit_inductive --loss focal
#    python train_gnn.py --model gcn        --setting transductive   # 洩漏消融
#    python train_gnn.py --model gat        --setting pit_inductive --n-heads 8 --hidden 64 # 69 GB GPU RAM

# ════════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from typing import Dict, Any, Optional

import numpy as np
import torch

# ─── 路徑保護 ──────────────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.gnn_baselines import build_model, build_loss_fn, predict_fraud_proba
from models.gnn_temporal_datamodule import TemporalGraphDataModule

from sklearn.metrics import average_precision_score, roc_auc_score
from utils.metrics_extended import ExtendedMetricsEvaluator
from utils.metrics import HardwareProfiler


# ──────────────────────────────────────────────────────────────────────────────
# 工具
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def _quick_scores(y_true: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    """早停監看用的輕量分數（避免每 epoch 跑 bootstrap）。"""
    if len(np.unique(y_true)) < 2:
        return {"auc": 0.0, "ap": 0.0}
    return {
        "auc": float(roc_auc_score(y_true, p)),
        "ap": float(average_precision_score(y_true, p)),
    }


@torch.no_grad()
def infer_phase(model, x, adj, node_idx) -> np.ndarray:
    """在指定 PIT 快照鄰接上做全圖前傳，回傳目標節點的 P(fraud)（numpy）。"""
    model.eval()
    logits = model(x, adj)
    proba = predict_fraud_proba(logits)[node_idx]
    return proba.detach().cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# 訓練主流程
# ──────────────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    device = resolve_device(args.device)

    print("\n" + "=" * 78)
    print(f" GNN BASELINE :: model={args.model.upper()} | setting={args.setting} | loss={args.loss}")
    print(f" hidden={args.hidden} layers={args.layers} dropout={args.dropout} "
          f"lr={args.lr} wd={args.weight_decay} epochs={args.epochs} patience={args.patience}")
    print(f" monitor(early-stop)={args.monitor} | undirected={not args.directed} | device={device}")
    print("=" * 78)

    # ── 資料：與 train_v3 同源切分 + 三段 PIT 快照 ────────────────────────────
    dm = TemporalGraphDataModule.from_config(
        config_path=args.config,
        setting=args.setting,
        make_undirected=(not args.directed),
        binarize=(not args.no_binarize),
        feature_clip=args.feature_clip,
        device=device,
    )

    # ── 模型 ──────────────────────────────────────────────────────────────────
    model = build_model(
        args.model,
        in_dim=dm.num_features,
        hidden_dim=args.hidden,
        out_dim=2,
        num_layers=args.layers,
        dropout=args.dropout,
        use_batchnorm=(not args.no_batchnorm),
        l2_normalize=args.l2norm,
        n_heads=args.n_heads,
        n_heads_out=args.n_heads_out,
        attn_dropout=args.attn_dropout,
        residual=args.residual,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Model] {model.__class__.__name__} | 參數量: {n_params:,} | "
          f"傳播 norm='{model.expects_norm}' self_loops={model.expects_self_loops}")

    # ── 預建 train / val 階段鄰接（每階段只正規化一次，整個訓練重複使用）──────
    print("\n[Adjacency] 預建 PIT 階段鄰接（train / val 常駐；test 於最終評估時建立）")
    adj_train = dm.build_phase_adjacency("train", model.expects_norm, model.expects_self_loops)
    adj_val = dm.build_phase_adjacency("val", model.expects_norm, model.expects_self_loops)

    # ── 損失 / 優化器 ──────────────────────────────────────────────────────────
    loss_fn = build_loss_fn(
        args.loss, dm.train_labels, device,
        focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_idx = dm.masks["train"]
    val_idx = dm.masks["val"]
    y_train = dm.y[train_idx]
    y_val_np = dm.y[val_idx].detach().cpu().numpy()

    # ── 訓練迴圈（full-batch）+ 早停 ──────────────────────────────────────────
    best_metric = -1.0
    best_state = None
    best_epoch = -1
    patience_left = args.patience
    t_train0 = time.perf_counter()

    print("\n[Train] 開始全圖 full-batch 訓練 ...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(dm.x, adj_train)             # 全節點 logits，於 G^(T_train) 傳播
        loss = loss_fn(logits[train_idx], y_train)  # loss 僅作用於 train 節點
        loss.backward()
        optimizer.step()

        # 驗證（於 G^(T_val) 傳播）
        val_p = infer_phase(model, dm.x, adj_val, val_idx)
        sc = _quick_scores(y_val_np, val_p)
        monitor_val = sc[args.monitor]

        improved = monitor_val > best_metric + 1e-5
        if improved:
            best_metric = monitor_val
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            patience_left = args.patience
        else:
            patience_left -= 1

        if epoch % args.log_every == 0 or improved or epoch == 1:
            flag = " *" if improved else ""
            print(f"  epoch {epoch:>4d} | loss {loss.item():.4f} | "
                  f"val AUC {sc['auc']:.4f} AP {sc['ap']:.4f} | "
                  f"best({args.monitor}) {best_metric:.4f}@{best_epoch}{flag}")

        if patience_left <= 0:
            print(f"  早停：val {args.monitor} 連續 {args.patience} epoch 未提升 "
                  f"(best={best_metric:.4f}@{best_epoch})")
            break

    train_secs = time.perf_counter() - t_train0
    print(f"[Train] 完成 | 最佳 epoch={best_epoch} | best val {args.monitor}={best_metric:.4f} | "
          f"耗時 {train_secs:.1f}s")

    # ── 還原最佳權重 ──────────────────────────────────────────────────────────
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # 釋放 train adj，騰出記憶體給 test 快照（test 為最大快照 G^(T_test)）
    del adj_train
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ── 最終評估（val 用 G^(T_val)；test 用 G^(T_test)）+ 硬體探針 ─────────────
    print("\n[Eval] 建立 test 快照鄰接並做最終推論 ...")
    test_idx = dm.masks["test"]
    y_test_np = dm.y[test_idx].detach().cpu().numpy()

    adj_test = dm.build_phase_adjacency("test", model.expects_norm, model.expects_self_loops)

    profiler = HardwareProfiler()
    profiler.start()
    val_prob = infer_phase(model, dm.x, adj_val, val_idx)
    test_prob = infer_phase(model, dm.x, adj_test, test_idx)
    hw = profiler.stop()

    ext_eval = ExtendedMetricsEvaluator(
        top_k_ratios=tuple(args.top_k_ratios),
        bootstrap_n=args.bootstrap_n,
        ci_alpha=0.05,
        seed=args.seed,
    )
    ext_results = ext_eval.evaluate(y_val_np, val_prob, y_test_np, test_prob)
    header = f"{model.__class__.__name__} [{args.setting}] (loss={args.loss})"
    ext_eval.print_report(ext_results, header=header)

    print("\n  ── [Hardware] 推論期記憶體峰值 ──")
    for k, v in hw.items():
        print(f"    {k:<16}: {v:.2f} MB")

    # ── 整理結果 + 落地 ────────────────────────────────────────────────────────
    summary = {
        "model": model.__class__.__name__,
        "setting": args.setting,
        "loss": args.loss,
        "undirected": (not args.directed),
        "hyperparams": {
            "hidden": args.hidden, "layers": args.layers, "dropout": args.dropout,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "epochs_run": best_epoch, "patience": args.patience, "monitor": args.monitor,
            "n_params": int(n_params),
        },
        "best_epoch": best_epoch,
        f"best_val_{args.monitor}": best_metric,
        "train_seconds": train_secs,
        "threshold_value": ext_results["threshold_value"],
        "val": ext_results["val"],
        "test": ext_results["test"],
        "hardware": hw,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(
        args.out_dir, f"gnn_{args.model}_{args.setting}{tag}.json"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 一行式對照摘要（方便貼進論文表格 / 終端對齊比較）
    tv = ext_results["test"]
    print("\n" + "─" * 78)
    print(" [Summary line] (可直接併入論文 baseline 表格)")
    print(f"  {model.__class__.__name__:<10} | {args.setting:<13} | "
          f"AUCPR {tv['AP']:.4f} | ROC-AUC {tv['ROC_AUC']:.4f} | "
          f"R@1% {tv.get('Recall@1%', float('nan')):.4f} | "
          f"R@5% {tv.get('Recall@5%', float('nan')):.4f} | "
          f"F1 {tv['F1']:.4f} | Recall {tv['Recall']:.4f}")
    print(f"  結果已存：{out_path}")
    print("─" * 78)
    return summary


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _auto_config_path() -> str:
    candidates = [
        "configs/dgraph_fin.yaml",
        os.path.join(_PROJECT_ROOT, "configs", "dgraph_fin.yaml"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNN baselines (GCN/GraphSAGE) under OOT/PIT protocol")
    p.add_argument("--config", default=_auto_config_path())
    p.add_argument("--model", default="gcn", choices=["gcn", "graphsage", "sage", "gat"])
    p.add_argument("--setting", default="pit_inductive",
                   choices=["pit_inductive", "transductive"])
    # 架構
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--no-batchnorm", action="store_true")
    p.add_argument("--l2norm", action="store_true", help="SAGE 論文的逐節點 L2 正規化")
    # GAT 專屬（僅 --model gat 時生效；對 gcn/sage 會被 build_model 依簽章過濾忽略）
    p.add_argument("--n-heads", dest="n_heads", type=int, default=8,
                   help="GAT 隱藏層注意力頭數 K（論文 Cora=8）")
    p.add_argument("--n-heads-out", dest="n_heads_out", type=int, default=1,
                   help="GAT 輸出層頭數（轉導式=1 取平均）")
    p.add_argument("--attn-dropout", dest="attn_dropout", type=float, default=None,
                   help="GAT 注意力係數 dropout（預設沿用 --dropout）")
    p.add_argument("--residual", action="store_true", help="GAT 殘差連接")
    # 圖結構
    p.add_argument("--directed", action="store_true", help="不對稱化（預設無向，對齊原論文）")
    p.add_argument("--no-binarize", action="store_true", help="保留多重邊計數權重")
    p.add_argument("--feature-clip", type=float, default=None)
    # 最佳化
    p.add_argument("--loss", default="weighted_ce", choices=["ce", "weighted_ce", "focal"])
    p.add_argument("--focal-alpha", type=float, default=0.75)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--monitor", default="auc", choices=["auc", "ap"],
                   help="早停監看指標（auc=ROC-AUC, ap=AUCPR）")
    # 評估
    p.add_argument("--top-k-ratios", type=float, nargs="+", default=[0.01, 0.05])
    p.add_argument("--bootstrap-n", type=int, default=1000)
    # 雜項
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--out-dir", default="report")
    p.add_argument("--tag", default="")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    if not os.path.exists(args.config):
        print(f"!! 找不到設定檔 {args.config}，請從專案根目錄執行或用 --config 指定。")
        sys.exit(1)
    run(args)
