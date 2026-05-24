#!/usr/bin/env python
# 檔案位置：./train_pc_gnn.py
#
# ════════════════════════════════════════════════════════════════════════════════
#  PC-GNN baseline 訓練器（OOT/PIT 時序紀律 + 本研究統一評估協議）
#  Paper : Liu et al., "Pick and Choose", WWW 2021 · Source: https://github.com/PonderLY/PC-GNN
# ════════════════════════════════════════════════════════════════════════════════
#
#  與原 model_handler.py 的對應與差異
#  ─────────────────────────────────────────────────────────────────
#  忠實沿用：
#    * Pick（pick_step）：每 epoch 以 degree/label-frequency 加權抽樣，size=2·|train_pos|。
#    * Choose（choose_step_neighs）：訓練時對正樣本做少數類鄰居過取樣（ρ 比例）。
#    * mini-batch 訓練、Adam(weight_decay)、L = L_GNN + λ1·L_Simi、sigmoid 輸出機率。
#  本研究適配：
#    * 節點切分 = 時序 OOT（依 node birth time），非原碼隨機 train_test_split。
#    * 鄰居取樣圖 = PIT 快照（pit_inductive 零穿越 / transductive 洩漏對照），重用 NeighborStore。
#    * pick_step 之 degree 取自「訓練 PIT 快照」（與鄰居取樣同源）。
#    * 在完整不平衡 val/test 上評估，改走 ExtendedMetricsEvaluator（AP/AUCPR 為主、ROC-AUC、
#      P/R/F1+95%CI、Recall@K），與 GCN/GraphSAGE/CARE-GNN 同表可比。
#
#  執行範例
#  ─────────────────────────────────────────────────────────────────
#    python train_pc_gnn.py --setting pit_inductive
#    python train_pc_gnn.py --setting transductive          # 洩漏對照
#    python train_pc_gnn.py --rho 0.5 --lambda_1 2 --loss focal
# ════════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import os
import sys
import json
import time
import random
import argparse
from typing import Any, Dict, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.gnn_temporal_datamodule import TemporalGraphDataModule
from models.pc_gnn import build_pcgnn_model, build_feature_embedding, pick_step

from utils.metrics_extended import ExtendedMetricsEvaluator
from utils.metrics import HardwareProfiler

try:
    from models.gnn_baselines import build_loss_fn
except Exception:
    build_loss_fn = None


# ──────────────────────────────────────────────────────────────────────────────
# 小工具
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def _quick_scores(y_true: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    if len(np.unique(y_true)) < 2:
        return {"auc": 0.0, "ap": 0.0}
    return {"auc": float(roc_auc_score(y_true, p)),
            "ap": float(average_precision_score(y_true, p))}


@torch.no_grad()
def eval_full(model, node_idx: np.ndarray, batch_size: int):
    """完整（不平衡）節點集上批次推論，回傳 GNN head P(fraud) 與 simi head 機率。"""
    model.eval()
    gnn_probs, simi_probs = [], []
    for i in range(0, len(node_idx), batch_size):
        batch = node_idx[i:i + batch_size].tolist()
        gnn_p, simi_p = model.to_prob(batch, None, train_flag=False)
        # PC-GNN 為 sigmoid 輸出；取 class-1 分量作為詐騙機率
        gnn_probs.append(gnn_p[:, 1].detach().cpu().numpy())
        simi_probs.append(simi_p[:, 1].detach().cpu().numpy())
    return np.concatenate(gnn_probs), np.concatenate(simi_probs)


# ──────────────────────────────────────────────────────────────────────────────
# 設定解析（YAML pc_gnn 區塊 < CLI；缺區塊用內建預設）
# ──────────────────────────────────────────────────────────────────────────────

_DEFAULTS = dict(
    setting="pit_inductive", emb_size=64, rho=0.5, lambda_1=2.0,
    lambda_2=1e-3, batch_size=1024, num_epochs=51, lr=0.01,
    loss="ce", monitor="auc", patience=8, undirected=True,
    pick_connectivity="paper",
)


def _load_yaml_block(config_path: str) -> dict:
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cfg.get("pc_gnn", {}) or {}
    except Exception as e:  # noqa: BLE001
        print(f"[Config] 讀取 pc_gnn 區塊失敗（{type(e).__name__}）；改用內建預設。")
        return {}


def resolve(name, cli_val, yaml_block):
    if cli_val is not None:
        return cli_val
    if name in yaml_block:
        return yaml_block[name]
    return _DEFAULTS[name]


# ──────────────────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> Dict[str, Any]:
    yb = _load_yaml_block(args.config)
    setting = resolve("setting", args.setting, yb)
    emb_size = int(resolve("emb_size", args.emb_size, yb))
    rho = float(resolve("rho", args.rho, yb))
    lambda_1 = float(resolve("lambda_1", args.lambda_1, yb))
    lambda_2 = float(resolve("lambda_2", args.lambda_2, yb))
    batch_size = int(resolve("batch_size", args.batch_size, yb))
    num_epochs = int(resolve("num_epochs", args.num_epochs, yb))
    lr = float(resolve("lr", args.lr, yb))
    loss_type = resolve("loss", args.loss, yb)
    monitor = resolve("monitor", args.monitor, yb)
    patience = int(resolve("patience", args.patience, yb))
    undirected = bool(resolve("undirected", (None if not args.directed else False), yb))
    pick_connectivity = resolve("pick_connectivity", args.pick_connectivity, yb)

    set_seed(args.seed)
    device = resolve_device(args.device)
    pick_rng = random.Random(args.seed)

    print("\n" + "=" * 80)
    print(f" PC-GNN BASELINE :: setting={setting} | Pick+Choose | ρ={rho} "
          f"| pick_conn={pick_connectivity}")
    print(f" emb={emb_size} λ1={lambda_1} λ2={lambda_2} batch={batch_size} "
          f"epochs={num_epochs} lr={lr}")
    print(f" loss={loss_type} monitor={monitor} patience={patience} "
          f"undirected={undirected} device={device}")
    print("=" * 80)

    # ── 資料：同源切分 + 三段 PIT 快照（鄰接清單）───────────────────────────────
    dm = TemporalGraphDataModule.from_config(
        config_path=args.config, setting=setting,
        make_undirected=undirected, binarize=True,
        feature_clip=args.feature_clip, device=device,
    )
    feat_dim = dm.num_features

    print("\n[NeighborStore] 建立各 PIT 階段鄰接清單 ...")
    store_train = dm.build_phase_neighbor_store("train")
    store_val = dm.build_phase_neighbor_store("val")

    features = build_feature_embedding(dm.x).to(device)

    # ── train 正/負樣本（Pick 與 Choose 皆需）─────────────────────────────────
    train_idx = dm.masks["train"].detach().cpu().numpy()
    val_idx = dm.masks["val"].detach().cpu().numpy()
    y_np = dm.y.detach().cpu().numpy()
    y_train = y_np[train_idx]
    train_pos = train_idx[y_train == 1]
    val_idx_np, y_val_np = val_idx, y_np[val_idx]
    print(f"[Train] 正樣本 {len(train_pos):,} | 全 train {len(train_idx):,} | "
          f"每 epoch Pick 取樣 = 2·|pos| = {2*len(train_pos):,}")

    # ── 損失：預設 ce；可選 weighted_ce/focal ─────────────────────────────────
    loss_fn = None
    if loss_type != "ce":
        if build_loss_fn is None:
            print(f"[Loss] 無法載入 build_loss_fn；'{loss_type}' 退回標準 CE。")
        else:
            loss_fn = build_loss_fn(loss_type, dm.train_labels, device,
                                    focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma)

    # ── 模型 ──────────────────────────────────────────────────────────────────
    model = build_pcgnn_model(
        features=features, feat_dim=feat_dim, emb_size=emb_size,
        train_adj_stores=[store_train], train_pos=train_pos,
        rho=rho, lambda_1=lambda_1, loss_fn=loss_fn, device=device,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"\n[Model] PCALayer | 可訓練參數: {n_params:,} | R=1（同質圖）| ρ={rho}")

    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=lambda_2)

    # ── 訓練迴圈（Pick → mini-batch；Choose 於 IntraAgg 內）+ 早停 ─────────────
    best_metric, best_epoch, best_state = -1.0, -1, None
    patience_left = patience
    t0 = time.perf_counter()
    pick_size = 2 * len(train_pos)
    print("\n[Train] 開始 ...")
    for epoch in range(1, num_epochs + 1):
        model.train()
        # Pick：label-aware 節點取樣（degree 取自訓練 PIT 快照）
        sampled = np.asarray(
            pick_step(train_idx, y_train, store_train, size=pick_size, rng=pick_rng,
                      connectivity=pick_connectivity),
            dtype=np.int64,
        )
        np.random.shuffle(sampled)
        num_batches = int(np.ceil(len(sampled) / batch_size))

        epoch_loss = 0.0
        for b in range(num_batches):
            s, e = b * batch_size, min((b + 1) * batch_size, len(sampled))
            bn = sampled[s:e].tolist()
            bl = torch.as_tensor(y_np[sampled[s:e]], dtype=torch.long, device=device)
            optimizer.zero_grad()
            loss = model.loss(bn, bl, train_flag=True)     # Choose 在此前傳內執行
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        epoch_loss /= max(num_batches, 1)

        # 驗證：切到 G^(T_val) 快照
        model.inter1.set_adj_stores([store_val])
        val_p, _ = eval_full(model, val_idx_np, batch_size)
        model.inter1.set_adj_stores([store_train])
        sc = _quick_scores(y_val_np, val_p)

        monitor_val = sc[monitor]
        improved = monitor_val > best_metric + 1e-5
        if improved:
            best_metric, best_epoch = monitor_val, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1

        flag = " *" if improved else ""
        print(f"  epoch {epoch:>3d} | loss {epoch_loss:.4f} | "
              f"val AUC {sc['auc']:.4f} AP {sc['ap']:.4f} | "
              f"best({monitor}) {best_metric:.4f}@{best_epoch}{flag}")
        if patience_left <= 0:
            print(f"  早停：val {monitor} 連續 {patience} epoch 未提升。")
            break

    train_secs = time.perf_counter() - t0
    print(f"[Train] 完成 | 最佳 epoch={best_epoch} best val {monitor}={best_metric:.4f} | 耗時 {train_secs:.1f}s")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # ── 最終評估（val→G^(T_val)；test→G^(T_test)）+ 硬體探針 ───────────────────
    print("\n[Eval] 建立 test 快照並做最終推論 ...")
    test_idx = dm.masks["test"].detach().cpu().numpy()
    y_test_np = y_np[test_idx]
    store_test = dm.build_phase_neighbor_store("test")

    profiler = HardwareProfiler(); profiler.start()
    model.inter1.set_adj_stores([store_val])
    val_prob, val_simi = eval_full(model, val_idx_np, batch_size)
    model.inter1.set_adj_stores([store_test])
    test_prob, test_simi = eval_full(model, test_idx, batch_size)
    hw = profiler.stop()

    ext_eval = ExtendedMetricsEvaluator(
        top_k_ratios=tuple(args.top_k_ratios), bootstrap_n=args.bootstrap_n,
        ci_alpha=0.05, seed=args.seed,
    )
    ext_results = ext_eval.evaluate(y_val_np, val_prob, y_test_np, test_prob)
    header = f"PC-GNN [{setting}] (loss={loss_type}, ρ={rho})"
    ext_eval.print_report(ext_results, header=header)

    simi_block = {
        "val": _quick_scores(y_val_np, val_simi),
        "test": _quick_scores(y_test_np, test_simi),
    }
    print(f"\n  ── [Simi head]（label-aware 預測器，輔助觀察）──")
    print(f"    VAL  AUC {simi_block['val']['auc']:.4f}  AP {simi_block['val']['ap']:.4f}")
    print(f"    TEST AUC {simi_block['test']['auc']:.4f}  AP {simi_block['test']['ap']:.4f}")

    print("\n  ── [Hardware] 推論期記憶體峰值 ──")
    for k, v in hw.items():
        print(f"    {k:<16}: {v:.2f} MB")

    summary = {
        "model": "PC-GNN",
        "setting": setting,
        "loss": loss_type,
        "undirected": undirected,
        "hyperparams": {
            "emb_size": emb_size, "rho": rho, "lambda_1": lambda_1, "lambda_2": lambda_2,
            "batch_size": batch_size, "num_epochs_run": best_epoch, "lr": lr,
            "monitor": monitor, "pick_connectivity": pick_connectivity, "n_params": int(n_params),
        },
        "best_epoch": best_epoch,
        f"best_val_{monitor}": best_metric,
        "train_seconds": train_secs,
        "threshold_value": ext_results["threshold_value"],
        "val": ext_results["val"],
        "test": ext_results["test"],
        "simi_head": simi_block,
        "hardware": hw,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(args.out_dir, f"pcgnn_{setting}{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    tv = ext_results["test"]
    print("\n" + "─" * 80)
    print(" [Summary line]（可直接併入論文 baseline 表格）")
    print(f"  {'PC-GNN':<16} | {setting:<13} | "
          f"AUCPR {tv['AP']:.4f} | ROC-AUC {tv['ROC_AUC']:.4f} | "
          f"R@1% {tv.get('Recall@1%', float('nan')):.4f} | "
          f"R@5% {tv.get('Recall@5%', float('nan')):.4f} | "
          f"F1 {tv['F1']:.4f} | Recall {tv['Recall']:.4f}")
    print(f"  結果已存：{out_path}")
    print("─" * 80)
    return summary


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _auto_config_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "configs", "dgraph_fin.yaml"),
                 "configs/dgraph_fin.yaml", "dgraph_fin.yaml"):
        if os.path.exists(cand):
            return cand
    return os.path.join(here, "configs", "dgraph_fin.yaml")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PC-GNN baseline under OOT/PIT temporal protocol")
    p.add_argument("--config", default=_auto_config_path())
    p.add_argument("--setting", default=None, choices=["pit_inductive", "transductive"])
    p.add_argument("--directed", action="store_true", help="不對稱化（預設無向）")
    p.add_argument("--emb-size", dest="emb_size", type=int, default=None)
    p.add_argument("--rho", type=float, default=None, help="Choose 之少數類鄰居過取樣比例")
    p.add_argument("--pick-connectivity", dest="pick_connectivity", default=None,
                   choices=["paper", "repo"],
                   help="Pick 連通度項：paper=‖Â(:,v)‖²（Eq.1，預設）| repo=raw degree（複現公開倉庫）")
    p.add_argument("--lambda_1", type=float, default=None, help="Simi loss 權重（Eq.11）")
    p.add_argument("--lambda_2", type=float, default=None, help="L2 weight decay")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    p.add_argument("--num-epochs", dest="num_epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--loss", default=None, choices=["ce", "weighted_ce", "focal"],
                   help="預設 ce（PC-GNN 靠 Pick/Choose 重取樣平衡）")
    p.add_argument("--focal-alpha", type=float, default=0.75)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--monitor", default=None, choices=["auc", "ap"])
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--feature-clip", dest="feature_clip", type=float, default=None)
    p.add_argument("--top-k-ratios", type=float, nargs="+", default=[0.01, 0.05])
    p.add_argument("--bootstrap-n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", default="report")
    p.add_argument("--tag", default="")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
