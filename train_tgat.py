#!/usr/bin/env python
# 檔案位置：./train_tgat.py
#
# ════════════════════════════════════════════════════════════════════════════════
#  TGAT baseline 訓練器（OOT/PIT 時序紀律 + 本研究統一評估協議）
#  Paper : Xu et al., "Inductive Representation Learning on Temporal Graphs", ICLR 2020.
# ════════════════════════════════════════════════════════════════════════════════
#
#  與原碼 (learn_edge.py / learn_node.py) 的對應與差異
#  ─────────────────────────────────────────────────────────────────
#  忠實沿用：
#    * TGAN 編碼器（functional time encoding + 時序自注意力 + 遞迴 L-hop tem_conv）。
#    * 連結預測 contrast（自監督預訓練選項）；節點分類沿用論文之 MLP 探針（NodeMLP=LR）。
#    * mini-batch、Adam、early-stopping（監看 val 指標）。
#  本研究適配：
#    * 節點分類於「完整不平衡」val/test，改走 ExtendedMetricsEvaluator（AP/AUCPR 主、ROC-AUC、
#      P/R/F1+95%CI、Recall@K），與 GCN/SAGE/CARE/PC-GNN 同表可比。
#    * 時序 PIT 原生：分類節點以 cut_time = phase 邊界查詢，TGAT 僅聚合 τ(e)<cut 之鄰居
#      （pit_inductive 零穿越）；transductive 則全程 cut=test_end（洩漏對照）。
#    * 節點 ID +1 映射（0=padding）；節點特徵矩陣 (N+1,F)（row0=0）；邊特徵 (E+1,F) 全零。
#
#  訓練模式（--train-mode）
#  ─────────────────────────────────────────────────────────────────
#    node_e2e   （預設）：端到端監督節點分類（TGAT 編碼器 + MLP head 一起以詐騙標籤訓練）。
#                         與 CARE/PC-GNN 同為監督式，最適合同表比較。
#    linkpred   ：論文式二階段——先以連結預測自監督預訓練 TGAT 編碼器，再凍結、只訓 MLP 探針。
#
#  執行範例
#  ─────────────────────────────────────────────────────────────────
#    python train_tgat.py --setting pit_inductive
#    python train_tgat.py --setting transductive                 # 洩漏對照
#    python train_tgat.py --train-mode linkpred --agg-method attn
#    python train_tgat.py --agg-method mean --use-time empty      # 消融：去時間編碼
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
from models.tgat import build_tgat_model, TGAN, TGATNodeClassifier

from utils.metrics_extended import ExtendedMetricsEvaluator
from utils.metrics import HardwareProfiler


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
def eval_nodes(model: TGATNodeClassifier, node_idx_1based: np.ndarray, cut_time: float,
               batch_size: int, num_neighbors: int) -> np.ndarray:
    """對節點集批次推論，回傳 P(fraud)。node_idx_1based 已 +1 偏移；cut_time = phase 邊界。"""
    model.eval()
    probs = []
    for i in range(0, len(node_idx_1based), batch_size):
        b = node_idx_1based[i:i + batch_size]
        ct = np.full(len(b), cut_time, dtype=np.float64)
        logit = model(b, ct, num_neighbors=num_neighbors)
        probs.append(torch.sigmoid(logit).detach().cpu().numpy())
    return np.concatenate(probs) if probs else np.zeros(0)


# ──────────────────────────────────────────────────────────────────────────────
# 設定解析（YAML tgat 區塊 < CLI；缺區塊用內建預設）
# ──────────────────────────────────────────────────────────────────────────────

_DEFAULTS = dict(
    setting="pit_inductive", train_mode="node_e2e",
    num_layers=2, n_head=2, hidden_dim=32, num_neighbors=20, agg_method="attn",
    attn_mode="prod", use_time="time", drop_out=0.1,
    batch_size=256, num_epochs=50, lr=1e-4, loss="bce",
    monitor="ap", patience=5, undirected=True, uniform=False,
    pretrain_epochs=10,
)


def _load_yaml_block(config_path: str) -> dict:
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cfg.get("tgat", {}) or {}
    except Exception as e:  # noqa: BLE001
        print(f"[Config] 讀取 tgat 區塊失敗（{type(e).__name__}）；改用內建預設。")
        return {}


def resolve(name, cli_val, yaml_block):
    if cli_val is not None:
        return cli_val
    if name in yaml_block:
        return yaml_block[name]
    return _DEFAULTS[name]


# ──────────────────────────────────────────────────────────────────────────────
# 連結預測自監督預訓練（論文式第一階段）
# ──────────────────────────────────────────────────────────────────────────────

def pretrain_linkpred(tgan: TGAN, dm, train_finder, src_1, dst_1, ts_arr,
                      num_neighbors, batch_size, lr, epochs, device, rng):
    """以連結預測（contrast）自監督預訓練 TGAT 編碼器。負樣本 = 隨機 dst。"""
    print(f"\n[Pretrain] 連結預測自監督預訓練 {epochs} epochs（訓練邊 {len(src_1):,}）...")
    tgan.ngh_finder = train_finder
    opt = torch.optim.Adam(tgan.parameters(), lr=lr)
    bce = torch.nn.BCELoss()
    uniq_dst = np.unique(dst_1)
    n = len(src_1)
    for ep in range(1, epochs + 1):
        tgan.train()
        order = rng.permutation(n)
        losses = []
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            s = src_1[idx]; d = dst_1[idx]; t = ts_arr[idx]
            neg = uniq_dst[rng.integers(0, len(uniq_dst), len(idx))]
            pos_p, neg_p = tgan.contrast(s, d, neg, t, num_neighbors)
            opt.zero_grad()
            loss = bce(pos_p, torch.ones_like(pos_p)) + bce(neg_p, torch.zeros_like(neg_p))
            loss.backward(); opt.step()
            losses.append(float(loss.item()))
        print(f"  [pretrain] epoch {ep:>3d} | linkpred loss {np.mean(losses):.4f}")


# ──────────────────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> Dict[str, Any]:
    yb = _load_yaml_block(args.config)
    setting = resolve("setting", args.setting, yb)
    train_mode = resolve("train_mode", args.train_mode, yb)
    num_layers = int(resolve("num_layers", args.num_layers, yb))
    n_head = int(resolve("n_head", args.n_head, yb))
    hidden_dim = int(resolve("hidden_dim", args.hidden_dim, yb))
    num_neighbors = int(resolve("num_neighbors", args.num_neighbors, yb))
    agg_method = resolve("agg_method", args.agg_method, yb)
    attn_mode = resolve("attn_mode", args.attn_mode, yb)
    use_time = resolve("use_time", args.use_time, yb)
    drop_out = float(resolve("drop_out", args.drop_out, yb))
    batch_size = int(resolve("batch_size", args.batch_size, yb))
    num_epochs = int(resolve("num_epochs", args.num_epochs, yb))
    lr = float(resolve("lr", args.lr, yb))
    monitor = resolve("monitor", args.monitor, yb)
    patience = int(resolve("patience", args.patience, yb))
    undirected = bool(resolve("undirected", (None if not args.directed else False), yb))
    uniform = bool(resolve("uniform", (True if args.uniform else None), yb))
    pretrain_epochs = int(resolve("pretrain_epochs", args.pretrain_epochs, yb))

    set_seed(args.seed)
    device = resolve_device(args.device)
    rng = np.random.default_rng(args.seed)

    print("\n" + "=" * 80)
    print(f" TGAT BASELINE :: setting={setting} | mode={train_mode} | agg={agg_method} "
          f"| attn={attn_mode} | time={use_time}")
    print(f" layers={num_layers} heads={n_head} hidden_dim={hidden_dim} K(neighbors)={num_neighbors} "
          f"drop={drop_out} uniform={uniform}")
    print(f" batch={batch_size} epochs={num_epochs} lr={lr} monitor={monitor} "
          f"patience={patience} undirected={undirected} device={device}")
    print("=" * 80)

    # ── 資料 ──────────────────────────────────────────────────────────────────
    dm = TemporalGraphDataModule.from_config(
        config_path=args.config, setting=setting,
        make_undirected=undirected, binarize=True,
        feature_clip=args.feature_clip, device=device,
    )
    feat_dim = dm.num_features
    cut = dm._phase_end                                    # {'train':T_train,'val':T_val,'test':T_test}

    # ── 節點特徵矩陣 (N+1, F)，row0 = padding 零向量 ───────────────────────────
    x_np = dm.x.detach().cpu().numpy().astype(np.float32)
    node_features = np.zeros((dm.total_nodes + 1, feat_dim), dtype=np.float32)
    node_features[1:] = x_np                               # 節點 i → row i+1

    # ── 時序鄰居查找器（各 PIT 階段）──────────────────────────────────────────
    print("\n[TGATFinder] 建立各 PIT 階段時序鄰居查找器 ...")
    train_finder, E_train = dm.build_phase_temporal_finder("train", uniform=uniform)
    val_finder, E_val = dm.build_phase_temporal_finder("val", uniform=uniform)
    test_finder, E_test = dm.build_phase_temporal_finder("test", uniform=uniform)
    max_E = max(E_train, E_val, E_test)
    edge_features = np.zeros((max_E + 1, feat_dim), dtype=np.float32)   # DGraph 無邊特徵 → 全零

    seq_len = num_neighbors if use_time == "pos" else None
    model = build_tgat_model(
        finder=train_finder, node_features=node_features, edge_features=edge_features,
        num_layers=num_layers, n_head=n_head, hidden_dim=hidden_dim,
        agg_method=agg_method, attn_mode=attn_mode,
        use_time=use_time, drop_out=drop_out, seq_len=seq_len,
        freeze_encoder=(train_mode == "linkpred"), device=device,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Model] TGAT({agg_method}/{attn_mode}/{use_time}) | 可訓練參數: {n_params:,} "
          f"| 時序鄰域 K={num_neighbors} × {num_layers} hop")

    # ── 節點與標籤（+1 偏移）──────────────────────────────────────────────────
    y_np = dm.y.detach().cpu().numpy()
    train_idx = dm.masks["train"].detach().cpu().numpy()
    val_idx = dm.masks["val"].detach().cpu().numpy()
    test_idx = dm.masks["test"].detach().cpu().numpy()
    y_val_np, y_test_np = y_np[val_idx], y_np[test_idx]
    train_idx_1 = train_idx + 1
    val_idx_1, test_idx_1 = val_idx + 1, test_idx + 1
    y_train = y_np[train_idx]

    # ── (可選) 論文式連結預測自監督預訓練 ─────────────────────────────────────
    if train_mode == "linkpred":
        ei = dm._phase_edge_index("train")
        src_1 = ei[0].numpy().astype(np.int64) + 1
        dst_1 = ei[1].numpy().astype(np.int64) + 1
        cutoff = cut["test"] if setting == "transductive" else cut["train"]
        ts_arr = dm._ets.numpy()[(dm._ets <= cutoff).numpy()].astype(np.float64)
        pretrain_linkpred(model.tgan, dm, train_finder, src_1, dst_1, ts_arr,
                          num_neighbors, batch_size, lr, pretrain_epochs, device, rng)

    # ── 端到端 / 探針 訓練（BCEWithLogits；以詐騙標籤監督）─────────────────────
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr)
    bce_logits = torch.nn.BCEWithLogitsLoss()

    best_metric, best_epoch, best_state = -1.0, -1, None
    patience_left = patience
    t0 = time.perf_counter()
    print(f"\n[Train] 開始（mode={train_mode}）...")
    n_train = len(train_idx_1)
    for epoch in range(1, num_epochs + 1):
        model.train()
        model.set_ngh_finder(train_finder)                 # 訓練用 G^(T_train) 快照
        order = rng.permutation(n_train)
        ct_train = float(cut["test"] if setting == "transductive" else cut["train"])
        losses = []
        for i in range(0, n_train, batch_size):
            idx = order[i:i + batch_size]
            b = train_idx_1[idx]
            ct = np.full(len(b), ct_train, dtype=np.float64)
            label = torch.from_numpy(y_train[idx].astype(np.float32)).to(device)
            optimizer.zero_grad()
            logit = model(b, ct, num_neighbors=num_neighbors)
            loss = bce_logits(logit, label)
            loss.backward(); optimizer.step()
            losses.append(float(loss.item()))
        epoch_loss = float(np.mean(losses)) if losses else 0.0

        # 驗證：切到 G^(T_val) 快照，cut=val_end
        model.set_ngh_finder(val_finder)
        ct_val = float(cut["test"] if setting == "transductive" else cut["val"])
        val_p = eval_nodes(model, val_idx_1, ct_val, batch_size, num_neighbors)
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
              f"val AUC {sc['auc']:.4f} AP {sc['ap']:.4f} | best({monitor}) {best_metric:.4f}@{best_epoch}{flag}")
        if patience_left <= 0:
            print(f"  早停：val {monitor} 連續 {patience} epoch 未提升。")
            break

    train_secs = time.perf_counter() - t0
    print(f"[Train] 完成 | 最佳 epoch={best_epoch} best val {monitor}={best_metric:.4f} | 耗時 {train_secs:.1f}s")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # ── 最終評估（val→G^(T_val)；test→G^(T_test)）+ 硬體探針 ───────────────────
    print("\n[Eval] 最終推論 ...")
    profiler = HardwareProfiler(); profiler.start()
    model.set_ngh_finder(val_finder)
    ct_val = float(cut["test"] if setting == "transductive" else cut["val"])
    val_prob = eval_nodes(model, val_idx_1, ct_val, batch_size, num_neighbors)
    model.set_ngh_finder(test_finder)
    ct_test = float(cut["test"])
    test_prob = eval_nodes(model, test_idx_1, ct_test, batch_size, num_neighbors)
    hw = profiler.stop()

    ext_eval = ExtendedMetricsEvaluator(
        top_k_ratios=tuple(args.top_k_ratios), bootstrap_n=args.bootstrap_n,
        ci_alpha=0.05, seed=args.seed,
    )
    ext_results = ext_eval.evaluate(y_val_np, val_prob, y_test_np, test_prob)
    header = f"TGAT [{setting}] (mode={train_mode}, agg={agg_method}, time={use_time})"
    ext_eval.print_report(ext_results, header=header)

    print("\n  ── [Hardware] 推論期記憶體峰值 ──")
    for k, v in hw.items():
        print(f"    {k:<16}: {v:.2f} MB")

    summary = {
        "model": "TGAT",
        "setting": setting,
        "train_mode": train_mode,
        "undirected": undirected,
        "hyperparams": {
            "num_layers": num_layers, "n_head": n_head, "hidden_dim": hidden_dim,
            "num_neighbors": num_neighbors,
            "agg_method": agg_method, "attn_mode": attn_mode, "use_time": use_time,
            "drop_out": drop_out, "batch_size": batch_size, "num_epochs_run": best_epoch,
            "lr": lr, "monitor": monitor, "uniform": uniform,
            "pretrain_epochs": (pretrain_epochs if train_mode == "linkpred" else 0),
            "n_params": int(n_params),
        },
        "best_epoch": best_epoch,
        f"best_val_{monitor}": best_metric,
        "train_seconds": train_secs,
        "threshold_value": ext_results["threshold_value"],
        "val": ext_results["val"],
        "test": ext_results["test"],
        "hardware": hw,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(args.out_dir, f"tgat_{train_mode}_{agg_method}_{setting}{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    tv = ext_results["test"]
    print("\n" + "─" * 80)
    print(" [Summary line]（可直接併入論文 baseline 表格）")
    print(f"  {'TGAT':<16} | {setting:<13} | "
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
    p = argparse.ArgumentParser(description="TGAT baseline under OOT/PIT temporal protocol")
    p.add_argument("--config", default=_auto_config_path())
    p.add_argument("--setting", default=None, choices=["pit_inductive", "transductive"])
    p.add_argument("--train-mode", dest="train_mode", default=None,
                   choices=["node_e2e", "linkpred"],
                   help="node_e2e=端到端監督（預設）| linkpred=連結預測預訓練+凍結探針（論文式）")
    p.add_argument("--directed", action="store_true", help="不對稱化（預設無向）")
    p.add_argument("--num-layers", dest="num_layers", type=int, default=None)
    p.add_argument("--n-head", dest="n_head", type=int, default=None)
    p.add_argument("--num-neighbors", dest="num_neighbors", type=int, default=None,
                   help="每 hop 取樣之時序鄰居數 K")
    p.add_argument("--agg-method", dest="agg_method", default=None, choices=["attn", "lstm", "mean"])
    p.add_argument("--attn-mode", dest="attn_mode", default=None, choices=["prod", "map"])
    p.add_argument("--use-time", dest="use_time", default=None, choices=["time", "pos", "empty"],
                   help="time=functional time encoding | pos=位置 | empty=無（消融）")
    p.add_argument("--drop-out", dest="drop_out", type=float, default=None)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    p.add_argument("--num-epochs", dest="num_epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--monitor", default=None, choices=["auc", "ap"])
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--uniform", action="store_true", help="時序鄰居均勻取樣（預設取最近 K 個）")
    p.add_argument("--pretrain-epochs", dest="pretrain_epochs", type=int, default=None,
                   help="linkpred 模式之自監督預訓練輪數")
    p.add_argument("--hidden-dim", dest="hidden_dim", type=int, default=None,
                   help="TGAT attention hidden dimension，可被 n_head 整除，例如 32")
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
