#!/usr/bin/env python
# 檔案位置：./train_care_gnn.py
#
# ════════════════════════════════════════════════════════════════════════════════
#  CARE-GNN baseline 訓練器（OOT/PIT 時序紀律 + 本研究統一評估協議）
#  Paper : Dou et al., CIKM 2020 · Source: https://github.com/YingtongDou/CARE-GNN
# ════════════════════════════════════════════════════════════════════════════════
#
#  與原 train.py 的對應與差異
#  ─────────────────────────────────────────────────────────────────
#  忠實沿用：mini-batch 訓練、每 epoch 等比例 under-sampling（正:負 = 1:scale）、
#            inter.batch_num 回傳給 RL、Adam(weight_decay=λ2)、L_CARE 損失。
#  本研究適配：
#    * 節點切分 = 時序 OOT（V_train/V_val/V_test 依 node birth time），非原碼隨機 6:4。
#    * 鄰居取樣圖 = PIT 快照：訓練 G^(T_train)、驗證 G^(T_val)、測試 G^(T_test)
#      （setting=pit_inductive，零穿越）；或全程 G^(T_test)（setting=transductive，洩漏對照）。
#    * 在「完整且不平衡」之 val/test 上評估（與原論文一致：CARE-GNN tested on imbalanced set）。
#    * 評估改走 utils.metrics_extended.ExtendedMetricsEvaluator（val 上以 max-F1 定閾、套用
#      val+test、回報 AP/AUCPR、ROC-AUC、Precision/Recall/F1+95%CI、Recall@K），與 GCN/
#      GraphSAGE baseline 及主方法 DSGLRGBoost 同表可比。
#
#  執行範例
#  ─────────────────────────────────────────────────────────────────
#    python train_care_gnn.py --model care --inter GNN --setting pit_inductive
#    python train_care_gnn.py --model care --inter GNN --setting transductive   # 洩漏對照
#    python train_care_gnn.py --model sage --setting pit_inductive              # 倉庫所附 SAGE
# ════════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import os
import sys
import json
import time
import random
import argparse
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

# 專案根目錄（讓 models / utils 可被 import）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.gnn_temporal_datamodule import TemporalGraphDataModule
from models.care_gnn import build_care_model, build_feature_embedding
from utils.metrics_extended import ExtendedMetricsEvaluator
from utils.metrics import HardwareProfiler

try:
    from models.gnn_baselines import build_loss_fn       # 供 --loss weighted_ce/focal 選用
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


def pos_neg_split(node_idx: np.ndarray, labels: np.ndarray):
    """將 train 節點分為正（詐騙=1）與負（正常=0）兩集（對齊 utils.pos_neg_split 語義）。"""
    pos = node_idx[labels == 1]
    neg = node_idx[labels == 0]
    return pos, neg


def undersample(pos: np.ndarray, neg: np.ndarray, scale: float, rng: np.random.Generator):
    """每 epoch 等比例 under-sample 負樣本（正:負 = 1:scale），回傳打散後之 batch 節點。"""
    k = min(len(neg), int(round(len(pos) * scale)))
    sampled_neg = rng.choice(neg, size=k, replace=False) if k > 0 else neg[:0]
    batch = np.concatenate([pos, sampled_neg])
    rng.shuffle(batch)
    return batch


@torch.no_grad()
def eval_full(model, model_name: str, node_idx: np.ndarray, batch_size: int):
    """在完整（不平衡）節點集上批次推論，回傳 P(fraud)（GNN head）與 simi head 機率。"""
    model.eval()
    gnn_probs, simi_probs = [], []
    n = len(node_idx)
    for i in range(0, n, batch_size):
        batch = node_idx[i:i + batch_size].tolist()
        if model_name == "care":
            gnn_p, simi_p = model.to_prob(batch, None, train_flag=False)
            gnn_probs.append(gnn_p[:, 1].detach().cpu().numpy())
            simi_probs.append(simi_p[:, 1].detach().cpu().numpy())
        else:  # sage
            gnn_p = model.to_prob(batch)
            gnn_probs.append(gnn_p[:, 1].detach().cpu().numpy())
    gnn_arr = np.concatenate(gnn_probs) if gnn_probs else np.zeros(0)
    simi_arr = np.concatenate(simi_probs) if simi_probs else None
    return gnn_arr, simi_arr


def _switch_phase_store(model, model_name: str, store):
    """切換模型內部之鄰接快照（pit_inductive 下 val/test 各用不同 PIT 快照）。"""
    if model_name == "care":
        model.inter1.set_adj_stores([store])
    else:
        model.enc.set_adj_store(store)


# ──────────────────────────────────────────────────────────────────────────────
# 設定解析（YAML care_gnn 區塊 < CLI；缺區塊則用內建預設，優雅退化）
# ──────────────────────────────────────────────────────────────────────────────

_DEFAULTS = dict(
    setting="pit_inductive", model="care", inter="GNN",
    emb_size=64, lambda_1=2.0, lambda_2=1e-3, step_size=0.02,
    batch_size=1024, under_sample=1.0, num_epochs=30, num_sample=5,
    lr=0.01, loss="ce", monitor="auc", patience=8, undirected=True,
    rl_terminal=False,
)


def _load_yaml_block(config_path: str) -> dict:
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cfg.get("care_gnn", {}) or {}
    except Exception as e:  # noqa: BLE001
        print(f"[Config] 讀取 care_gnn 區塊失敗（{type(e).__name__}）；改用內建預設。")
        return {}


def resolve(name, cli_val, yaml_block):
    """解析順序：CLI 明示 > YAML care_gnn > 內建預設。"""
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
    model_name = resolve("model", args.model, yb)
    inter = resolve("inter", args.inter, yb)
    emb_size = int(resolve("emb_size", args.emb_size, yb))
    lambda_1 = float(resolve("lambda_1", args.lambda_1, yb))
    lambda_2 = float(resolve("lambda_2", args.lambda_2, yb))
    step_size = float(resolve("step_size", args.step_size, yb))
    batch_size = int(resolve("batch_size", args.batch_size, yb))
    under_sample = float(resolve("under_sample", args.under_sample, yb))
    num_epochs = int(resolve("num_epochs", args.num_epochs, yb))
    num_sample = int(resolve("num_sample", args.num_sample, yb))
    lr = float(resolve("lr", args.lr, yb))
    loss_type = resolve("loss", args.loss, yb)
    monitor = resolve("monitor", args.monitor, yb)
    patience = int(resolve("patience", args.patience, yb))
    undirected = bool(resolve("undirected", (None if not args.directed else False), yb))
    rl_terminal = bool(args.rl_terminal or yb.get("rl_terminal", False))

    set_seed(args.seed)
    device = resolve_device(args.device)
    rng = np.random.default_rng(args.seed)

    print("\n" + "=" * 80)
    print(f" CARE-GNN BASELINE :: model={model_name.upper()} | inter={inter} | setting={setting}")
    print(f" emb={emb_size} λ1={lambda_1} λ2={lambda_2} step_size={step_size} "
          f"batch={batch_size} under_sample=1:{under_sample}")
    print(f" epochs={num_epochs} lr={lr} loss={loss_type} monitor={monitor} "
          f"patience={patience} undirected={undirected} rl_terminal={rl_terminal} device={device}")
    print("=" * 80)

    # ── 資料：與主管線同源切分 + 三段 PIT 快照（鄰接清單形式）───────────────────
    dm = TemporalGraphDataModule.from_config(
        config_path=args.config, setting=setting,
        make_undirected=undirected, binarize=True,
        feature_clip=args.feature_clip, device=device,
    )
    feat_dim = dm.num_features

    print("\n[NeighborStore] 建立各 PIT 階段鄰接清單 ...")
    store_train = dm.build_phase_neighbor_store("train")
    store_val = dm.build_phase_neighbor_store("val")

    # ── 凍結特徵嵌入（標準化後特徵；對齊原 CARE 之 nn.Embedding 凍結作法）────────
    features = build_feature_embedding(dm.x).to(device)

    # ── 損失：預設 'ce'（CARE 靠 under-sampling 平衡）；可選 weighted_ce/focal ─────
    loss_fn = None
    if loss_type != "ce":
        if build_loss_fn is None:
            print(f"[Loss] 無法載入 build_loss_fn；'{loss_type}' 退回標準 CE。")
        else:
            loss_fn = build_loss_fn(loss_type, dm.train_labels, device,
                                    focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma)

    # ── 模型 ──────────────────────────────────────────────────────────────────
    model = build_care_model(
        model=model_name, features=features, feat_dim=feat_dim, emb_size=emb_size,
        train_adj_stores=[store_train], inter=inter, lambda_1=lambda_1,
        step_size=step_size, num_sample=num_sample, rl_terminal=rl_terminal,
        loss_fn=loss_fn, device=device,
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"\n[Model] {model.__class__.__name__} | 可訓練參數: {n_params:,} | R=1（同質圖／Relation ALL）")

    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=lambda_2)

    # ── train 節點之正/負集（供 under-sampling）─────────────────────────────────
    train_idx = dm.masks["train"].detach().cpu().numpy()
    val_idx = dm.masks["val"].detach().cpu().numpy()
    y_np = dm.y.detach().cpu().numpy()
    y_train = y_np[train_idx]
    pos, neg = pos_neg_split(train_idx, y_train)
    y_val_np = y_np[val_idx]
    print(f"[Train] 正樣本 {len(pos):,} | 負樣本 {len(neg):,} | 每 epoch 取樣 ≈ {len(pos) + min(len(neg), int(len(pos)*under_sample)):,} 節點")

    # ── 訓練迴圈（mini-batch + 每 epoch under-sample）+ 早停 ────────────────────
    best_metric, best_epoch, best_state = -1.0, -1, None
    patience_left = patience
    t0 = time.perf_counter()
    print("\n[Train] 開始 ...")
    for epoch in range(1, num_epochs + 1):
        model.train()
        batch_nodes_all = undersample(pos, neg, under_sample, rng)
        num_batches = int(np.ceil(len(batch_nodes_all) / batch_size))
        if model_name == "care":
            model.inter1.batch_num = num_batches      # 告知 RL 模組本 epoch 之 batch 數

        epoch_loss = 0.0
        for b in range(num_batches):
            s, e = b * batch_size, min((b + 1) * batch_size, len(batch_nodes_all))
            bn = batch_nodes_all[s:e].tolist()
            bl = torch.as_tensor(y_np[batch_nodes_all[s:e]], dtype=torch.long, device=device)
            optimizer.zero_grad()
            if model_name == "care":
                loss = model.loss(bn, bl, train_flag=True)
            else:
                loss = model.loss(bn, bl)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        epoch_loss /= max(num_batches, 1)

        # 驗證：切到 G^(T_val) 快照，於完整 val 集評估
        _switch_phase_store(model, model_name, store_val)
        val_p, _ = eval_full(model, model_name, val_idx, batch_size)
        sc = _quick_scores(y_val_np, val_p)
        # 切回 train 快照供下一個 epoch 訓練
        _switch_phase_store(model, model_name, store_train)

        monitor_val = sc[monitor]
        improved = monitor_val > best_metric + 1e-5
        if improved:
            best_metric, best_epoch = monitor_val, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_thr = list(model.inter1.thresholds) if model_name == "care" else None
            patience_left = patience
        else:
            patience_left -= 1

        thr_str = (f" thr={[round(t,3) for t in model.inter1.thresholds]}"
                   if model_name == "care" else "")
        flag = " *" if improved else ""
        print(f"  epoch {epoch:>3d} | loss {epoch_loss:.4f} | "
              f"val AUC {sc['auc']:.4f} AP {sc['ap']:.4f} | "
              f"best({monitor}) {best_metric:.4f}@{best_epoch}{thr_str}{flag}")

        if patience_left <= 0:
            print(f"  早停：val {monitor} 連續 {patience} epoch 未提升。")
            break

    train_secs = time.perf_counter() - t0
    print(f"[Train] 完成 | 最佳 epoch={best_epoch} best val {monitor}={best_metric:.4f} | 耗時 {train_secs:.1f}s")

    # ── 還原最佳權重與門檻 ─────────────────────────────────────────────────────
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if model_name == "care":
            model.inter1.thresholds = best_thr

    # ── 最終評估（val 用 G^(T_val)；test 用 G^(T_test)）+ 硬體探針 ─────────────
    print("\n[Eval] 建立 test 快照並做最終推論 ...")
    test_idx = dm.masks["test"].detach().cpu().numpy()
    y_test_np = y_np[test_idx]
    store_test = dm.build_phase_neighbor_store("test")

    profiler = HardwareProfiler(); profiler.start()
    _switch_phase_store(model, model_name, store_val)
    val_prob, val_simi = eval_full(model, model_name, val_idx, batch_size)
    _switch_phase_store(model, model_name, store_test)
    test_prob, test_simi = eval_full(model, model_name, test_idx, batch_size)
    hw = profiler.stop()

    ext_eval = ExtendedMetricsEvaluator(
        top_k_ratios=tuple(args.top_k_ratios), bootstrap_n=args.bootstrap_n,
        ci_alpha=0.05, seed=args.seed,
    )
    ext_results = ext_eval.evaluate(y_val_np, val_prob, y_test_np, test_prob)
    tag_inter = f"-{inter}" if model_name == "care" else ""
    header = f"{model.__class__.__name__}{tag_inter} [{setting}] (loss={loss_type})"
    ext_eval.print_report(ext_results, header=header)

    # simi head（label-aware）之輔助指標（論文亦同時觀察 GNN 與 Simi 兩個 head）
    simi_block = None
    if model_name == "care" and val_simi is not None and test_simi is not None:
        simi_block = {
            "val": _quick_scores(y_val_np, val_simi),
            "test": _quick_scores(y_test_np, test_simi),
        }
        print(f"\n  ── [Simi head] (label-aware 預測器，輔助觀察) ──")
        print(f"    VAL  AUC {simi_block['val']['auc']:.4f}  AP {simi_block['val']['ap']:.4f}")
        print(f"    TEST AUC {simi_block['test']['auc']:.4f}  AP {simi_block['test']['ap']:.4f}")

    print("\n  ── [Hardware] 推論期記憶體峰值 ──")
    for k, v in hw.items():
        print(f"    {k:<16}: {v:.2f} MB")

    # ── 整理結果 + 落地（JSON schema 對齊 train_gnn.py）────────────────────────
    summary = {
        "model": model.__class__.__name__,
        "model_kind": model_name,
        "inter": inter if model_name == "care" else None,
        "setting": setting,
        "loss": loss_type,
        "undirected": undirected,
        "hyperparams": {
            "emb_size": emb_size, "lambda_1": lambda_1, "lambda_2": lambda_2,
            "step_size": step_size, "batch_size": batch_size, "under_sample": under_sample,
            "num_epochs_run": best_epoch, "lr": lr, "monitor": monitor,
            "num_sample": num_sample, "rl_terminal": rl_terminal, "n_params": int(n_params),
        },
        "final_thresholds": (list(model.inter1.thresholds) if model_name == "care" else None),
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
    fname = f"care_{model_name}_{inter if model_name=='care' else 'sage'}_{setting}{tag}.json"
    out_path = os.path.join(args.out_dir, fname)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    tv = ext_results["test"]
    name_disp = f"{model.__class__.__name__}{tag_inter}"
    print("\n" + "─" * 80)
    print(" [Summary line]（可直接併入論文 baseline 表格）")
    print(f"  {name_disp:<16} | {setting:<13} | "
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
    p = argparse.ArgumentParser(
        description="CARE-GNN / GraphSAGE baseline under OOT/PIT temporal protocol"
    )
    p.add_argument("--config", default=_auto_config_path())
    # 模型 / 設定（None → 由 YAML care_gnn 或內建預設解析）
    p.add_argument("--model", default=None, choices=["care", "sage"])
    p.add_argument("--inter", default=None, choices=["GNN", "Att", "Weight", "Mean"],
                   help="CARE inter-relation 聚合器（單關係下 Att/Weight/Mean/GNN 近乎等價）")
    p.add_argument("--setting", default=None, choices=["pit_inductive", "transductive"])
    p.add_argument("--directed", action="store_true", help="不對稱化（預設無向，對齊原論文）")
    # 超參數
    p.add_argument("--emb-size", dest="emb_size", type=int, default=None)
    p.add_argument("--lambda_1", type=float, default=None, help="Simi loss 權重（Eq.11）")
    p.add_argument("--lambda_2", type=float, default=None, help="L2 weight decay（Eq.11）")
    p.add_argument("--step-size", dest="step_size", type=float, default=None, help="RL 動作步長 τ")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    p.add_argument("--under-sample", dest="under_sample", type=float, default=None,
                   help="負樣本 under-sample 比例（正:負 = 1:scale）")
    p.add_argument("--num-epochs", dest="num_epochs", type=int, default=None)
    p.add_argument("--num-sample", dest="num_sample", type=int, default=None,
                   help="GraphSAGE-simple 之鄰居取樣數")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--loss", default=None, choices=["ce", "weighted_ce", "focal"],
                   help="預設 ce（CARE 靠 under-sampling 平衡）")
    p.add_argument("--focal-alpha", type=float, default=0.75)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--monitor", default=None, choices=["auc", "ap"])
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--rl-terminal", dest="rl_terminal", action="store_true",
                   help="啟用論文 Eq.(7) RL 終止判定（公開倉庫未實作；預設關閉以複現倉庫行為）")
    p.add_argument("--feature-clip", dest="feature_clip", type=float, default=None)
    # 評估 / 其他
    p.add_argument("--top-k-ratios", type=float, nargs="+", default=[0.01, 0.05])
    p.add_argument("--bootstrap-n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", default="report")
    p.add_argument("--tag", default="")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
