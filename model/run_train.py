#!/usr/bin/env python3
"""
run_train.py
============
Phase 4 的進入點。

    python -m model.run_train --dataset dgraphfin --protocol oot --arm full
    python -m model.run_train --dataset dgraphfin --protocol oot --arm all
    python -m model.run_train --dataset elliptic --protocol oot --arm all --backend stump

五個 arm，每一個都只動一層（單因子）
------------------------------------
| arm            | 介入                          |
|----------------|-------------------------------|
| vanilla        | 不加 Φ 且 λ ≡ 0                |
| wo_laplacian   | 加 Φ 但 λ ≡ 0                  |
| wo_signs       | 用 |W| 建的對照運算子            |
| wo_mu          | 懲罰中心 μ' = 0（base_score 不變）|
| full           | —                              |

`wo_mu` 只動懲罰中心而不動 base_score，是為了維持單因子：
動了 base_score 就同時改變了初始 logit 與懲罰中心，兩個效果會混在一起。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import scipy.sparse as sp

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import describe_provenance, get_path, load_config
from data.canonical.io import write_json
from graph.io import load_descriptors, load_ingestion, load_operator
from graph.dual_operator import DualChannelOperator
from graph.io import load_signed_snapshot
from model.backends import make_backend
from model.losses import curvature_at_prior, make_loss
from model.metrics import bootstrap_ci, compare_at_equal_precision
from model.objective import (
    CompositeObjective,
    ObjectiveConfig,
    verify_gradient,
    verify_hessian,
)
from model.trainer import (
    CurriculumSchedule,
    DSGLRGBoostTrainer,
    ScheduleConfig,
    TrainConfig,
)

MODEL_VERSION = "0.4.0-model"
ARMS = ("vanilla", "wo_laplacian", "wo_signs", "wo_mu", "full")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DSGLRGBoost Phase 4 — 複合目標與訓練",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--protocol", default=None, choices=["oot", "random"])
    p.add_argument("--arm", default="full", choices=list(ARMS) + ["all"])
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--processed-root", default=None)
    p.add_argument("--graph-root", default=None)
    p.add_argument("--out-root", default=None)
    p.add_argument("--backend", default=None, choices=["xgboost", "stump"])
    p.add_argument("--num-rounds", type=int, default=None)
    p.add_argument("--early-stopping-rounds", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    # 以下兩個覆寫是 Phase 8 參數敏感度掃描的入口，也讓自我測試能在少數輪內
    # 就把力場打開，驗證五個 arm 確實只透過 λ 產生差異。
    p.add_argument("--base-lambda", type=float, default=None)
    p.add_argument("--cold-rounds", type=int, default=None)
    p.add_argument("--ramp-rounds", type=int, default=None)
    p.add_argument("--lambda-hess-scale", type=float, default=None,
                   help="只縮放拓撲項的曲率分支。λ 同時是力與阻尼，"
                        "單獨掃 λ 無法辨識增益來自哪一個。")
    # --- Phase 4.5 的單因子否定實驗需要的覆寫（T1）---
    p.add_argument("--min-child-weight", type=float, default=None,
                   help="分裂的硬門檻。ΣH < 2×它 時任何分裂都不合法。")
    p.add_argument("--focal-gamma", type=float, default=None,
                   help="γ=0 即 α 加權交叉熵，二階項恆正，可移除非凸性。")
    p.add_argument("--focal-alpha", type=float, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--lambda-hess-absolute", type=float, default=None,
                   help="純阻尼對照：拓撲曲率固定為此值，與 λ 排程無關。"
                        "搭配 --base-lambda 0 即為『有阻尼、沒有力』。")
    p.add_argument("--base-loss", default=None, choices=["weighted_bce", "focal"],
                   help="weighted_bce 的二階項結構上恆為正，不存在曲率塌陷。")
    p.add_argument("--pos-weight", type=float, default=None,
                   help="WeightedBCE 的正例權重；未指定時由訓練先驗取 (1-p)/p。")
    p.add_argument("--channels", default=None, choices=["single", "dual"],
                   help="dual 使正負邊各自以自身度數歸一化，λ_neg 獨立可調。")
    p.add_argument("--lambda-neg-ratio", type=float, default=None,
                   help="λ_neg = 此係數 × λ_t（僅 dual 模式）。")
    p.add_argument("--hessian-mode", default=None,
                   choices=["floor", "focal_curvature", "abs"],
                   help="focal 對難正例的真實 Hessian 為負，Newton 步在該處無定義。")
    p.add_argument("--nnz-gate", type=int, default=None,
                   help="θ_NNZ：訓練快照邊數低於此值時整輪關閉力場。")
    p.add_argument("--verify-derivatives", action="store_true",
                   help="以中央差分驗證解析梯度與 Hessian。")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--strict", action="store_true")
    return p


# --------------------------------------------------------------------------
def load_everything(dataset: str, protocol: str, processed_root: str,
                    graph_root: str) -> Dict[str, Any]:
    art = load_ingestion(processed_root, dataset, ("train", "val", "test"), protocol)

    # --- 斷言 2：μ 從 ingestion 報告讀，不得自行重算 ---
    prior = art.report.get("prior", {})
    if "mu_from_train" not in prior:
        raise AssertionError(
            "ingestion_report.json 中找不到 prior.mu_from_train。"
            "μ 必須由 ingestion 的單一程式點推導，模型層不得自行重算，"
            "也不得沿用初步實驗的 −4.299。")
    mu = float(prior["mu_from_train"])

    gdir = os.path.join(graph_root, dataset, protocol)
    with open(os.path.join(gdir, "graph_report.json"), encoding="utf-8") as f:
        graph_report = json.load(f)

    L, ops = load_operator(os.path.join(gdir, "operator.npz"))
    L_unsigned = None
    up = os.path.join(gdir, "operator_unsigned.npz")
    if os.path.exists(up):
        L_unsigned, ops_u = load_operator(up)
        # w/o signs 必須是單因子介入：兩個運算子要來自同一次 graph layer 執行。
        fp, fp_u = ops.get("fingerprint", ""), ops_u.get("fingerprint", "")
        if fp and fp_u and fp != fp_u:
            raise AssertionError(
                f"operator.npz 與 operator_unsigned.npz 的指紋不符（{fp} vs {fp_u}）："
                f"兩者來自不同的 graph layer 執行，w/o signs 就不再是單因子介入。"
                f"請以 --build-unsigned-control 重跑 graph layer。")
        if not fp or not fp_u:
            print("      [注意] 運算子沒有指紋（由舊版產生）；"
                  "無法驗證 signed 與 unsigned 來自同一次執行。")

    Phi, phi_names = load_descriptors(graph_root, dataset, protocol, "train")
    phi_by_phase = {ph: load_descriptors(graph_root, dataset, protocol, ph)[0]
                    for ph in ("train", "val", "test")}

    return {"art": art, "mu": mu, "graph_report": graph_report,
            "processed_root": processed_root, "graph_root": graph_root,
            "dataset": dataset, "protocol": protocol,
            "L": L, "diag": L.diagonal().astype(np.float64),
            "L_unsigned": L_unsigned, "ops": ops,
            "Phi": phi_by_phase, "phi_names": phi_names}


def assemble_features(X: np.ndarray, Phi_by_phase: Dict[str, np.ndarray],
                      idx: Dict[str, np.ndarray], use_phi: bool) -> np.ndarray:
    """
    X_aug = [X ‖ Φ]。

    Φ 依 phase 各自抽取，因此每一列要取**該節點所屬 phase** 的描述子。
    未被指派到任何 phase 的節點（masked / 背景）用 train 的 Φ 填充：
    它們不進監督損失，只在全域推論與拓撲項中出現，而拓撲項用的是
    train 快照建立的 L̃ —— 兩者一致。
    """
    if not use_phi:
        return np.ascontiguousarray(X, dtype=np.float32)
    n = X.shape[0]
    k = Phi_by_phase["train"].shape[1]
    Phi = np.array(Phi_by_phase["train"], dtype=np.float32, copy=True)
    for phase in ("val", "test"):
        Phi[idx[phase]] = Phi_by_phase[phase][idx[phase]]
    return np.ascontiguousarray(np.concatenate([X, Phi], axis=1), dtype=np.float32)


def arm_settings(arm: str) -> Dict[str, Any]:
    return {
        "vanilla":      {"use_phi": False, "use_topology": False, "operator": "none",
                         "centre_mu": True},
        "wo_laplacian": {"use_phi": True,  "use_topology": False, "operator": "none",
                         "centre_mu": True},
        "wo_signs":     {"use_phi": True,  "use_topology": True,  "operator": "unsigned",
                         "centre_mu": True},
        "wo_mu":        {"use_phi": True,  "use_topology": True,  "operator": "signed",
                         "centre_mu": False},
        "full":         {"use_phi": True,  "use_topology": True,  "operator": "signed",
                         "centre_mu": True},
    }[arm]


# --------------------------------------------------------------------------
def run_arm(arm: str, bundle: Dict[str, Any], cfg: Dict[str, Any],
            args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.time()
    st = arm_settings(arm)
    art = bundle["art"]
    mu = bundle["mu"]

    idx = {ph: np.flatnonzero(art.split == code).astype(np.int64)
           for ph, code in (("train", 0), ("val", 1), ("test", 2))}
    for ph, a in idx.items():
        if a.size == 0:
            raise ValueError(f"{ph} split 為空，無法訓練。")

    X_aug = assemble_features(art.X, bundle["Phi"], idx, st["use_phi"])

    # --- 運算子選擇：這就是 w/o signs 的「一行介入」 ---
    if st["operator"] == "signed":
        L, diag = bundle["L"], bundle["diag"]
    elif st["operator"] == "unsigned":
        if bundle["L_unsigned"] is None:
            raise FileNotFoundError(
                "找不到 operator_unsigned.npz。請以 "
                "`python -m graph.run_graph_layer --build-unsigned-control` 重跑 graph layer。")
        L = bundle["L_unsigned"]
        diag = L.diagonal().astype(np.float64)
    else:
        L, diag = None, None

    # ---- 基礎損失（可注入）----
    loss_name = args.base_loss or get_path(cfg, "model.base_loss", "weighted_bce")
    prior = float(art.report.get("prior", {}).get("p_prior_train", 0.01))
    base_loss = make_loss(
        loss_name, prior=prior,
        pos_weight=(args.pos_weight if args.pos_weight is not None
                    else get_path(cfg, "model.pos_weight")),
        gamma=float(get_path(cfg, "model.focal_gamma", 2.0)),
        alpha=float(get_path(cfg, "model.focal_alpha", 0.75)),
        hessian_mode=(args.hessian_mode or get_path(cfg, "model.hessian_mode",
                                                    "focal_curvature")),
        hessian_floor=float(get_path(cfg, "model.hessian_floor", 1e-5)))
    n_tr = int(idx["train"].shape[0])
    curv = curvature_at_prior(base_loss, prior, n_tr)
    mcw_check = float(get_path(cfg, "model.min_child_weight", 5))
    print(f"        base_loss={base_loss.name()}  凸={base_loss.is_convex}  "
          f"初始 ΣH≈{curv['sum_H_at_init']:,.1f}  "
          f"（需 ≥ {2*mcw_check:g}）")
    if curv["sum_H_at_init"] < 2 * mcw_check:
        print(f"        [警告] 初始 ΣH ≈ {curv['sum_H_at_init']:.2f} < "
              f"2·min_child_weight = {2*mcw_check:g}：訓練將在第一輪就退化為"
              f"單一葉子。請改用 --base-loss weighted_bce。")

    # ---- 雙通道運算子（可選）----
    channels = args.channels or get_path(cfg, "laplacian.channels", "single")
    dual = None
    if st["use_topology"] and channels == "dual":
        W_signed, _ = load_signed_snapshot(
            bundle["processed_root"], bundle["graph_root"],
            bundle["dataset"], bundle["protocol"], "train")
        if st["operator"] == "unsigned":
            W_signed = sp.csr_matrix((np.abs(W_signed.data), W_signed.indices,
                                      W_signed.indptr), shape=W_signed.shape)
        dual = DualChannelOperator(config=None).build(W_signed)
        d = dual.diagnostics
        print(f"        dual-channel：正邊 {d['positive_channel']['edges']:,} / "
              f"負邊 {d['negative_channel']['edges']:,}  "
              f"排斥曾被稀釋的節點 {d['nodes_whose_repulsion_was_diluted']:,}")

    obj_cfg = ObjectiveConfig(
        focal_gamma=(args.focal_gamma if args.focal_gamma is not None
                     else float(get_path(cfg, "model.focal_gamma", 2.0))),
        focal_alpha=(args.focal_alpha if args.focal_alpha is not None
                     else float(get_path(cfg, "model.focal_alpha", 0.75))),
        probability_clip_eps=float(get_path(cfg, "model.probability_clip_eps", 1e-6)),
        hessian_floor=float(get_path(cfg, "model.hessian_floor", 1e-5)),
        gradient_clip=float(get_path(cfg, "model.gradient_clip", 5.0)),
        prior_center_mu=(mu if st["centre_mu"] else 0.0),
        use_topology=st["use_topology"],
        require_spectral_bound=bool(get_path(cfg, "model.require_spectral_bound", True)),
        lambda_hessian_scale=(args.lambda_hess_scale if args.lambda_hess_scale is not None
                              else float(get_path(cfg, "model.lambda_hessian_scale", 1.0))),
        hessian_mode=(args.hessian_mode
                      or get_path(cfg, "model.hessian_mode", "floor")),
        base_loss=base_loss,
        dual_channel=(dual is not None),
        lambda_neg_ratio=(args.lambda_neg_ratio if args.lambda_neg_ratio is not None
                          else float(get_path(cfg, "laplacian.lambda_neg_ratio", 1.0))),
        lambda_hessian_absolute=(args.lambda_hess_absolute
                                 if args.lambda_hess_absolute is not None
                                 else get_path(cfg, "model.lambda_hessian_absolute")),
    )
    objective = CompositeObjective(
        L_tilde=L, diag_curvature=diag,
        labels_train=art.labels[idx["train"]].astype(np.float64),
        train_idx=idx["train"], num_nodes=art.num_nodes,
        config=obj_cfg, operator_report=bundle["graph_report"], dual=dual)

    sched = CurriculumSchedule(
        ScheduleConfig(
            # 注意 `args.base_lambda is not None` 而非真值判斷：
            # --base-lambda 0 是 Phase 4.5 步驟 5c 的「純阻尼」對照，
            # 它與「沒有指定」是兩件不同的事。
            base_lambda=((args.base_lambda if args.base_lambda is not None
                          else float(get_path(cfg, "regularization_schedule.base_lambda", 0.05)))
                         if st["use_topology"] else 0.0),
            cold_rounds=(args.cold_rounds if args.cold_rounds is not None
                         else int(get_path(cfg, "regularization_schedule.cold_rounds", 30))),
            ramp_rounds=(args.ramp_rounds if args.ramp_rounds is not None
                         else int(get_path(cfg, "regularization_schedule.ramp_rounds", 30))),
            nnz_gate=(args.nnz_gate if args.nnz_gate is not None
                      else int(get_path(cfg, "regularization_schedule.nnz_gate", 5000))),
            rho_init=float(get_path(cfg, "ema_cache.rho_init", 0.10)),
            rho_final=float(get_path(cfg, "ema_cache.rho_final", 0.85)),
            rho_ramp_rounds=int(get_path(cfg, "ema_cache.ramp_rounds", 20)),
        ),
        snapshot_nnz=int(art.snapshot_meta.get("train", {}).get("nnz", 0)))

    backend_name = args.backend or get_path(cfg, "training.backend", "xgboost")
    lr = (args.learning_rate if args.learning_rate is not None
          else float(get_path(cfg, "model.learning_rate", 0.02)))
    mcw = (args.min_child_weight if args.min_child_weight is not None
           else float(get_path(cfg, "model.min_child_weight", 5)))
    backend = make_backend(
        backend_name, base_score=mu, learning_rate=lr,
        params={
            "max_depth": (args.max_depth if args.max_depth is not None
                          else int(get_path(cfg, "model.max_depth", 6))),
            "subsample": float(get_path(cfg, "model.subsample", 0.8)),
            "colsample_bytree": float(get_path(cfg, "model.colsample_bytree", 0.8)),
            "min_child_weight": mcw,
            "reg_alpha": float(get_path(cfg, "model.reg_alpha", 0.1)),
            "reg_lambda": float(get_path(cfg, "model.reg_lambda", 1.0)),
            "nthread": int(get_path(cfg, "training.nthread", 0)),
        },
        seed=args.seed or int(get_path(cfg, "training.seed", 42)))

    # 早停的最小輪次預設為「力場完全開啟」的那一輪：在此之前 val AP 可能仍停在
    # focal loss 的校準高原上，早停會殺掉還沒開始學的 arm。
    min_rounds = get_path(cfg, "training.min_rounds_before_early_stop")
    if min_rounds is None:
        min_rounds = sched.cfg.cold_rounds + sched.cfg.ramp_rounds
    train_cfg = TrainConfig(
        num_rounds=args.num_rounds or int(get_path(cfg, "training.num_rounds", 300)),
        early_stopping_rounds=(args.early_stopping_rounds
                               or int(get_path(cfg, "training.early_stopping_rounds", 30))),
        min_rounds_before_early_stop=int(min_rounds),
        learning_rate=lr, backend=backend_name,
        seed=args.seed or int(get_path(cfg, "training.seed", 42)),
        verbose_every=int(get_path(cfg, "training.verbose_every", 20)))

    trainer = DSGLRGBoostTrainer(
        backend=backend, objective=objective, schedule=sched,
        X_aug=X_aug, labels=art.labels, idx=idx, mu=mu, config=train_cfg)

    print(f"  [{arm}] X_aug={X_aug.shape}  operator={st['operator']}  "
          f"λ_base={sched.cfg.base_lambda}  μ'={obj_cfg.prior_center_mu:.4f}  "
          f"backend={backend_name}")

    derivative_check = None
    if args.verify_derivatives:
        m0 = np.full(idx["train"].shape[0], mu)
        derivative_check = {
            "gradient": verify_gradient(objective, m0, trainer.cache.f_cache, 0.0),
            "hessian": verify_hessian(objective, m0, trainer.cache.f_cache, 0.0),
        }
        print(f"        導數驗證：grad rel_err="
              f"{derivative_check['gradient']['max_relative_error']:.2e}  "
              f"hess rel_err={derivative_check['hessian']['max_relative_error']:.2e}")

    res = trainer.fit()

    # Newton 分母的健康度：這是 XGBoost 能不能分裂的直接決定因素。
    hh = objective.summary().get("hessian_health")
    if hh:
        sup, topo = hh["median_sum_supervised"], hh["median_sum_topological"]
        print(f"        ΣH 監督={sup:,.1f}  拓撲={topo:,.1f}  "
              f"負曲率比例={hh['median_negative_raw_fraction']:.3f}  "
              f"（min_child_weight={mcw:g}，分裂需每側 ≥ 該值）")
        if hh.get("all_floored_rounds"):
            print(f"        [警告] 有 {hh['all_floored_rounds']}/{hh['rounds']} 輪的"
                  f"每一個樣本二階項都低於 eps_h：ΣH 恰等於 n_train × eps_h = "
                  f"{hh['n_train_times_eps_h']:.6f}，Newton 分母不攜帶任何樣本資訊。")
        if hh["min_sum_final"] < 2 * mcw:
            print(f"        [警告] ΣH 最低曾降到 {hh['min_sum_final']:.2f} < "
                  f"2 × min_child_weight = {2*mcw:g}："
                  f"該輪任何分裂都不合法，樹退化為單一葉子。")
        if sup and topo and topo > 10 * sup:
            print(f"        [注意] 拓撲曲率是監督曲率的 {topo/max(sup,1e-9):,.0f} 倍："
                  f"Newton 分母幾乎完全由圖提供，"
                  f"『拓撲增益』有一部分是『圖讓樹得以分裂』。")

    # 小測試段上，點估計不足以支撐任何 arm 之間的比較。
    n_boot = int(get_path(cfg, "evaluation.bootstrap_rounds", 0))
    ci = None
    if n_boot and res.test_metrics["n"] <= int(
            get_path(cfg, "evaluation.bootstrap_max_nodes", 300000)):
        ci = {m: bootstrap_ci(art.labels[idx["test"]], trainer.f[idx["test"]],
                              metric=m, n_boot=n_boot)
              for m in ("AP", "ROC_AUC")}
        print(f"        bootstrap AP 95% CI = "
              f"[{ci['AP']['ci_lower']:.4f}, {ci['AP']['ci_upper']:.4f}]")
    print(f"        best_round={res.best_round}  "
          f"val AP={res.val_metrics['AP']:.5f}  test AP={res.test_metrics['AP']:.5f}  "
          f"test AUC={res.test_metrics['ROC_AUC']:.4f}  "
          f"alerts={res.test_metrics['alerts']:,}")

    return {
        "arm": arm,
        "settings": st,
        "X_aug_shape": list(X_aug.shape),
        "mu": mu,
        "prior_center_mu": obj_cfg.prior_center_mu,
        "best_round": res.best_round,
        "val": res.val_metrics,
        "test": res.test_metrics,
        "test_bootstrap_ci": ci,
        "history": res.history,
        "trainer": res.report,
        "derivative_check": derivative_check,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


# --------------------------------------------------------------------------
def run(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_config(args.dataset, args.config_dir)
    protocol = args.protocol or get_path(cfg, "split.protocol", "oot")
    processed_root = args.processed_root or get_path(cfg, "paths.processed_root", "data/processed")
    graph_root = args.graph_root or get_path(cfg, "paths.graph_root", "data/graph")
    out_root = args.out_root or get_path(cfg, "paths.model_root", "data/model")

    print("=" * 74)
    print(f"  DSGLRGBoost Training — {args.dataset}  [{protocol}]")
    print("=" * 74)

    bundle = load_everything(args.dataset, protocol, processed_root, graph_root)
    art = bundle["art"]
    print(f"[1/3] 載入：N={art.num_nodes:,}  F0={art.X.shape[1]}  "
          f"Φ={bundle['Phi']['train'].shape[1]}  μ={bundle['mu']:.4f}  "
          f"L̃ nnz={bundle['L'].nnz:,}  unsigned={'有' if bundle['L_unsigned'] is not None else '無'}")

    arms = list(ARMS) if args.arm == "all" else [args.arm]
    print(f"[2/3] 訓練 {len(arms)} 個 arm")
    results: Dict[str, Any] = {}
    for arm in arms:
        results[arm] = run_arm(arm, bundle, cfg, args)

    # --- 方向性驗收（§執行指示 4.3）---
    ctx = {
        "negative_edge_ratio": (bundle["graph_report"]
                                .get("signed_weights", {})
                                .get("per_phase", {})
                                .get("train", {})
                                .get("sign_distribution", {})
                                .get("negative_ratio")),
        "snapshot_policy": art.report.get("split", {}).get("snapshot_policy"),
        "transductive": art.report.get("split", {}).get("transductive"),
    }
    directions = check_directions(results, ctx)
    print("[3/3] 方向性驗收")
    mark = {"PASS": "✓", "FAIL": "✗", "N/A": "–", "BLOCKED": "!"}
    for name, d in directions.items():
        print(f"      {mark.get(d.get('status'), '?')} {name}: {d['statement']}")
        if d.get("status") == "BLOCKED" and name == "_degenerate_arms":
            print(f"        → {d['arms']}")

    report = {
        "dataset": args.dataset,
        "protocol": protocol,
        "model_version": MODEL_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "command": " ".join(sys.argv),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "config_provenance": describe_provenance(cfg, args.config_dir, args.dataset),
        "mu": bundle["mu"],
        "arms": results,
        "direction_checks": directions,
        "context": ctx,
        "operating_point_comparison": compare_at_equal_precision(
            {a: r["test"] for a, r in results.items()}),
        "acceptance_note": (
            "初步實驗的 0.0275 / 0.0284 / 0.0232 / 0.0375 / 0.0388 產生於三個已被推翻的"
            "前提（切分點固定、特徵未標準化、-1 不視為缺失），不再是目標。"
            "本階段只要求方向性成立；方向不成立比數字不同更值得警覺。"),
    }

    if args.dry_run:
        print("\n[dry-run] 未寫入檔案。")
    else:
        d = os.path.join(out_root, args.dataset, protocol)
        os.makedirs(d, exist_ok=True)
        rp = os.path.join(d, "training_report.json")
        write_json(report, rp)
        print(f"\n輸出：{rp}")
    return report


def check_directions(results: Dict[str, Any],
                     context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    方向性驗收。缺 arm 時回報 N/A 而非默默略過。

    兩個必須寫在這裡的判讀原則：

    1. **退化的 arm 不得參與比較。** ROC-AUC = 0.5、警示數 = 全部節點的 arm
       沒有學到任何鑑別力，拿它當 vanilla 基準會讓其他每一條方向都「成立」，
       而那個成立毫無意義。

    2. **`w/o signs < vanilla` 是有條件的主張。** 它的機制前提是該圖具有
       強異質性（DGraph-Fin：94.90% 的詐騙節點只連良性使用者）。
       在同質或弱異質的圖上，attraction-only 是一個合理的平滑器，
       沒有理由劣於 vanilla。因此這一條依資料集的負邊比例分級判讀，
       而不是無條件斷言。
    """
    context = context or {}
    def ap(a: str) -> Optional[float]:
        return results.get(a, {}).get("test", {}).get("AP")

    def auc(a: str) -> Optional[float]:
        return results.get(a, {}).get("test", {}).get("ROC_AUC")

    out: Dict[str, Any] = {}

    degenerate = [a for a, r in results.items()
                  if r.get("trainer", {}).get("degeneracy", {}).get("is_degenerate")]
    if degenerate:
        out["_degenerate_arms"] = {
            "arms": degenerate,
            "statement": "以下 arm 未學到任何鑑別力，其數字不得進入比較表",
            "status": "BLOCKED",
            "consequence": ("以退化的 arm 作為 vanilla 基準，會讓其他每一條方向"
                            "都自動成立，而那個成立毫無意義。"),
        }

    def add(key: str, statement: str, cond: Optional[bool], detail: Dict[str, Any],
            conditional_on: Optional[str] = None) -> None:
        blocked = bool(set(detail.get("_arms", [])) & set(degenerate))
        status = ("BLOCKED" if blocked else
                  "N/A" if cond is None else ("PASS" if cond else "FAIL"))
        entry = {"statement": statement,
                 "holds": None if (cond is None or blocked) else bool(cond),
                 "status": status, "detail": detail}
        if conditional_on:
            entry["conditional_on"] = conditional_on
        out[key] = entry

    a_van, a_wol, a_wos, a_full, a_womu = (ap("vanilla"), ap("wo_laplacian"),
                                           ap("wo_signs"), ap("full"), ap("wo_mu"))
    neg_ratio = context.get("negative_edge_ratio")
    add("signs_are_a_precondition",
        "w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強",
        (a_wos < a_van) if (a_wos is not None and a_van is not None) else None,
        {"wo_signs": a_wos, "vanilla": a_van,
         "negative_edge_ratio": neg_ratio,
         "_arms": ["wo_signs", "vanilla"],
         "note": ("這一條的機制前提是強異質性。負邊比例低或圖本質同質時，"
                  "attraction-only 是合理的平滑器，不成立並不構成反證。")},
        conditional_on="high heterophily (見 negative_edge_ratio 與 94.90% 的獨連比例)")
    add("laplacian_adds_over_descriptors",
        "Full > w/o Laplacian > vanilla",
        ((a_full > a_wol > a_van) if None not in (a_full, a_wol, a_van) else None),
        {"full": a_full, "wo_laplacian": a_wol, "vanilla": a_van,
         "_arms": ["full", "wo_laplacian", "vanilla"]})
    add("corollary4_ap_auc_dissociation",
        "w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低",
        ((a_womu < a_full) if None not in (a_womu, a_full) else None),
        {"wo_mu_AP": a_womu, "full_AP": a_full,
         "wo_mu_AUC": auc("wo_mu"), "full_AUC": auc("full"),
         "wo_mu_R@1%": results.get("wo_mu", {}).get("test", {}).get("Recall@1%"),
         "full_R@1%": results.get("full", {}).get("test", {}).get("Recall@1%"),
         "_arms": ["wo_mu", "full"],
         "note": "AUC 較高但 AP 較低即 Corollary 4 事先登記的可證偽預測。"})
    return out


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    try:
        run(args)
    except Exception as e:  # noqa: BLE001
        print(f"[ERROR] 訓練失敗：{type(e).__name__}: {e}")
        if args.strict:
            raise
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
