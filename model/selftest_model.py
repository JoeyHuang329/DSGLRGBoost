#!/usr/bin/env python3
"""
selftest_model.py
=================
Phase 3 + Phase 4 的端到端與數學性質測試。

    python -m model.selftest_model

不需要真實資料，也不需要 xgboost（訓練迴圈以 StumpBackend 驗證）。

  M1  focal loss 的解析一二階導數 vs 中央差分
  M2  Recall@k% 的定義：邊界情形與手算對照
  M3  AP / ROC-AUC 對照可手算的小例子
  M4  λ_t ≡ 0 時拓撲分支完全短路（連 SpMV 都不算）
  M5  拓撲梯度的順序：先全域 SpMV 再降維，不可調換
  M6  θ_grad 裁剪確實生效且被計數
  M7  EMA 快取的陣列身分不變（防 rebinding 重構）
  M8  課程排程的三段式與 NNZ 閘門
  M9  增量刷新與全量推論逐位元一致
  M10 描述子的七維公式與手算對照
  M11 描述子退化偵測會擋下全零的情形
  M12 phase 不變性檢查與快照策略一致
  M13 端到端：ingestion → graph → descriptors → train（五個 arm）
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph.descriptors import (
    DESCRIPTOR_NAMES,
    build_descriptors,
    check_not_degenerate,
    check_phase_invariance,
)
from model.backends import StumpBackend
from model.metrics import average_precision, evaluate, recall_at_k_percent, roc_auc
from model.objective import (
    CompositeObjective,
    ObjectiveConfig,
    focal_grad_hess,
    focal_loss,
)
from model.run_train import ARMS as ARMS_ALL
from model.trainer import CurriculumSchedule, LaggedPredictionCache, ScheduleConfig

RNG = np.random.default_rng(20260824)


def _fake_operator_report(within: bool = True):
    return {"operator": {"diagnostics": {"spectral_bound": {
        "within_bound": within, "estimated_lambda_max_of_symmetric_part": 1.9}}}}


# --------------------------------------------------------------------------
def m1_focal_derivatives() -> None:
    f = RNG.normal(size=500) * 3.0
    y = (RNG.random(500) < 0.3).astype(float)
    g, h = focal_grad_hess(y, f)
    eps = 1e-5
    gn = (focal_loss(y, f + eps) - focal_loss(y, f - eps)) / (2 * eps)
    gp, _ = focal_grad_hess(y, f + eps)
    gm, _ = focal_grad_hess(y, f - eps)
    hn = (gp - gm) / (2 * eps)
    eg = np.max(np.abs(g - gn) / np.maximum(np.abs(gn), 1e-6))
    eh = np.max(np.abs(h - hn) / np.maximum(np.abs(hn), 1e-4))
    assert eg < 1e-5 and eh < 1e-5, (eg, eh)
    # γ 的作用：方法文件所引的 (0.1/0.5)^2 = 4% 指的是**調變因子** (1−p)^γ 的比值，
    # 不是完整梯度的比值 —— 後者還含 (γ p log p − (1−p)) 這一項，
    # 在 p = 0.9 時該項本身也變小，使實際比值更低（實測約 0.010）。
    # 兩者都對，但引用時必須說清楚是哪一個，否則審稿人對不上數字。
    mod = (1 - 0.9) ** 2 / (1 - 0.5) ** 2
    assert abs(mod - 0.04) < 1e-12
    g_easy, _ = focal_grad_hess(np.array([1.0]), np.array([np.log(0.9 / 0.1)]))
    g_hard, _ = focal_grad_hess(np.array([1.0]), np.array([0.0]))
    ratio = abs(g_easy[0]) / abs(g_hard[0])
    assert ratio < mod, "完整梯度的衰減應強於調變因子單獨的衰減"
    print(f"  [ok] M1 focal 導數：grad {eg:.2e} / hess {eh:.2e}；"
          f"調變因子 {mod:.2f}，完整梯度比值 {ratio:.4f}")


def m2_recall_at_k() -> None:
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    s = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], dtype=float)
    r10 = recall_at_k_percent(y, s, 10.0)      # budget = 1 → 命中 1 個正例
    assert r10["budget"] == 1 and r10["hits"] == 1 and abs(r10["recall"] - 0.5) < 1e-12
    r50 = recall_at_k_percent(y, s, 50.0)      # budget = 5 → 命中 2 個
    assert r50["budget"] == 5 and abs(r50["recall"] - 1.0) < 1e-12
    r0 = recall_at_k_percent(y, s, 0.0)        # 預算至少為 1，不得為 0
    assert r0["budget"] == 1
    print("  [ok] M2 Recall@k%：取分數前 ceil(k%·N) 個節點，預算下限為 1")


def m3_ranking_metrics() -> None:
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.4, 0.6, 0.1])
    # ROC-AUC 手算：正例排名 1 與 3 → (2*4 - ... ) 直接列舉 pair
    assert abs(roc_auc(y, s) - 0.75) < 1e-12, roc_auc(y, s)
    # AP 手算：排序 0.9(P) 0.6(N) 0.4(P) 0.1(N) → (1/1 + 2/3)/2
    assert abs(average_precision(y, s) - (1.0 + 2.0 / 3.0) / 2.0) < 1e-12
    # 完美與最差
    assert abs(roc_auc(np.array([1, 0]), np.array([1.0, 0.0])) - 1.0) < 1e-12
    assert abs(roc_auc(np.array([1, 0]), np.array([0.0, 1.0])) - 0.0) < 1e-12
    print("  [ok] M3 AP / ROC-AUC 與手算一致")


def _objective(n=200, m=800, use_topology=True, mu=-2.0, clip=5.0):
    W = sp.random(n, n, density=m / (n * n), format="csr", random_state=3)
    W.data = RNG.normal(size=W.nnz)
    L = (W + W.T) * 0.5
    L = L.tocsr()
    train_idx = np.sort(RNG.choice(n, size=n // 2, replace=False)).astype(np.int64)
    y = (RNG.random(train_idx.size) < 0.2).astype(np.float64)
    cfg = ObjectiveConfig(prior_center_mu=mu, use_topology=use_topology,
                          gradient_clip=clip)
    return CompositeObjective(L, L.diagonal().astype(np.float64), y, train_idx, n,
                              cfg, _fake_operator_report()), L, train_idx, n


def m4_lambda_zero_short_circuits() -> None:
    obj, L, tr, n = _objective()
    calls = {"n": 0}
    orig = L.__matmul__

    class Spy:
        def __matmul__(self, other):     # noqa: D105
            calls["n"] += 1
            return orig(other)
    obj.L = Spy()
    f_cache = RNG.normal(size=n)
    g = obj.topological_gradient(f_cache, 0.0)
    assert calls["n"] == 0, "λ=0 時仍執行了稀疏乘積"
    assert np.all(g == 0.0)
    obj.topological_gradient(f_cache, 0.05)
    assert calls["n"] == 1
    print("  [ok] M4 λ_t = 0 時整條拓撲分支短路，連 SpMV 都不算")


def m5_global_then_reduce() -> None:
    """先全域 SpMV 再降維；先降維再乘會漏掉不在 batch 中的鄰居。"""
    obj, L, tr, n = _objective()
    f_cache = RNG.normal(size=n)
    lam = 0.05
    got = obj.topological_gradient(f_cache, lam)
    correct = (lam * (L @ (f_cache - obj.cfg.prior_center_mu)))[tr]
    assert np.allclose(got, correct, atol=1e-9)
    wrong = lam * (L[tr][:, tr] @ (f_cache[tr] - obj.cfg.prior_center_mu))
    assert not np.allclose(got, wrong), "先降維再乘竟給出相同結果，測試前提有誤"
    print("  [ok] M5 拓撲梯度：全域 SpMV → 降維，順序不可調換")


def m6_gradient_clipping() -> None:
    obj, L, tr, n = _objective(clip=0.001)
    f_cache = RNG.normal(size=n) * 50
    g = obj.topological_gradient(f_cache, 0.05)
    assert np.max(np.abs(g)) <= 0.001 + 1e-12
    assert obj.audit["clip_events"] > 0, "裁剪未被計數"
    print(f"  [ok] M6 θ_grad 裁剪生效並被計數（{obj.audit['clip_events']} 次）")


def m7_ema_identity() -> None:
    c = LaggedPredictionCache(1000, mu=-4.0)
    assert np.allclose(c.f_cache, -4.0)
    ref = c.f_cache
    for _ in range(5):
        c.update(RNG.normal(size=1000), 0.5)
    assert c.f_cache is ref, "緩衝區被重新配置"
    # 反例：rebinding 必須被斷言攔下
    c.f_cache = c.f_cache.copy()
    try:
        c.update(np.zeros(1000), 0.5)
        raise AssertionError("rebinding 未被攔下")
    except AssertionError as e:
        assert "陣列身分" in str(e), e
    print("  [ok] M7 EMA 快取就地更新，rebinding 被斷言攔下")


def m8_schedule() -> None:
    cfg = ScheduleConfig(base_lambda=0.05, cold_rounds=30, ramp_rounds=30,
                         nnz_gate=5000)
    s = CurriculumSchedule(cfg, snapshot_nnz=1_000_000)
    assert s.lam(0) == 0.0 and s.lam(29) == 0.0
    assert 0 < s.lam(30) < 0.05
    assert abs(s.lam(59) - 0.05) < 1e-12
    assert abs(s.lam(200) - 0.05) < 1e-12
    assert abs(s.rho(0) - 0.10) < 1e-12 and abs(s.rho(20) - 0.85) < 1e-12
    # 追蹤偏差 (1-ρ)/ρ 早期高達 9.0，但那時 λ = 0
    assert abs((1 - s.rho(0)) / s.rho(0) - 9.0) < 1e-9
    for t in range(70):
        s.record(t)
    onset = s.summary()["first_round_with_lambda"]
    assert onset == 30
    assert s.summary()["tracking_bias_at_lambda_onset"] < 0.2
    # NNZ 閘門
    gated = CurriculumSchedule(cfg, snapshot_nnz=100)
    assert gated.lam(100) == 0.0, "NNZ 閘門未關閉力場"
    print(f"  [ok] M8 排程：λ 於第 {onset} 輪開啟，此時追蹤偏差已降到 "
          f"{s.summary()['tracking_bias_at_lambda_onset']:.3f}")


def m9_incremental_refresh() -> None:
    X = RNG.normal(size=(300, 5)).astype(np.float32)
    b = StumpBackend(base_score=-2.0, learning_rate=0.1, seed=0)
    cum = np.full(300, -2.0)
    for _ in range(6):
        g = RNG.normal(size=300)
        h = np.abs(RNG.normal(size=300)) + 0.1
        b.fit_one_round(X, g, h)
        cum += b.predict_margin(X, last_only=True)
    full = b.predict_margin(X, last_only=False)
    assert np.allclose(cum, full, atol=1e-12), np.max(np.abs(cum - full))
    assert b.verify_incremental(X, cum)["passed"]
    print("  [ok] M9 增量刷新與全量推論逐位元一致")


def m10_descriptor_formulas() -> None:
    n = 6
    r = np.array([0, 0, 1, 2, 3])
    c = np.array([1, 2, 2, 3, 4])
    w = np.array([0.5, -0.25, 0.75, -1.0, 0.5])
    W = sp.csr_matrix((w, (r, c)), shape=(n, n))
    labels = np.array([1, 0, 1, 0, -1, 1], dtype=np.int8)
    m_train = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    d = build_descriptors(W, labels, m_train, "train")
    P = d.Phi.astype(np.float64)

    A = W.toarray()
    Ap, An = np.maximum(A, 0), np.maximum(-A, 0)
    one = np.ones(n)
    assert np.allclose(P[:, 0], Ap.T @ one - An.T @ one, atol=1e-6)
    assert np.allclose(P[:, 1], Ap @ one - An @ one, atol=1e-6)
    assert np.allclose(P[:, 2], Ap.T @ one + An.T @ one, atol=1e-6)
    assert np.allclose(P[:, 3], Ap @ one + An @ one, atol=1e-6)
    assert np.allclose(P[:, 4], A.T @ one, atol=1e-6)
    assert np.allclose(P[:, 5], A @ one, atol=1e-6)
    B = (A != 0).astype(float)
    yv = np.where(m_train & (labels == 1), 1.0, 0.0)
    num, den = B.T @ yv, B.T @ m_train.astype(float)
    exp7 = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    assert np.allclose(P[:, 6], exp7, atol=1e-6)
    # φ7 不得看到非訓練節點的標籤：節點 5 是 fraud 但不在 m_train 中
    assert yv[5] == 0.0
    print("  [ok] M10 七維描述子與稠密手算一致，φ7 只吃 m_train")


def m11_degeneracy_guard() -> None:
    n = 8
    W = sp.csr_matrix((n, n), dtype=np.float32)     # 空圖 → 全零描述子
    labels = np.zeros(n, dtype=np.int8)
    m_train = np.ones(n, dtype=bool)
    desc = {p: build_descriptors(W, labels, m_train, p) for p in ("train", "val", "test")}
    try:
        check_not_degenerate(desc, action="error")
        raise AssertionError("全零描述子未被擋下")
    except ValueError as e:
        assert "整欄為零" in str(e)
    res = check_not_degenerate(desc, action="warn")
    assert not res["passed"]
    print("  [ok] M11 全零描述子被退化閘門擋下")


def m12_phase_invariance() -> None:
    n, m = 40, 120
    r = RNG.integers(0, n, size=m)
    c = RNG.integers(0, n, size=m)
    w = RNG.normal(size=m)
    W = sp.csr_matrix((w, (r, c)), shape=(n, n))
    labels = (RNG.random(n) < 0.3).astype(np.int8)
    mt = RNG.random(n) < 0.5
    same = {p: build_descriptors(W, labels, mt, p) for p in ("train", "val", "test")}
    out = check_phase_invariance(same, "full")
    assert out["descriptors_are_phase_invariant"] and out["consistent_with_policy"]
    assert "paper_note" in out
    # PIT 協定下若三個 phase 相同，必須拋錯
    try:
        check_phase_invariance(same, "pit")
        raise AssertionError("PIT 下的 phase 不變性未被攔下")
    except AssertionError as e:
        assert "時間截斷沒有生效" in str(e)
    print("  [ok] M12 phase 不變性與快照策略互相驗證")


def m14_unsigned_annihilates_constants() -> None:
    """
    列和恆等式的數值版本，也是 w/o signs 這個 arm 為何是「前提而非增強」的機制。

    在常數 logit 向量上：
      * unsigned 運算子的力**恰好為零**（1 ∈ ker(L̄)，常數被消滅）
      * signed 運算子的力**不為零**（列和 = 2×負邊質量 ≠ 0）

    這解釋了為什麼中心常數 μ 在有號圖上必須被明確決定，
    也解釋了 w/o signs 為何連「一般的收縮正則化」都做不到 ——
    模型剛啟動、預測仍接近常數時，它提供的力是零。
    """
    n = 200
    W = sp.random(n, n, density=0.05, format="csr", random_state=7)
    W.data = RNG.normal(size=W.nnz)
    W = ((W + W.T) * 0.5).tocsr()
    absW = sp.csr_matrix((np.abs(W.data), W.indices, W.indptr), shape=W.shape)

    def operator(M):
        d = np.asarray(np.abs(M).sum(axis=1)).ravel()
        s_ = np.where(d > 1e-7, np.power(np.maximum(d, 1.0), -0.5), 0.0)
        L = (sp.diags(d) - M).tocsr()
        rows = np.repeat(np.arange(n), np.diff(L.indptr))
        L.data = L.data * s_[rows] * s_[L.indices]
        return L

    one = np.ones(n)
    bars = {}
    for name, M in (("signed", W), ("unsigned", absW)):
        d = np.asarray(np.abs(M).sum(axis=1)).ravel()
        L_bar = (sp.diags(d) - M).tocsr()
        bars[name] = float(np.max(np.abs(L_bar @ one)))
    assert bars["unsigned"] < 1e-10, (
        f"unsigned 的 L̄ 未消滅常數：{bars['unsigned']}。1 必須落在 |W| 的核空間中。")
    assert bars["signed"] > 1e-3, (
        f"signed 的 L̄ 竟消滅了常數：{bars['signed']}。那代表沒有負邊。")

    # 正規化之後核空間被 S 旋轉：L̃ 消滅的是 D̄^{1/2}1 而非 1。
    # 這是一個容易被誤記的細節 —— 「常數在正規化 Laplacian 的核空間中」
    # 只對**未加度數地板**的無號圖成立。
    d = np.asarray(np.abs(absW).sum(axis=1)).ravel()
    s_raw = np.where(d > 0, np.power(np.where(d > 0, d, 1.0), -0.5), 0.0)
    L_bar_u = (sp.diags(d) - absW).tocsr()
    rows = np.repeat(np.arange(n), np.diff(L_bar_u.indptr))
    L_t = L_bar_u.copy()
    L_t.data = L_t.data * s_raw[rows] * s_raw[L_t.indices]
    kernel_vec = np.where(s_raw > 0, 1.0 / np.where(s_raw > 0, s_raw, 1.0), 0.0)
    assert float(np.max(np.abs(L_t @ kernel_vec))) < 1e-8
    assert float(np.max(np.abs(L_t @ one))) > 1e-6
    print(f"  [ok] M14 L̄1：unsigned={bars['unsigned']:.1e}（消滅常數）、"
          f"signed={bars['signed']:.3f}（不消滅）；L̃ 的核向量為 D̄^(1/2)1 而非 1")


def m15_hessian_health() -> None:
    """
    focal loss 對難正例的二階項為負，且地板會把 ΣH 壓到接近 min_child_weight。

    這是 DGraph-Fin OOT 上 vanilla 退化的機制假說，必須先確認它的兩個前提
    在數值上成立，之後才談驗證。
    """
    p_base = 0.011341
    f = np.log(p_base / (1 - p_base))
    g1, h1 = focal_grad_hess(np.array([1.0]), np.array([f]))
    g0, h0 = focal_grad_hess(np.array([0.0]), np.array([f]))
    assert h1[0] < 0, f"難正例的 focal Hessian 應為負，實得 {h1[0]}"
    assert h0[0] > 0
    npos, nneg = 8617, 751347
    sum_raw = npos * h1[0] + nneg * h0[0]
    sum_floor = npos * max(h1[0], 1e-5) + nneg * max(h0[0], 1e-5)
    assert sum_raw < 0, "ΣH 的真實值應為負（非凸）"
    assert 0 < sum_floor < 20, f"地板後的 ΣH 應塌到個位數量級，實得 {sum_floor}"

    # focal_curvature 模式必須把 ΣH 拉回可分裂的量級
    n = 400
    y = np.zeros(n); y[:5] = 1.0
    tr = np.arange(n).astype(np.int64)
    L = sp.eye(n, format="csr") * 0.3
    sums = {}
    for mode in ("floor", "focal_curvature", "abs"):
        o = CompositeObjective(L, L.diagonal().astype(np.float64), y, tr, n,
                               ObjectiveConfig(use_topology=False, hessian_mode=mode),
                               _fake_operator_report())
        _, h = o.grad_hess(np.full(n, f), np.zeros(n), 0.0)
        sums[mode] = float(h.sum())
        hh = o.summary()["hessian_health"]
        assert hh["median_negative_raw_fraction"] > 0, "應偵測到負曲率"
    assert sums["focal_curvature"] > 5 * sums["floor"], (
        f"focal_curvature 應顯著提高 Newton 分母：{sums}")
    assert sums["abs"] > sums["floor"]
    print(f"  [ok] M15 focal Hessian：h(難正例)={h1[0]:+.3e} 為負；"
          f"ΣH 由 {sum_raw:+.1f} 被地板壓成 {sum_floor:.2f}；"
          f"focal_curvature 模式提高 {sums['focal_curvature']/sums['floor']:.0f} 倍")


def m16_lambda_two_roles() -> None:
    """λ 同時是力與阻尼；lambda_hessian_scale 讓兩者可以分開掃描。"""
    n, m = 300, 1500
    W = sp.random(n, n, density=m / (n * n), format="csr", random_state=11)
    W.data = RNG.normal(size=W.nnz)
    L = ((W + W.T) * 0.5).tocsr()
    tr = np.arange(0, n, 2).astype(np.int64)
    y = (RNG.random(tr.size) < 0.2).astype(np.float64)
    fc = RNG.normal(size=n)
    out = {}
    for scale in (1.0, 0.0):
        o = CompositeObjective(L, np.abs(L.diagonal()).astype(np.float64), y, tr, n,
                               ObjectiveConfig(use_topology=True,
                                               lambda_hessian_scale=scale),
                               _fake_operator_report())
        g, h = o.grad_hess(np.full(tr.size, -2.0), fc, 0.05)
        out[scale] = (float(np.abs(g).sum()), float(h.sum()))
    assert abs(out[1.0][0] - out[0.0][0]) < 1e-6, "縮放曲率不應改變梯度"
    assert out[1.0][1] > out[0.0][1], "曲率分支未被縮放"

    # 純阻尼對照：λ = 0（沒有力）但曲率固定為正值
    o = CompositeObjective(L, np.abs(L.diagonal()).astype(np.float64), y, tr, n,
                           ObjectiveConfig(use_topology=True,
                                           lambda_hessian_absolute=0.05),
                           _fake_operator_report())
    g, h = o.grad_hess(np.full(tr.size, -2.0), fc, 0.0)
    assert float(np.abs(o.topological_gradient(fc, 0.0)).sum()) == 0.0, "λ=0 應無力"
    assert float(o.topological_curvature(0.0).sum()) > 0, "純阻尼對照失效"
    print(f"  [ok] M16 λ 的兩個角色可分離：梯度不變，ΣH 由 "
          f"{out[0.0][1]:.2f} → {out[1.0][1]:.2f}；純阻尼對照可用")


def m17_weighted_bce_has_no_collapse() -> None:
    """
    WeightedBCE 的二階項結構上恆為正，因此不可能發生 ΣH = N·ε_h 的塌陷。
    這是把 Phase 4.5 的失效模式從「要小心的參數組合」變成「不可能發生」的關鍵。
    """
    from model.losses import WeightedBCE, curvature_at_prior, make_loss
    pbar, n = 0.011341326694422367, 759964

    wbce = make_loss("weighted_bce", prior=pbar)
    assert abs(wbce.pos_weight - (1 - pbar) / pbar) < 1e-9, "pos_weight 未由先驗推導"
    c_w = curvature_at_prior(wbce, pbar, n)
    assert c_w["h_pos"] > 0 and c_w["h_neg"] > 0, "WeightedBCE 的二階項應恆為正"
    assert c_w["sum_H_at_init"] > 1e4, c_w

    foc = make_loss("focal", prior=pbar, hessian_mode="floor", hessian_floor=1e-5)
    c_f = curvature_at_prior(foc, pbar, n)
    assert c_f["h_pos"] <= 1e-5 and c_f["h_neg"] <= 1e-5, "focal 應被地板壓平"
    assert abs(c_f["sum_H_at_init"] - n * 1e-5) < 1e-6, (
        f"floor 模式的 ΣH 應恰為 N·ε_h，實得 {c_f['sum_H_at_init']}")
    assert c_f["sum_H_at_init"] < 10 < c_w["sum_H_at_init"]

    # 導數正確性：中央差分
    rng = np.random.default_rng(3)
    f = rng.normal(size=300) * 2
    y = (rng.random(300) < 0.3).astype(float)
    for L in (wbce, make_loss("focal", prior=pbar)):
        g, h = L.grad_hess(y, f)
        eps = 1e-5
        gn = (L.loss(y, f + eps) - L.loss(y, f - eps)) / (2 * eps)
        assert np.max(np.abs(g - gn) / np.maximum(np.abs(gn), 1e-6)) < 1e-4, L.name()
        assert np.all(h > 0), f"{L.name()} 的二階項出現非正值"
    print(f"  [ok] M17 WeightedBCE ΣH={c_w['sum_H_at_init']:,.0f} vs "
          f"focal(floor) {c_f['sum_H_at_init']:.2f}（＝N·ε_h），"
          f"相差 {c_w['sum_H_at_init']/c_f['sum_H_at_init']:,.0f} 倍")


def m18_dual_channel_undilutes_repulsion() -> None:
    """
    雙通道存在的理由：單通道下排斥邊被自身正邊的人氣衰減，且衰減是節點相依的。

    構造一個節點：30 條正邊、1 條負邊。單通道的絕對度數為 31，
    負邊被 √31 ≈ 5.6 衰減；雙通道的負通道度數為 1，不衰減。
    """
    from graph.dual_operator import DualChannelOperator, verify_translation_invariance
    n = 64
    rows = np.concatenate([np.zeros(30, dtype=int), np.array([0])])
    cols = np.concatenate([np.arange(1, 31), np.array([31])])
    vals = np.concatenate([np.full(30, 0.8), np.array([-0.8])])
    W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))

    dual = DualChannelOperator().build(W)
    # 對稱化 W ← ½(W + Wᵀ) 使權重減半：d⁺ = 30×0.8×0.5 = 12、d⁻ = 0.8×0.5 = 0.4
    assert abs(dual.d_pos[0] - 12.0) < 1e-4 and abs(dual.d_neg[0] - 0.4) < 1e-6, (
        dual.d_pos[0], dual.d_neg[0])
    # 負通道的歸一化乘子不受正邊影響
    assert dual.s_neg[0] == 1.0, "度數地板應把 d⁻ < 1 的節點壓到 s = 1"
    assert abs(dual.s_pos[0] - 12.0 ** -0.5) < 1e-5, dual.s_pos[0]
    # 單通道會用 d̄ = 12.4 歸一化那條負邊，衰減 √(12.4/0.4) = 5.57 倍
    ratio = float(np.sqrt((dual.d_pos[0] + dual.d_neg[0]) / dual.d_neg[0]))
    assert 5.0 < ratio < 6.0, ratio
    assert 0.0 <= dual.s_pos.min() and dual.s_pos.max() <= 1.0 + 1e-6
    assert 0.0 <= dual.s_neg.min() and dual.s_neg.max() <= 1.0 + 1e-6

    d = dual.diagnostics
    assert d["nodes_whose_repulsion_was_diluted"] >= 1, d

    # 正曲率代理：λ_pos + λ_neg 恆為正，即使 λ_neg > λ_pos
    curv = dual.curvature(0.01, 0.05)
    assert np.all(curv >= 0), "曲率代理出現負值 —— Newton 步進學習器無法接受"
    # 而真實對角曲率 λ_pos − λ_neg 在此為負，正是需要代理的理由
    assert 0.01 - 0.05 < 0
    print(f"  [ok] M18 雙通道：單通道會把該負邊衰減 {ratio:.2f} 倍"
          f"（s_pos={dual.s_pos[0]:.3f} vs s_neg={dual.s_neg[0]:.3f}）；曲率代理恆正")


def m19_sign_sources() -> None:
    """三種邊符號來源的性質與洩漏閘門。"""
    from graph.edge_inference import (
        CosinePercentileSignSource, HybridSignSource, LabelSignSource,
        apply_sign_source)
    n = 200
    rng = np.random.default_rng(5)
    X = rng.normal(size=(n, 8)).astype(np.float32)
    labels = np.where(rng.random(n) < 0.3, 1, 0).astype(np.int8)
    labels[150:] = -1                      # 不可監督
    m_train = np.zeros(n, dtype=bool)
    m_train[:100] = True                   # 只有前 100 個在訓練集

    r = rng.integers(0, n, size=800)
    c = rng.integers(0, n, size=800)
    csr = sp.csr_matrix((np.ones(800, dtype=np.float32), (r, c)), shape=(n, n))

    # label 來源：只有兩端都在 m_train 的邊才被賦值
    lab = LabelSignSource(labels, m_train, default_value=0.0)
    W_lab, rep_lab = apply_sign_source(csr, lab)
    rows, cols = np.repeat(np.arange(n), np.diff(csr.indptr)), csr.indices
    assigned = W_lab.data != 0.0
    assert np.all(m_train[rows[assigned]] & m_train[cols[assigned]]), \
        "label 來源把非訓練節點的標籤洩漏進了圖結構"
    assert rep_lab["coverage"] < 0.5

    # cosine 來源：τ 由百分位決定，負邊比例應接近該百分位
    cos_src = CosinePercentileSignSource(X, percentile=25.0, kappa=2.0)
    W_cos, rep_cos = apply_sign_source(csr, cos_src)
    assert abs(rep_cos["negative_ratio"] - 0.25) < 0.03, rep_cos["negative_ratio"]
    tau_frozen = cos_src.tau
    apply_sign_source(csr, cos_src)
    assert cos_src.tau == tau_frozen, "τ 應在第一次估計後凍結"

    # hybrid：標籤覆寫餘弦
    hyb = HybridSignSource(CosinePercentileSignSource(X, 25.0, 2.0),
                           LabelSignSource(labels, m_train, default_value=0.0))
    W_h, rep_h = apply_sign_source(csr, hyb)
    assert rep_h["label_overridden_edges"] == rep_lab["eligible"]
    for W in (W_lab, W_cos, W_h):
        assert np.all(np.abs(W.data) <= 1.0 + 1e-6)
        assert np.array_equal(W.indptr, csr.indptr) and np.array_equal(W.indices, csr.indices)
    print(f"  [ok] M19 符號來源：label 覆蓋率 {rep_lab['coverage']:.2%}（洩漏閘門生效）、"
          f"cosine 負邊比 {rep_cos['negative_ratio']:.3f}≈percentile、hybrid 覆寫 "
          f"{rep_h['label_overridden_edges']} 條")


def m13_end_to_end() -> None:
    from data.run_ingestion import main as ingest_main
    from data.selftest_ingestion import make_dgraphfin
    from graph.run_descriptors import main as desc_main
    from graph.run_graph_layer import main as graph_main
    from model.run_train import main as train_main

    tmp = tempfile.mkdtemp(prefix="dsglrg_model_")
    try:
        raw = os.path.join(tmp, "data")
        proc = os.path.join(tmp, "processed")
        gr = os.path.join(tmp, "graph")
        os.makedirs(raw)
        os.makedirs(proc)
        make_dgraphfin(raw, n=4000, m=30000)
        cfgdir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "configs")
        common = ["--config-dir", cfgdir, "--processed-root", proc, "--graph-root", gr]

        assert ingest_main(["--dataset", "dgraphfin", "--raw-root", raw,
                            "--out-root", proc, "--config-dir", cfgdir,
                            "--split-protocol", "oot"]) == 0
        assert graph_main(["--dataset", "dgraphfin", "--protocol", "oot",
                           "--out-root", gr, "--processed-root", proc,
                           "--config-dir", cfgdir,
                           "--build-unsigned-control", "--strict"]) == 0
        assert desc_main(["--dataset", "dgraphfin", "--protocol", "oot",
                          "--strict"] + common) == 0
        assert train_main(["--dataset", "dgraphfin", "--protocol", "oot",
                           "--arm", "all", "--backend", "stump",
                           "--num-rounds", "12", "--early-stopping-rounds", "12",
                           "--verify-derivatives", "--strict",
                           "--out-root", os.path.join(tmp, "model")] + common) == 0

        import json
        with open(os.path.join(tmp, "model", "dgraphfin", "oot",
                               "training_report.json"), encoding="utf-8") as f:
            rep = json.load(f)
        assert set(rep["arms"]) == {"vanilla", "wo_laplacian", "wo_signs",
                                    "wo_mu", "full"}
        van = rep["arms"]["vanilla"]["X_aug_shape"][1]
        full = rep["arms"]["full"]["X_aug_shape"][1]
        assert full == van + 7, f"X_aug 應為 F0 + 7，實得 {van} -> {full}"
        assert rep["arms"]["full"]["prior_center_mu"] != 0.0
        assert rep["arms"]["wo_mu"]["prior_center_mu"] == 0.0
        assert rep["arms"]["vanilla"]["trainer"]["schedule"]["base_lambda"] == 0.0
        for a in ("vanilla", "full"):
            assert rep["arms"][a]["derivative_check"]["gradient"]["passed"]
        with open(os.path.join(gr, "dgraphfin", "oot", "descriptor_report.json"),
                  encoding="utf-8") as f:
            drep = json.load(f)
        assert drep["checks"]["not_degenerate"]["passed"]
        assert drep["X_aug"]["total"] == drep["X_aug"]["F0"] + 7
        assert not drep["checks"]["phase_invariance"]["descriptors_are_phase_invariant"], \
            "PIT 協定下三個 phase 的 Φ 不應相同"

        # λ 從未開啟時（num_rounds < cold_rounds），三個帶拓撲的 arm 必須逐位元相同：
        # 這證明它們**只**透過 λ 產生差異，分層沒有被旁路。
        ap = {a: rep["arms"][a]["test"]["AP"] for a in
              ("wo_laplacian", "wo_signs", "wo_mu", "full")}
        assert len(set(ap.values())) == 1, (
            f"λ 未開啟時四個 arm 竟不相同：{ap}。代表 arm 之間還有 λ 以外的差異。")

        # 把力場打開後，full 必須與 wo_signs 分離
        assert train_main(["--dataset", "dgraphfin", "--protocol", "oot",
                           "--arm", "all", "--backend", "stump",
                           "--num-rounds", "14", "--early-stopping-rounds", "14",
                           "--cold-rounds", "2", "--ramp-rounds", "2",
                           "--base-lambda", "0.5", "--nnz-gate", "100", "--strict",
                           "--out-root", os.path.join(tmp, "model2")] + common) == 0
        with open(os.path.join(tmp, "model2", "dgraphfin", "oot",
                               "training_report.json"), encoding="utf-8") as f:
            rep2 = json.load(f)
        # 力場開啟後，必須直接驗證「拓撲項真的進入了 Newton 步」。
        # 不能用 AP 判斷：AP 只看排序，而深度 1 的測試用學習器在不同葉值下
        # 仍會給出相同的分割與相同的排序 —— 這一點在真實實驗中也值得記住，
        # 輪數太少時各 arm 可能看起來完全一樣。
        # 合成圖的訓練快照只有數千條邊，預設的 θ_NNZ = 5000 會（正確地）
        # 整輪關閉力場 —— 因此測試顯式調低閘門，否則驗證的是閘門而不是力場。
        assert rep2["arms"]["full"]["trainer"]["schedule"]["g_nnz"] == 1.0, \
            "NNZ 閘門仍關著，這一段驗證不到力場"
        peak = {a: rep2["arms"][a]["trainer"]["objective"]["max_abs_topological_gradient"]
                for a in ARMS_ALL}
        for a in ("vanilla", "wo_laplacian"):
            assert peak[a] == 0.0, f"{a} 不應有任何拓撲梯度，實得 {peak[a]}"
        for a in ("wo_mu", "full"):
            assert peak[a] > 0.0, f"{a} 的拓撲梯度為零，力場沒有真的注入"
        assert peak["wo_mu"] != peak["full"], (
            "wo_mu 與 full 的拓撲梯度峰值相同：懲罰中心 μ' 沒有生效")
        # wo_signs 的力必然弱於 full：|W| 把常數送回核空間，見 M14。
        assert peak["wo_signs"] <= peak["full"], (
            f"unsigned 對照的拓撲力竟強於 signed：{peak}")
        assert rep2["arms"]["full"]["trainer"]["schedule"]["first_round_with_lambda"] == 2
        print(f"  [ok] M13 端到端：五個 arm；λ 關閉時四者一致，開啟後拓撲梯度峰值 "
              f"full={peak['full']:.3f} / wo_mu={peak['wo_mu']:.3f} / "
              f"vanilla={peak['vanilla']:.1f}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------
def main() -> int:
    print("\n[目標與指標]")
    m1_focal_derivatives()
    m2_recall_at_k()
    m3_ranking_metrics()

    print("\n[複合目標的實作契約]")
    m4_lambda_zero_short_circuits()
    m5_global_then_reduce()
    m6_gradient_clipping()

    print("\n[訓練動態]")
    m7_ema_identity()
    m8_schedule()
    m9_incremental_refresh()

    print("\n[描述子]")
    m10_descriptor_formulas()
    m11_degeneracy_guard()
    m12_phase_invariance()
    m14_unsigned_annihilates_constants()
    m15_hessian_health()
    m16_lambda_two_roles()

    print("\n[基礎損失與雙通道]")
    m17_weighted_bce_has_no_collapse()
    m18_dual_channel_undilutes_repulsion()
    m19_sign_sources()

    print("\n[端到端]")
    m13_end_to_end()

    print("\n" + "=" * 70)
    print("  Phase 3 + Phase 4 全部自我測試通過。")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
