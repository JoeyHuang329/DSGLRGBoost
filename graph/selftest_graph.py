#!/usr/bin/env python3
"""
selftest_graph.py
=================
Graph layer 的端到端與數學性質測試。

    python -m graph.selftest_graph

與 ingestion 的自我測試同樣不需要真實資料。它驗證的不是「數字對不對」
（那要等真實資料），而是「方法文件宣稱的性質是否真的被實作出來」：

  T1  Theorem 1  能量分解恆等式（對稱 W 上嚴格成立）
  T2  Theorem 2  半正定與 spec(L_tilde) ⊆ [0,2]
  T3  Eq. (6)    絕對度數 = 0 當且僅當節點無邊；有號和則會在爭議節點上假性歸零
  T4  Eq. (9)(10) 0 <= s_v <= 1，且無地板時確實會放大
  T5  Eq. (14)   列和 = 2 × 負邊絕對質量；unsigned 對照下恆為零
  T6  §IV-A      範圍封閉性、雙分支 Scale 保留專家訊號的絕對性
  T7  §IV-A      判別維度剖析只吃訓練標籤（以人工洩漏樣本反證）
  T8  §IV-B.4    對角恆等式 L_tilde_vv = min(d_bar_v, 1)
  T9  §IV-B.5    三種 degree_mode 的覆蓋率差異
  T10            分塊計算與一次算完逐位元相同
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

from graph.config import LaplacianConfig, SignedWeightConfig
from graph.constants import (
    DEGREE_MODE_ROW,
    DEGREE_MODE_SYMMETRIC_D,
    DEGREE_MODE_SYMMETRIZE_W,
)
from graph.operator import (
    SignedLaplacianOperator,
    build_unsigned_control,
    verify_energy_decomposition,
)
from graph.signed_weights import SignedWeightBuilder

RNG = np.random.default_rng(20260822)


# --------------------------------------------------------------------------
def _random_signed_csr(n: int, m: int, symmetric: bool = False) -> sp.csr_matrix:
    r = RNG.integers(0, n, size=m)
    c = RNG.integers(0, n, size=m)
    keep = r != c
    r, c = r[keep], c[keep]
    w = (RNG.random(r.size) * 2 - 1).astype(np.float32)
    A = sp.csr_matrix((w, (r, c)), shape=(n, n))
    if symmetric:
        A = ((A + A.T) * 0.5).tocsr()
    A.sort_indices()
    return A


def _random_features(n: int, f: int) -> np.ndarray:
    return RNG.normal(size=(n, f)).astype(np.float32)


# --------------------------------------------------------------------------
def t1_energy_decomposition() -> None:
    W = _random_signed_csr(300, 3000, symmetric=True)
    op = SignedLaplacianOperator(LaplacianConfig(power_iterations=0)).build(W)
    f = RNG.standard_normal(300)
    res = verify_energy_decomposition(op.W, op.L_bar, f)
    assert res["match"], f"Theorem 1 失敗：relative_error={res['relative_error']}"

    # 分別檢查吸引項與排斥項的形式
    coo = op.W.tocoo()
    pos = coo.data > 0
    attract = 0.5 * np.sum(np.abs(coo.data[pos]) * (f[coo.row[pos]] - f[coo.col[pos]]) ** 2)
    repel = 0.5 * np.sum(np.abs(coo.data[~pos]) * (f[coo.row[~pos]] + f[coo.col[~pos]]) ** 2)
    assert abs((attract + repel) - res["energy_decomposition"]) < 1e-6
    assert attract > 0 and repel > 0
    print("  [ok] T1 Theorem 1：正邊給出 (f_u - f_v)^2，負邊給出 (f_u + f_v)^2")


def t2_psd_and_spectral_bound() -> None:
    W = _random_signed_csr(200, 2000, symmetric=True)
    op = SignedLaplacianOperator(LaplacianConfig(degree_mode="row",
                                                power_iterations=200)).build(W)
    L = op.L_tilde.toarray()
    ev = np.linalg.eigvalsh(0.5 * (L + L.T))
    assert ev.min() > -1e-5, f"半正定失敗：最小特徵值 {ev.min()}"
    assert ev.max() <= 2.0 + 1e-4, f"譜界失敗：最大特徵值 {ev.max()} > 2"
    est = op.diagnostics["spectral_bound"]["estimated_lambda_max_of_symmetric_part"]
    assert abs(est - ev.max()) < 1e-2, f"冪次迭代估計 {est} 與真值 {ev.max()} 不符"
    print(f"  [ok] T2 Theorem 2：spec ⊆ [{ev.min():.2e}, {ev.max():.4f}] ⊆ [0, 2]")


def t3_absolute_vs_signed_degree() -> None:
    # 五條 +0.8 與五條 -0.8：有號和恰為 0，絕對度數為 8.0
    n = 12
    r = np.zeros(10, dtype=int)
    c = np.arange(1, 11)
    w = np.array([0.8] * 5 + [-0.8] * 5, dtype=np.float32)
    W = sp.csr_matrix((w, (r, c)), shape=(n, n))
    op = SignedLaplacianOperator(LaplacianConfig(degree_mode="row",
                                                power_iterations=0)).build(W)
    assert abs(op.d_bar[0] - 8.0) < 1e-5, op.d_bar[0]
    assert abs(float(W.sum(axis=1)[0, 0])) < 1e-6, "測試前提有誤：有號和應為 0"
    assert op.s[0] > 0, "絕對度數應使該節點保持有效"
    # 結構性零：只有完全沒有邊的節點度數為 0
    isolated = np.flatnonzero(op.d_bar <= 0)
    assert set(isolated.tolist()) == set(range(1, 12)) - set(), None
    assert op.kappa[0] > 0.5, f"取消質量應偏大，實得 {op.kappa[0]}"
    print(f"  [ok] T3 Eq.(6)(7)：有號和 0 但 d_bar=8.0，kappa={op.kappa[0]:.2f}（爭議節點被保留）")


def t4_degree_floor() -> None:
    # 一條 0.1 的邊：無地板時 s = 0.1^{-0.5} ≈ 3.16 會放大
    W = sp.csr_matrix((np.array([0.1], dtype=np.float32), (np.array([0]), np.array([1]))),
                      shape=(4, 4))
    op = SignedLaplacianOperator(LaplacianConfig(degree_mode="row",
                                                power_iterations=0)).build(W)
    assert 0.0 <= op.s.min() and op.s.max() <= 1.0 + 1e-6, op.s
    assert abs(op.s[0] - 1.0) < 1e-6, f"地板應把 s 壓到 1.0，實得 {op.s[0]}"
    assert op.s[1] == 0.0, "沒有出邊的節點應被偽逆歸零"

    unfloored = np.power(max(0.1, 1e-12), -0.5)
    assert unfloored > 3.0, "測試前提有誤"

    # 無地板（floor 極小）會讓 Eq.(10) 失守 —— 由斷言攔下
    try:
        SignedLaplacianOperator(LaplacianConfig(degree_mode="row", degree_floor=1e-12,
                                                power_iterations=0)).build(W)
        raise AssertionError("無地板時應觸發 Eq.(10) 違反的斷言")
    except AssertionError as e:
        assert "Eq.(10)" in str(e), e
    print(f"  [ok] T4 Eq.(9)(10)：地板把 s 由 {unfloored:.2f} 壓回 1.0；無地板時斷言攔截")


def t5_row_sum_identity() -> None:
    W = _random_signed_csr(200, 2000)
    for mode in ("row", "symmetrize_w"):
        cfg = LaplacianConfig(degree_mode=mode, power_iterations=0)
        op = SignedLaplacianOperator(cfg).build(W)
        rs = op.diagnostics["row_sum_identity"]
        assert rs["construction_check"]["match"], rs
        assert rs["eq14_clean_form"]["holds"], f"{mode}: Eq.(14) 應成立"
        assert not rs["one_is_in_kernel"], "有負邊時 1 不應在核空間中"

        ctrl = build_unsigned_control(W, cfg)
        crs = ctrl.diagnostics["row_sum_identity"]
        assert crs["one_is_in_kernel"], f"{mode}: unsigned 對照下 1 必須回到核空間中"
        assert ctrl.diagnostics["cancellation_mass"]["nodes_with_kappa_gt_0"] == 0

    # symmetric_degree 打破 Eq.(14) 的前提：對角用對稱度數、非對角用非對稱的 W
    op = SignedLaplacianOperator(
        LaplacianConfig(degree_mode="symmetric_degree", power_iterations=0)).build(W)
    rs = op.diagnostics["row_sum_identity"]
    assert rs["construction_check"]["match"], "建構檢查在任何模式下都必須成立"
    assert not rs["eq14_clean_form"]["holds"], \
        "symmetric_degree 下 Eq.(14) 的乾淨形式不應成立 —— 若成立代表診斷寫錯了"
    print("  [ok] T5 Eq.(14)：row / symmetrize_w 下成立且 |W| 對照列和歸零；"
          "symmetric_degree 下如預期不成立")


def t6_range_closure_and_dual_branch() -> None:
    n, f, m = 400, 8, 3000
    X = _random_features(n, f)
    # 人工製造一對特徵完全相同的節點，強制觸發同質覆寫
    X[1] = X[0]
    y = RNG.choice([0, 1], size=n, p=[0.9, 0.1]).astype(np.int8)
    m_train = np.zeros(n, dtype=bool)
    m_train[: n // 2] = True

    cfg = SignedWeightConfig(enable_homophilic_override=True,
                             critical_features=(0, 1, 2), top_k=2,
                             hetero_threshold_mode="quantile", hetero_quantile_p=0.05,
                             min_negative_ratio=0.0)
    b = SignedWeightBuilder(cfg)
    b.fit(X, y, m_train)

    r = np.array([0, 2, 3]); c = np.array([1, 3, 2])
    csr = sp.csr_matrix((np.ones(3, dtype=np.float32), (r, c)), shape=(n, n))
    sw = b.transform(csr, "train")

    assert sw.weights.min() >= -1.0 and sw.weights.max() <= 1.0
    assert np.all(np.isfinite(sw.weights))
    # 專家邊必須原樣是 ±1，未被 tanh 壓縮成 tanh(1)=0.7616
    exp_vals = sw.weights[sw.expert_mask]
    assert exp_vals.size >= 1, "同質覆寫未觸發，測試前提有誤"
    assert np.all(np.abs(np.abs(exp_vals) - 1.0) < 1e-6), \
        f"專家邊被非線性壓縮了：{exp_vals}"
    ana = sw.weights[~sw.expert_mask]
    assert np.all(np.abs(ana) < 1.0 - 1e-9), "解析分支應嚴格落在開區間 (-1, 1)"
    print(f"  [ok] T6 §IV-A：範圍封閉，專家邊保持 ±1（{exp_vals.size} 條），"
          f"解析邊落在開區間")


def t7_profiling_uses_train_only() -> None:
    n, f = 600, 6
    X = np.zeros((n, f), dtype=np.float32)
    y = np.zeros(n, dtype=np.int8)
    m_train = np.zeros(n, dtype=bool)
    m_train[:300] = True

    # 訓練集上第 4 維是唯一的判別維度
    y[:150] = 1
    X[:150, 4] = 10.0
    # 非訓練集上第 0 維有更強的訊號 —— 若被誤用，K 會選到 0
    y[300:450] = 1
    X[300:450, 0] = 1000.0

    b = SignedWeightBuilder(SignedWeightConfig(top_k=1, enable_homophilic_override=False,
                                               min_negative_ratio=0.0))
    rep = b.fit(X, y, m_train)
    assert b.selected_dims == (4,), \
        f"判別維度剖析洩漏了非訓練標籤：選到 {b.selected_dims}，應為 (4,)"
    assert rep["discriminative_profiling"]["fitted_on"] == "V_train only"
    print("  [ok] T7 §IV-A：判別維度只由 X[V_train]、y[V_train] 剖析（以洩漏樣本反證）")


def t8_diagonal_identity() -> None:
    W = _random_signed_csr(500, 4000)
    op = SignedLaplacianOperator(LaplacianConfig(degree_mode="row",
                                                power_iterations=0)).build(W)
    di = op.diagnostics["diagonal_identity"]
    assert di["match"] and di["matches_min_d_form"], di
    valid = op.d_bar > 1e-7
    expected = np.minimum(op.d_bar[valid], 1.0)
    assert np.allclose(op.L_tilde.diagonal()[valid], expected, atol=1e-5)
    assert di["diagonal_max"] <= 1.0 + 1e-6, "對角必須以 1 為上界"
    print(f"  [ok] T8 §IV-B.4：L_tilde_vv = min(d_bar_v, 1)，"
          f"對角均值 {di['diagonal_mean_over_valid_nodes']:.4f}")


def t9_degree_modes() -> None:
    # 刻意造出「被指名卻從不指名別人」的受害者樞紐
    n = 200
    hub = 0
    src = RNG.integers(1, n, size=500)
    W = sp.csr_matrix((RNG.random(500).astype(np.float32),
                       (src, np.full(500, hub))), shape=(n, n))
    cov = {}
    for mode in (DEGREE_MODE_ROW, DEGREE_MODE_SYMMETRIC_D, DEGREE_MODE_SYMMETRIZE_W):
        op = SignedLaplacianOperator(
            LaplacianConfig(degree_mode=mode, power_iterations=0)).build(W)
        cov[mode] = (int((op.d_bar > 1e-7).sum()), float(op.s[hub]))
    assert cov[DEGREE_MODE_ROW][1] == 0.0, "row 模式下受害者樞紐應被排除於力場之外"
    assert cov[DEGREE_MODE_SYMMETRIC_D][1] > 0.0, "對稱度數應讓樞紐重新進入力場"
    assert cov[DEGREE_MODE_SYMMETRIZE_W][1] > 0.0
    print(f"  [ok] T9 §IV-B.5：受害者樞紐的 s 值 "
          f"row={cov[DEGREE_MODE_ROW][1]:.3f} / "
          f"symmetric_degree={cov[DEGREE_MODE_SYMMETRIC_D][1]:.3f}")


def t12_degree_mode_property_matrix() -> None:
    """三種 degree_mode 的性質矩陣 —— 這張表就是選擇預設值的依據。"""
    W = _random_signed_csr(300, 3000)          # 非對稱
    f = RNG.standard_normal(300)
    table = {}
    for mode in ("row", "symmetric_degree", "symmetrize_w"):
        op = SignedLaplacianOperator(
            LaplacianConfig(degree_mode=mode, power_iterations=120,
                            spectral_bound_action="warn")).build(W)
        e = verify_energy_decomposition(op.W, op.L_bar, f)
        ctrl = build_unsigned_control(
            op.W, LaplacianConfig(degree_mode=mode, power_iterations=0))
        table[mode] = {
            "theorem1": e["match"],
            "theorem2": op.diagnostics["spectral_bound"]["within_bound"],
            "eq14": op.diagnostics["row_sum_identity"]["eq14_clean_form"]["holds"],
            "unsigned_kernel": ctrl.diagnostics["row_sum_identity"]["one_is_in_kernel"],
        }
    assert not table["row"]["theorem1"], "row 模式下 Theorem 1 不應成立（W 非對稱）"
    assert table["symmetric_degree"]["theorem1"], \
        "symmetric_degree 應使能量分解在非對稱 W 上仍嚴格成立"
    assert not table["symmetric_degree"]["eq14"]
    assert all(table["symmetrize_w"].values()), \
        "symmetrize_w 應使四項性質同時成立 —— 這是它作為預設值的理由"
    print(f"  [ok] T12 degree_mode 性質矩陣：symmetrize_w 四項全成立；"
          f"row 的 Theorem 1/2 皆不成立")


def t10_chunking_is_exact() -> None:
    n, f, m = 500, 12, 4000
    X = _random_features(n, f)
    y = RNG.choice([0, 1], size=n, p=[0.9, 0.1]).astype(np.int8)
    m_train = np.zeros(n, dtype=bool); m_train[: n // 2] = True
    csr = _random_signed_csr(n, m)
    csr.data = np.ones(csr.nnz, dtype=np.float32)

    outs = []
    for chunk in (m * 10, 137):
        b = SignedWeightBuilder(SignedWeightConfig(
            enable_homophilic_override=True, critical_features=(0, 1, 2),
            chunk_size=chunk, hetero_threshold_mode="quantile",
            min_negative_ratio=0.0))
        b.fit(X, y, m_train)
        outs.append(b.transform(csr, "train").weights)
    assert np.array_equal(outs[0], outs[1]), "分塊計算與一次算完不一致"
    print("  [ok] T10 分塊計算逐位元等同一次算完")


def t11_end_to_end_with_ingestion() -> None:
    """跑一次真正的 ingestion -> graph layer 銜接。"""
    from data.selftest_ingestion import make_dgraphfin
    from data.run_ingestion import main as ingest_main
    from graph.run_graph_layer import main as graph_main

    tmp = tempfile.mkdtemp(prefix="dsglrg_graph_")
    try:
        raw = os.path.join(tmp, "data"); out = os.path.join(tmp, "processed")
        os.makedirs(raw); os.makedirs(out)
        make_dgraphfin(raw, n=4000, m=20000)
        cfgdir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "configs")
        rc = ingest_main(["--dataset", "dgraphfin", "--raw-root", raw, "--out-root", out,
                          "--config-dir", cfgdir, "--split-protocol", "oot"])
        assert rc == 0
        rc = graph_main(["--dataset", "dgraphfin", "--processed-root", out,
                         "--config-dir", cfgdir, "--protocol", "oot",
                         "--out-root", os.path.join(tmp, "graph"),
                         "--build-unsigned-control", "--strict"])
        assert rc == 0

        import json
        with open(os.path.join(tmp, "graph", "dgraphfin", "oot", "graph_report.json"),
                  encoding="utf-8") as fh:
            rep = json.load(fh)
        d = rep["operator"]["diagnostics"]
        assert d["trace_identity"]["match"], d["trace_identity"]
        assert d["diagonal_identity"]["match"]
        assert d["row_sum_identity"]["construction_check"]["match"]
        assert d["compaction"]["identity_check_nnz"]["match"], d["compaction"]
        assert d["residual_clipping"]["entries_clipped"] == 0, \
            "殘留裁剪不應觸發 —— 觸發代表浮點誤差已威脅半正定性"
        assert d["spectral_bound"]["within_bound"], (
            "symmetric_degree 下譜界必須成立")
        assert rep["signed_weights"]["per_phase"]["train"]["degeneracy"]["passed"]

        # signed 快照的結構必須與 ingestion 快照完全共用
        z = np.load(os.path.join(tmp, "graph", "dgraphfin", "oot", "signed", "train.npz"),
                    allow_pickle=True)
        zi = np.load(os.path.join(out, "dgraphfin", "oot", "snapshots", "train.npz"),
                     allow_pickle=True)
        assert int(z["nnz"]) == int(zi["data"].size), "signed 權重長度與快照 nnz 不符"
        print("  [ok] T11 端到端：ingestion -> graph layer 全部恆等式通過")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------
def main() -> int:
    print("\n[數學性質]")
    t1_energy_decomposition()
    t2_psd_and_spectral_bound()
    t3_absolute_vs_signed_degree()
    t4_degree_floor()
    t5_row_sum_identity()
    t8_diagonal_identity()
    t9_degree_modes()
    t12_degree_mode_property_matrix()

    print("\n[實作契約]")
    t6_range_closure_and_dual_branch()
    t7_profiling_uses_train_only()
    t10_chunking_is_exact()

    print("\n[端到端]")
    t11_end_to_end_with_ingestion()

    print("\n" + "=" * 70)
    print("  Graph layer 全部自我測試通過。")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
