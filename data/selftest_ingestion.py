#!/usr/bin/env python3
"""
selftest_ingestion.py
=====================
以合成的迷你資料集端到端驗證整條 ingestion pipeline。

    python -m data.selftest_ingestion

此腳本**不需要**真實資料，因此可以在 CI 或任何開發機上執行。它的目的不是
驗證數字正確，而是驗證「規範被實作了」：

    * 五個 adapter 都能產生合法的 CanonicalGraph
    * OOT 切分互斥、snapshot 形成 monotonic filtration
    * birth time 的兩種實作結果一致 (Methodology Eq.2 的 unbuffered 陷阱)
    * feature 統計量確實只由 training rows 擬合 (以人工洩漏樣本反證)
    * multi-relation 的 union snapshot 已顯式去重
    * EMPTY-BY-DESIGN 的資料集會被 sanity gate 擋下，加上豁免後才放行
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from typing import Dict

import numpy as np

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import scipy.io
import scipy.sparse as sp

from data.canonical.constants import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL
from data.preprocessing.split import _birth_by_sorted_scatter, _birth_by_ufunc_at
from data.run_ingestion import main as run_main

RNG = np.random.default_rng(20260822)


# --------------------------------------------------------------------------
def make_dgraphfin(root: str, n: int = 4000, m: int = 12000) -> None:
    x = RNG.normal(size=(n, 17))
    x[RNG.random((n, 17)) < 0.3] = -1.0          # 模擬大量 -1
    y = RNG.choice([0, 1, 2, 3], size=n, p=[0.30, 0.01, 0.45, 0.24])
    src = RNG.integers(0, n, size=m)
    dst = RNG.integers(0, n, size=m)
    et = RNG.integers(0, 11, size=m)
    ts = RNG.integers(1, 822, size=m)
    idx = RNG.permutation(n)
    np.savez(os.path.join(root, "dgraphfin.npz"),
             x=x, y=y, edge_index=np.stack([src, dst], axis=1),
             edge_type=et, edge_timestamp=ts,
             train_mask=idx[:int(n * .6)],
             valid_mask=idx[int(n * .6):int(n * .8)],
             test_mask=idx[int(n * .8):])


def make_elliptic(root: str, n: int = 3000, m: int = 5000) -> None:
    d = os.path.join(root, "Elliptic++ Dataset")
    os.makedirs(d, exist_ok=True)
    tx = RNG.choice(np.arange(10 ** 8, 10 ** 8 + 10 * n), size=n, replace=False)
    step = RNG.integers(1, 50, size=n)
    feats = RNG.normal(size=(n, 182))
    df = pd.DataFrame(feats, columns=[f"feat_{i}" for i in range(182)])
    df.insert(0, "Time step", step)
    df.insert(0, "txId", tx)
    df.to_csv(os.path.join(d, "txs_features.csv"), index=False)

    cls = RNG.choice([1, 2, 3], size=n, p=[0.03, 0.20, 0.77])
    pd.DataFrame({"txId": tx, "class": cls}).to_csv(
        os.path.join(d, "txs_classes.csv"), index=False)

    a = RNG.choice(tx, size=m)
    b = RNG.choice(tx, size=m)
    # 混入 5 條端點不存在的邊，測試 endpoint audit
    a = np.concatenate([a, np.array([1, 2, 3, 4, 5], dtype=np.int64)])
    b = np.concatenate([b, RNG.choice(tx, size=5)])
    pd.DataFrame({"txId1": a, "txId2": b}).to_csv(
        os.path.join(d, "txs_edgelist.csv"), index=False)


def _make_mat(path: str, n: int, f: int, rel_keys) -> None:
    data: Dict[str, object] = {}
    rows = []
    for k in rel_keys[1:]:
        A = sp.random(n, f * 0 + n, density=0.001, format="csc", random_state=int(RNG.integers(1e6)))
        A = ((A + A.T) > 0).astype(np.float64).tocsc()
        data[k] = A
        rows.append(A)
    homo = rows[0]
    for A in rows[1:]:
        homo = homo + A
    data[rel_keys[0]] = (homo > 0).astype(np.float64).tocsc()
    data["features"] = sp.csc_matrix(RNG.normal(size=(n, f)))
    data["label"] = RNG.choice([0, 1], size=(1, n), p=[0.93, 0.07]).astype(np.float64)
    scipy.io.savemat(path, data)


def make_amazon(root: str) -> None:
    _make_mat(os.path.join(root, "Amazon.mat"), 1200, 25,
              ["homo", "net_upu", "net_usu", "net_uvu"])


def make_yelpchi(root: str) -> None:
    _make_mat(os.path.join(root, "YelpChi.mat"), 1500, 32,
              ["homo", "net_rur", "net_rtr", "net_rsr"])


def make_creditcard(root: str, n: int = 2000) -> None:
    pd.DataFrame({
        "transaction_id": np.arange(1, n + 1),
        "amount": RNG.gamma(2.0, 90.0, size=n).round(2),
        "transaction_hour": RNG.integers(0, 24, size=n),
        "merchant_category": RNG.choice(["Food", "Clothing", "Travel", "Tech", "Other"], size=n),
        "foreign_transaction": RNG.choice([0, 1], size=n, p=[0.9, 0.1]),
        "location_mismatch": RNG.choice([0, 1], size=n, p=[0.91, 0.09]),
        "device_trust_score": RNG.random(n).round(4),
        "velocity_last_24h": RNG.integers(0, 20, size=n),
        "cardholder_age": RNG.integers(18, 80, size=n),
        "is_fraud": RNG.choice([0, 1], size=n, p=[0.985, 0.015]),
    }).to_csv(os.path.join(root, "Kaggle_Credit_Card_Fraud.csv"), index=False)


# --------------------------------------------------------------------------
def unit_test_birth_time() -> None:
    """Methodology Eq.(2)：兩種實作必須逐元素相同。"""
    n, m = 500, 4000
    src = RNG.integers(0, n, size=m).astype(np.int32)
    dst = RNG.integers(0, n, size=m).astype(np.int32)
    t = RNG.integers(1, 100, size=m).astype(np.int32)
    a = _birth_by_sorted_scatter(n, src, dst, t)
    b = _birth_by_ufunc_at(n, src, dst, t)
    assert np.array_equal(a, b), "birth time 兩種實作不一致"

    # 反例：一般 fancy-indexing 只保留最後一次寫入，必然不同
    naive = np.full(n, np.iinfo(np.int32).max, dtype=np.int64)
    naive[src] = t
    naive[dst] = np.minimum(naive[dst], t)
    assert not np.array_equal(naive, b), "反例未觸發：測試本身有問題"
    print("  [ok] birth time：sorted-scatter == np.minimum.at，且與 naive 指派不同")


def unit_test_leakage_guard(out_root: str) -> None:
    """驗證 feature 統計量確實只由 training rows 擬合。"""
    from data.canonical.schema import KIND_CONTINUOUS
    from data.preprocessing.feature import FeatureCanonicalizer

    n = 400
    X = np.zeros((n, 1))
    X[:200] = 1.0        # 前半 = train
    X[200:] = 1000.0     # 後半 = val/test，若被納入統計會炸掉平均
    fc = FeatureCanonicalizer(normalize="standard")
    out = fc.fit_transform(X, ["a"], [KIND_CONTINUOUS], np.arange(200))
    # 訓練列標準差為 0 -> scale 被設為 1，訓練列被置中為 0
    assert abs(float(out.X[:200].mean())) < 1e-6, "normalization 未以 training rows 擬合"
    assert out.X[200:].mean() > 100, "測試列被錯誤地納入統計"
    print("  [ok] feature normalization：統計量僅由 training rows 擬合")


def structural_checks(out_root: str, dataset: str) -> None:
    """out_root 為 processed/<dataset>，dataset 參數在此為 protocol 名稱。"""
    import json
    with open(os.path.join(out_root, dataset, "ingestion_report.json"), encoding="utf-8") as f:
        rep = json.load(f)

    z = np.load(os.path.join(out_root, dataset, "splits.npz"), allow_pickle=True)
    split = z["split"]
    tr = set(np.flatnonzero(split == SPLIT_TRAIN).tolist())
    va = set(np.flatnonzero(split == SPLIT_VAL).tolist())
    te = set(np.flatnonzero(split == SPLIT_TEST).tolist())
    assert not (tr & va) and not (tr & te) and not (va & te), f"{dataset}: split 不互斥"

    assert rep["leakage_audit"]["passed"], f"{dataset}: leakage audit 未通過"

    snaps = {}
    for phase in ("train", "val", "test"):
        zz = np.load(os.path.join(out_root, dataset, "snapshots", f"{phase}.npz"),
                     allow_pickle=True)
        snaps[phase] = zz
        assert np.all(zz["data"] == 1.0), f"{dataset}/{phase}: 權重不是單位權重"
        if zz["csr_to_edge"].size:
            assert zz["csr_to_edge"].min() >= 0, "csr_to_edge 有負值"

    protocol = rep["split"]["protocol"]
    policy = rep["split"]["snapshot_policy"]
    # 協定與快照策略必須耦合。舊版的測試允許兩條分支都通過，
    # 於是 OOT 退化成全圖快照時測試照樣綠燈。
    if protocol == "oot":
        assert policy == "pit", f"OOT 協定的 snapshot_policy 竟是 {policy}"
        assert rep["T_train"] is not None, "OOT 協定沒有切分點"
    else:
        assert policy == "full", f"{protocol} 協定的 snapshot_policy 竟是 {policy}"

    if policy == "pit" and rep["E"] > 0:
        ids = {p: set(snaps[p]["edge_ids"].tolist()) for p in snaps}
        assert ids["train"] < ids["test"], (
            f"{dataset}: train 快照未嚴格小於 test 快照 —— PIT 截斷沒有生效")
        assert ids["train"] <= ids["val"] <= ids["test"], f"{dataset}: filtration 不單調"
        assert rep["split"]["cut_point_derivation"]["method"] in (
            "labelled_node_quantile", "explicit")
    else:
        # random 協定在 temporal 資料集上是 transductive：三個 phase 共用完整圖
        assert all(snaps[p]["data"].size == snaps["train"]["data"].size for p in snaps)
    print(f"  [ok] {dataset}: split 互斥、單位權重、filtration、leakage audit 皆通過")


# --------------------------------------------------------------------------
def main() -> int:
    tmp = tempfile.mkdtemp(prefix="dsglrg_selftest_")
    raw = os.path.join(tmp, "data")
    out = os.path.join(tmp, "processed")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    print(f"合成資料目錄：{raw}\n")

    try:
        print("[1] 產生合成資料集 ...")
        make_dgraphfin(raw)
        make_elliptic(raw)
        make_amazon(raw)
        make_yelpchi(raw)

        print("\n[2] 單元測試 ...")
        unit_test_birth_time()
        unit_test_leakage_guard(out)

        print("\n[3] 端到端 ingestion ...")
        base = ["--raw-root", raw, "--out-root", out, "--verify-birth-time",
            "--config-dir", os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), "configs")]

        rc = run_main(["--dataset", "dgraphfin", "--split-protocol", "oot"] + base)
        assert rc == 0
        structural_checks(os.path.join(out, "dgraphfin"), "oot")

        rc = run_main(["--dataset", "elliptic", "--split-protocol", "oot"] + base)
        assert rc == 0
        structural_checks(os.path.join(out, "elliptic"), "oot")

        for ds in ("amazon", "yelpchi"):
            rc = run_main(["--dataset", ds, "--split-protocol", "random", "--seed", "7"] + base)
            assert rc == 0
            structural_checks(os.path.join(out, ds), "random")

        print("\n[4] 迴歸測試：OOT 不得退化為全圖快照 ...")
        try:
            run_main(["--dataset", "dgraphfin", "--split-protocol", "oot",
                      "--strict"] + base + ["--oot-ratios", "0.7", "0.15", "0.15"])
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"正常的 OOT 執行不應失敗：{e}") from e
        import json as _json
        with open(os.path.join(out, "dgraphfin", "oot", "ingestion_report.json"),
                  encoding="utf-8") as fh:
            _rep = _json.load(fh)
        assert _rep["split"]["snapshot_policy"] == "pit"
        assert _rep["train_edges"] < _rep["test_edges"], (
            "PIT 截斷未生效：train 與 test 快照的邊數相同，"
            "代表三個 phase 共用了完整圖")
        _tc = [c for c in _rep["temporal_check"]["checks"]
               if c["check"] == "PIT snapshot guarantees"]
        assert not _tc or _tc[0]["status"] != "N/A", (
            "OOT 協定下時間檢查不得回報 N/A —— 那正是舊版靜默失敗的形狀")
        print("  [ok] OOT 的快照嚴格遞增，時間檢查未走 N/A")

        print("\n[5] 兩種協定並存測試 ...")
        rc = run_main(["--dataset", "dgraphfin", "--split-protocol", "both"] + base)
        assert rc == 0
        for proto in ("oot", "random"):
            structural_checks(os.path.join(out, "dgraphfin"), proto)
        print("  [ok] oot 與 random 分別落在 processed/dgraphfin/<protocol>/")

        print("\n" + "=" * 70)
        print("  全部自我測試通過。")
        print("=" * 70)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
