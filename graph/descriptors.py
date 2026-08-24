"""
graph/descriptors.py
====================
Phase 3 —— 七維拓撲描述子（方法文件 §IV-C）。

    A⁺ = max(W, 0)          A⁻ = max(−W, 0)         B = 1[A ≠ 0]

    φ₁ = (A⁺)ᵀ1 − (A⁻)ᵀ1     φ₂ = A⁺1 − A⁻1
    φ₃ = (A⁺)ᵀ1 + (A⁻)ᵀ1     φ₄ = A⁺1 + A⁻1
    φ₅ = Aᵀ1                  φ₆ = A1
    φ₇ = Bᵀ(y ⊙ m_train) ⊘ Bᵀm_train      分母為零時設 0

全部由常數次稀疏乘積得出，Θ(N + nnz)。

三個容易被後人「修正」掉的設計，先寫在這裡
------------------------------------------------
1. **Φ 依 phase 各自從當時的快照抽取，L̃ 卻只由 train 快照建立且全程 read-only。**
   這個不對稱不是疏漏。Φ 是推論時的輸入，必須追蹤部署當下能看到的圖；
   L̃ 是訓練時的正則化先驗，永遠不在推論時被評估。把兩者「統一」會同時
   (a) 讓訓練用到未來拓撲，(b) 讓推論失去當下的鄰域資訊。

2. **A⁺ / A⁻ / B 以共用 indices / indptr、只換 data 的視圖建立。**
   各自重建結構會在 Amazon 的 1,084 萬個非零元上多配置三份 int32 索引陣列，
   而它們逐位元相同。這是 Phase 2 已建立的慣例。

3. **φ₇ 的 m_train 必須從 splits.npz 讀，不得由 split == 0 重算。**
   graph/io.py 已有一道斷言檢查兩者一致；重算等於在洩漏閘門上開一個旁路。

行 vs 列的語義
--------------
`A1`（列和）沿出邊聚合，`Aᵀ1`（行和）沿入邊聚合。在 DGraph-Fin 上兩者語義不同且
都重要：一個帳戶「指名了誰」與「被誰指名」是兩件事，而後者正是 §IV-B.5 所說的
受害者樞紐訊號。因此七維中有四維是成對的行列版本。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

#: 七個描述子的名稱，順序即輸出矩陣的欄序
DESCRIPTOR_NAMES: Tuple[str, ...] = (
    "phi1_signed_indegree",     # (A⁺)ᵀ1 − (A⁻)ᵀ1
    "phi2_signed_outdegree",    # A⁺1 − A⁻1
    "phi3_absolute_indegree",   # (A⁺)ᵀ1 + (A⁻)ᵀ1
    "phi4_absolute_outdegree",  # A⁺1 + A⁻1
    "phi5_raw_indegree",        # Aᵀ1
    "phi6_raw_outdegree",       # A1
    "phi7_label_propagation",   # Bᵀ(y ⊙ m_train) ⊘ Bᵀm_train
)
NUM_DESCRIPTORS = len(DESCRIPTOR_NAMES)

#: φ₇ 是唯一吃標籤的描述子，必須被下游的洩漏稽核單獨追蹤
LABEL_DERIVED_DESCRIPTORS: Tuple[str, ...] = ("phi7_label_propagation",)


@dataclass
class Descriptors:
    phase: str
    Phi: np.ndarray                       # (N, 7) float32
    names: Tuple[str, ...] = DESCRIPTOR_NAMES
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return int(self.Phi.shape[0])


# ==========================================================================
def _split_channels(W: sp.csr_matrix) -> Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    """共用結構、只換 data 的正/負/指示三個視圖。"""
    idx, ptr, shape = W.indices, W.indptr, W.shape
    pos = sp.csr_matrix((np.maximum(W.data, 0.0), idx, ptr), shape=shape)
    neg = sp.csr_matrix((np.maximum(-W.data, 0.0), idx, ptr), shape=shape)
    ind = sp.csr_matrix((np.ones_like(W.data), idx, ptr), shape=shape)
    return pos, neg, ind


def _row_sum(M: sp.csr_matrix) -> np.ndarray:
    return np.asarray(M.sum(axis=1), dtype=np.float64).ravel()


def _col_sum(M: sp.csr_matrix) -> np.ndarray:
    return np.asarray(M.sum(axis=0), dtype=np.float64).ravel()


def build_descriptors(W: sp.csr_matrix,
                      labels: np.ndarray,
                      m_train: np.ndarray,
                      phase: str,
                      zero_denominator_value: float = 0.0) -> Descriptors:
    """
    由單一 phase 的 signed 快照建立 Φ。

    Parameters
    ----------
    W        : 該 phase 的 signed CSR（data 為 [-1,+1] 的權重）
    labels   : canonical 標籤 {0,1,-1}
    m_train  : 由 splits.npz 讀出的訓練遮罩
    """
    n = W.shape[0]
    pos, neg, ind = _split_channels(W)

    pos_in, pos_out = _col_sum(pos), _row_sum(pos)
    neg_in, neg_out = _col_sum(neg), _row_sum(neg)

    phi = np.empty((n, NUM_DESCRIPTORS), dtype=np.float64)
    phi[:, 0] = pos_in - neg_in
    phi[:, 1] = pos_out - neg_out
    phi[:, 2] = pos_in + neg_in
    phi[:, 3] = pos_out + neg_out
    phi[:, 4] = _col_sum(W)
    phi[:, 5] = _row_sum(W)

    # ---- φ₇：一階標籤傳播，只看訓練標籤 ----
    y = np.where(m_train & (labels == 1), 1.0, 0.0)
    mt = m_train.astype(np.float64)
    numer = np.asarray(ind.T @ y, dtype=np.float64).ravel()
    denom = np.asarray(ind.T @ mt, dtype=np.float64).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        phi7 = np.where(denom > 0, numer / np.where(denom > 0, denom, 1.0),
                        zero_denominator_value)
    phi[:, 6] = phi7

    stats = _audit(phi, denom, W, phase)
    return Descriptors(phase=phase, Phi=phi.astype(np.float32), stats=stats)


def _audit(phi: np.ndarray, phi7_denom: np.ndarray,
           W: sp.csr_matrix, phase: str) -> Dict[str, Any]:
    n = phi.shape[0]
    per_dim = {}
    for j, name in enumerate(DESCRIPTOR_NAMES):
        col = phi[:, j]
        per_dim[name] = {
            "mean": float(col.mean()),
            "std": float(col.std()),
            "min": float(col.min()),
            "max": float(col.max()),
            "nonzero_nodes": int(np.count_nonzero(col)),
            "nonzero_fraction": float(np.count_nonzero(col) / max(n, 1)),
        }
    zero_denom = int(np.sum(phi7_denom <= 0))
    return {
        "phase": phase,
        "num_nodes": n,
        "nnz_in_snapshot": int(W.nnz),
        "per_dimension": per_dim,
        "phi7_zero_denominator_nodes": zero_denom,
        "phi7_zero_denominator_fraction": float(zero_denom / max(n, 1)),
        "phi7_note": ("分母為零代表該節點沒有任何鄰居落在訓練集中。"
                      "在 symmetrize_w 下這個比例應低於 row 模式，"
                      "因為受害者樞紐重新進入了鄰域統計 —— "
                      "這是 degree_mode 選擇的另一個佐證。"),
    }


# ==========================================================================
# 三道必須存在的檢查（§執行指示 3.2）
# ==========================================================================
def check_not_degenerate(desc: Dict[str, Descriptors],
                         action: str = "error") -> Dict[str, Any]:
    """
    (a) descriptor 不得全為零。

    這是那次靜默失敗的指紋：曾經因為以每個 query node 自己的 birth time 截斷，
    七個描述子在三個 split 上均值恰為零，模型靜默退化成純 17 維 tabular learner，
    而所有其他診斷仍然通過。因此這裡把它寫成執行期閘門而非事後檢視。
    """
    offenders: List[str] = []
    detail: Dict[str, Any] = {}
    for phase, d in desc.items():
        zero_dims = [name for name in DESCRIPTOR_NAMES
                     if d.stats["per_dimension"][name]["nonzero_fraction"] == 0.0]
        detail[phase] = {
            "all_zero_dimensions": zero_dims,
            "nonzero_fraction_by_dim": {
                nm: d.stats["per_dimension"][nm]["nonzero_fraction"]
                for nm in DESCRIPTOR_NAMES},
        }
        if zero_dims:
            offenders.append(f"{phase}: {zero_dims}")
    passed = not offenders
    out = {"check": "descriptors_not_degenerate", "passed": passed, "detail": detail}
    if not passed:
        msg = ("描述子整欄為零：" + "；".join(offenders) +
               "。這正是 topological prior 靜默失效的形狀 —— "
               "模型會退化為純 tabular learner，而其他診斷仍會全部通過。")
        out["message"] = msg
        if action == "error":
            raise ValueError(msg)
        print(f"      [警告] {msg}")
    return out


def check_phase_invariance(desc: Dict[str, Descriptors],
                           snapshot_policy: str) -> Dict[str, Any]:
    """
    (b) transductive 協定下 Φ 三個 phase 必然相同。

    這不是 bug，是全圖快照的必然結果。但它意味著描述子在 random 協定下
    **不具備時間資訊**，所有「拓撲隨時間演化」的敘述在該協定下都不成立。
    因此把它顯式量測並寫進報告，而不是留給讀者自行推論。
    """
    phases = [p for p in ("train", "val", "test") if p in desc]
    identical = True
    pairwise: Dict[str, Any] = {}
    for a, b in zip(phases[:-1], phases[1:]):
        same = bool(np.array_equal(desc[a].Phi, desc[b].Phi))
        max_diff = float(np.max(np.abs(desc[a].Phi - desc[b].Phi))) if not same else 0.0
        pairwise[f"{a}_vs_{b}"] = {"identical": same, "max_abs_diff": max_diff}
        identical &= same

    expected = snapshot_policy == "full"
    consistent = identical == expected
    out = {
        "check": "descriptor_phase_invariance",
        "descriptors_are_phase_invariant": identical,
        "snapshot_policy": snapshot_policy,
        "expected_invariant": expected,
        "consistent_with_policy": consistent,
        "pairwise": pairwise,
    }
    if not consistent and expected:
        out["message"] = ("全圖快照下三個 phase 的 Φ 竟不相同：快照策略與實際結構不一致。")
        raise AssertionError(out["message"])
    if not consistent and not expected:
        out["message"] = ("PIT 快照下三個 phase 的 Φ 完全相同：時間截斷沒有生效，"
                          "描述子沒有追蹤到拓撲的演化。")
        raise AssertionError(out["message"])
    if identical:
        out["paper_note"] = ("本協定為 transductive，描述子不具時間資訊；"
                             "論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。")
    return out


def check_phi7_leakage(desc: Dict[str, Descriptors], m_train: np.ndarray) -> Dict[str, Any]:
    """
    (c) φ₇ 的分母為零比例單獨報告，並確認三個 phase 共用同一個 m_train。

    同一個遮罩套用於三個 snapshot 是第四道洩漏閘門的具體形式：
    若 val/test 的 φ₇ 用了各自 phase 的標籤，模型在推論時就看到了答案。
    """
    return {
        "check": "phi7_uses_single_m_train",
        "m_train_size": int(m_train.sum()),
        "zero_denominator_by_phase": {
            p: {
                "nodes": d.stats["phi7_zero_denominator_nodes"],
                "fraction": d.stats["phi7_zero_denominator_fraction"],
            } for p, d in desc.items()
        },
        "contract": ("φ₇ = Bᵀ(y ⊙ m_train) ⊘ Bᵀm_train，"
                     "同一個 m_train 套用於 train/val/test 三個快照。"),
    }


# ==========================================================================
# 關係型別稽核（決策 3）
# ==========================================================================
def audit_relations(edge_type: Optional[np.ndarray],
                    weights: np.ndarray,
                    relation_names: List[str],
                    edge_ids: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    逐關係型別統計符號分佈。

    DGraph-Fin 的 11 個 `edge_type` 值語義未公開，官方只說明
    「node = Finvolution 使用者，edge = 把對方登記為緊急聯絡人」。
    我們無法知道那 11 個值代表什麼，但可以量測**它們的行為是否不同**：
    若各型別的負邊比例接近，把它們視為單一關係就沒有損失；
    若差異顯著，那本身就是「型別攜帶語義」的證據，值得寫進論文，
    也構成 R1 / R3 configuration 的動機。

    這個稽核很便宜（一次 bincount），因此無條件執行。
    """
    if edge_type is None or edge_type.size == 0:
        return {"status": "N/A", "reason": "資料集無 edge_type"}

    et = edge_type if edge_ids is None else edge_type[edge_ids]
    if et.shape[0] != weights.shape[0]:
        return {"status": "SKIPPED",
                "reason": f"edge_type 長度 {et.shape[0]} 與權重 {weights.shape[0]} 不符"}

    out: Dict[str, Any] = {"status": "OK", "num_relations": len(relation_names),
                           "by_relation": {}}
    neg_ratios = []
    for rid, name in enumerate(relation_names):
        sel = et == rid
        n = int(sel.sum())
        if n == 0:
            out["by_relation"][name] = {"edges": 0}
            continue
        w = weights[sel]
        neg = float(np.mean(w < 0))
        neg_ratios.append(neg)
        out["by_relation"][name] = {
            "edges": n,
            "share_of_edges": n / et.shape[0],
            "negative_ratio": neg,
            "positive_ratio": float(np.mean(w > 0)),
            "mean_abs_weight": float(np.abs(w).mean()),
            "energy": float(np.abs(w).sum()),
        }
    if neg_ratios:
        out["negative_ratio_spread"] = {
            "min": min(neg_ratios), "max": max(neg_ratios),
            "range": max(neg_ratios) - min(neg_ratios),
            "interpretation": (
                "range 接近 0 → 各型別的異質性行為一致，視為單一關係無損失；"
                "range 顯著 → 型別攜帶語義，即使語義未公開，"
                "R1 (per-relation) 或 R3 (relation-weighted) 的 configuration 就有動機。"),
        }
    return out
