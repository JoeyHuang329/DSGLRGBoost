"""
preprocessing/feature.py
========================
Feature Canonicalization (Ingestion Regulation §6)。

七條規範，逐條對應到本檔案的實作：

    1. 移除純 identifier              -> adapter 已完成；此處以 assert 複查
    2. 明確區分 continuous/categorical/binary -> FeatureKindTable
    3. 缺失值統一表示                  -> 一律轉為 np.nan
    4. 無限值轉換或排除                -> inf -> nan，計數後報告
    5. dtype 最終轉為 float32          -> DTYPE_FEATURE
    6. normalization 只能由 training set fit
    7. validation/test 只能套用 training statistics

第 6、7 條是本模組存在的唯一理由。所有統計量 (median / mean / std /
category vocabulary / category frequency) 都只在 `fit(train_idx)` 中計算，
`transform()` 對全體節點套用同一組統計量。任何以全體資料計算的統計量
都會構成 preprocessing leakage。

**不做的事**：feature selection、PCA、target encoding、以及任何
label-dependent 的構造。Methodology §IV-A 的判別維度剖析 (Delta_j) 雖然
也只吃 training labels，但它屬於 graph layer 的 signed weight 構造，
不屬於 ingestion。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore

from ..canonical.constants import DTYPE_FEATURE, review
from ..canonical.schema import (
    KIND_BINARY,
    KIND_CATEGORICAL,
    KIND_CONTINUOUS,
    KIND_IDENTIFIER,
)

PROVENANCE_RAW = "raw"
PROVENANCE_ENCODED = "encoded_from_raw"
#: 唯一被允許的 label-derived 特徵欄位白名單 —— ingestion 階段為空。
#: graph layer 的 phi_7 (first-order label propagation) 會加進來，
#: 且必須以 m_train 遮罩，見 Methodology Eq.(15)。
PROVENANCE_LABEL_DERIVED_WHITELIST: Tuple[str, ...] = ()


@dataclass
class FeatureOutput:
    X: np.ndarray
    names: List[str]
    kinds: List[str]
    provenance: List[str]
    stats: Dict[str, Any] = field(default_factory=dict)


class FeatureCanonicalizer:
    """訓練集擬合、全體套用的特徵正規化器。"""

    def __init__(self,
                 normalize: str = review("<<REVIEW:FEATURE_NORMALIZATION>>"),
                 nan_policy: str = "keep",
                 categorical_max_cardinality: int = 16) -> None:
        if normalize not in ("none", "standard", "robust"):
            raise ValueError(f"未知的 normalize: {normalize}")
        if nan_policy not in ("keep", "median"):
            raise ValueError(f"未知的 nan_policy: {nan_policy}")
        self.normalize = normalize
        self.nan_policy = nan_policy
        self.cat_max_card = int(categorical_max_cardinality)
        self._fitted = False
        self._vocab: Dict[str, np.ndarray] = {}
        self._freq: Dict[str, Dict[Any, float]] = {}
        self._center: Optional[np.ndarray] = None
        self._scale: Optional[np.ndarray] = None
        self._median: Optional[np.ndarray] = None
        self._layout: List[Tuple[str, str, str]] = []   # (out_name, src_col, kind)

    # ------------------------------------------------------------------
    def fit_transform(self, features, names: List[str], kinds: List[str],
                      train_idx: np.ndarray) -> FeatureOutput:
        if KIND_IDENTIFIER in kinds:
            raise AssertionError("identifier 欄位不得進入 feature pipeline (Regulation §6.1)。")
        if len(names) != len(kinds):
            raise ValueError("feature_names 與 feature_kinds 長度不一致。")
        if train_idx.size == 0:
            raise AssertionError("training index 為空：無法在不洩漏的前提下擬合任何統計量。")

        columns = self._as_columns(features, names)
        raw_stats = self._raw_stats(columns, names, kinds, train_idx)

        # ---- 類別欄位：以 training rows 建立詞彙表 --------------------------
        blocks: List[np.ndarray] = []
        out_names: List[str] = []
        out_kinds: List[str] = []
        out_prov: List[str] = []
        encoding_report: Dict[str, Any] = {}

        # 快速路徑：全數值且無類別欄位時直接複製整個矩陣。
        # 逐欄拆解再以 float64 concatenate 會在 DGraph-Fin (3.7M x 17) 上
        # 產生約 0.5 GB 的暫時配置，違反 Methodology §III-C 的 <1 GB 記憶體帳本。
        numeric_fast_path = (
            KIND_CATEGORICAL not in kinds
            and not (pd is not None and isinstance(features, pd.DataFrame))
            and np.asarray(features).dtype.kind in "fiub"
        )
        if numeric_fast_path:
            X = np.array(features, dtype=DTYPE_FEATURE, copy=True)
            out_names = list(names)
            out_kinds = list(kinds)
            out_prov = [PROVENANCE_RAW] * len(names)
            blocks = []
        else:
            X = None  # 由下方逐欄組裝

        for name, kind in ([] if numeric_fast_path else zip(names, kinds)):
            col = columns[name]
            if kind == KIND_CATEGORICAL:
                mats, sub_names, info = self._encode_categorical(name, col, train_idx)
                blocks.append(mats)
                out_names.extend(sub_names)
                out_kinds.extend([KIND_BINARY if info["scheme"] == "one_hot"
                                  else KIND_CONTINUOUS] * len(sub_names))
                out_prov.extend([PROVENANCE_ENCODED] * len(sub_names))
                encoding_report[name] = info
            else:
                num = self._to_float(col)
                blocks.append(num.reshape(-1, 1))
                out_names.append(name)
                out_kinds.append(kind)
                out_prov.append(PROVENANCE_RAW)

        if X is None:
            X = np.concatenate(blocks, axis=1).astype(DTYPE_FEATURE, copy=False)

        # ---- inf -> nan ---------------------------------------------------
        n_inf = int(np.isinf(X).sum())
        if n_inf:
            X[np.isinf(X)] = np.nan

        # ---- 缺失值策略 (統計量僅由 train rows 計算) ------------------------
        nan_before = int(np.isnan(X).sum())
        if self.nan_policy == "median" and nan_before:
            self._median = np.nanmedian(X[train_idx], axis=0)
            self._median = np.where(np.isnan(self._median), 0.0, self._median)
            inds = np.where(np.isnan(X))
            X[inds] = np.take(self._median, inds[1])

        # ---- normalization (僅連續欄位，僅由 train rows fit) -----------------
        cont_mask = np.array([k == KIND_CONTINUOUS for k in out_kinds], dtype=bool)
        if self.normalize != "none" and cont_mask.any():
            sub = X[np.ix_(train_idx, np.flatnonzero(cont_mask))]
            if self.normalize == "standard":
                center = np.nanmean(sub, axis=0)
                scale = np.nanstd(sub, axis=0)
            else:  # robust
                center = np.nanmedian(sub, axis=0)
                q75, q25 = np.nanpercentile(sub, [75, 25], axis=0)
                scale = q75 - q25
            scale = np.where((scale == 0) | ~np.isfinite(scale), 1.0, scale)
            center = np.where(np.isfinite(center), center, 0.0)
            cols = np.flatnonzero(cont_mask)
            X[:, cols] = (X[:, cols] - center) / scale
            self._center, self._scale = center, scale

        self._fitted = True
        self._layout = list(zip(out_names, out_names, out_kinds))

        stats = {
            "input_dim": len(names),
            "output_dim": int(X.shape[1]),
            "normalize": self.normalize,
            "normalization_fitted_on": "train_split_only",
            "nan_policy": self.nan_policy,
            "n_inf_converted_to_nan": n_inf,
            "n_nan_total": nan_before,
            "nan_rate_total": float(nan_before) / max(X.size, 1),
            "n_nan_after_policy": int(np.isnan(X).sum()),
            "categorical_encoding": encoding_report,
            "per_column_raw": raw_stats,
            "constant_columns": [out_names[j] for j in range(X.shape[1])
                                 if np.nanstd(X[train_idx, j]) == 0],
            "note": ("常數欄位僅回報不移除：移除等同 feature selection，"
                     "依 Regulation §6 必須是明確、可稽核、且 training-fitted 的決策。"),
        }
        if stats["constant_columns"]:
            stats["constant_columns_warning"] = (
                "這些欄位在訓練集上為常數，會使 cosine similarity 的分母貢獻為零，"
                "請於 graph layer 檢視其對 signed weight 的影響。")

        return FeatureOutput(X=X, names=out_names, kinds=out_kinds,
                             provenance=out_prov, stats=stats)

    # ------------------------------------------------------------------
    @staticmethod
    def _as_columns(features, names: List[str]) -> Dict[str, np.ndarray]:
        if pd is not None and isinstance(features, pd.DataFrame):
            return {n: features[n].to_numpy() for n in names}
        arr = np.asarray(features)
        return {n: arr[:, j] for j, n in enumerate(names)}

    @staticmethod
    def _to_float(col: np.ndarray) -> np.ndarray:
        if col.dtype.kind in "fc":
            return col.astype(np.float64, copy=True)
        if col.dtype.kind in "iub":
            return col.astype(np.float64, copy=True)
        # object / string：無法直接轉數值者視為缺失
        out = np.full(col.shape[0], np.nan, dtype=np.float64)
        for i, v in enumerate(col):
            try:
                out[i] = float(v)
            except (TypeError, ValueError):
                out[i] = np.nan
        return out

    def _encode_categorical(self, name: str, col: np.ndarray,
                            train_idx: np.ndarray) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        """
        低基數 -> one-hot (含 __OOV__ 欄)；高基數 -> frequency encoding。
        兩者的詞彙表與頻率都只由 training rows 統計。
        """
        train_vals = col[train_idx]
        vocab = np.array(sorted({v for v in train_vals.tolist() if v == v}, key=str), dtype=object)
        self._vocab[name] = vocab

        if vocab.shape[0] <= self.cat_max_card:
            sub_names = [f"{name}={v}" for v in vocab.tolist()] + [f"{name}=__OOV__"]
            mat = np.zeros((col.shape[0], len(sub_names)), dtype=np.float64)
            lookup = {v: j for j, v in enumerate(vocab.tolist())}
            for i, v in enumerate(col.tolist()):
                j = lookup.get(v, None)
                mat[i, j if j is not None else len(vocab)] = 1.0
            info = {
                "scheme": "one_hot",
                "cardinality_train": int(vocab.shape[0]),
                "vocabulary": [str(v) for v in vocab.tolist()],
                "n_oov_rows_total": int(mat[:, -1].sum()),
                "fitted_on": "train_split_only",
            }
            return mat, sub_names, info

        counts: Dict[Any, int] = {}
        for v in train_vals.tolist():
            counts[v] = counts.get(v, 0) + 1
        denom = max(len(train_vals), 1)
        freq = {k: c / denom for k, c in counts.items()}
        self._freq[name] = freq
        mat = np.array([[freq.get(v, 0.0)] for v in col.tolist()], dtype=np.float64)
        info = {
            "scheme": "frequency",
            "cardinality_train": int(len(freq)),
            "unseen_value_encoding": 0.0,
            "fitted_on": "train_split_only",
        }
        return mat, [f"{name}__freq"], info

    def _raw_stats(self, columns: Dict[str, np.ndarray], names: List[str],
                   kinds: List[str], train_idx: np.ndarray) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name, kind in zip(names, kinds):
            col = columns[name]
            entry: Dict[str, Any] = {"kind": kind, "dtype": str(col.dtype)}
            if kind == KIND_CATEGORICAL:
                entry["n_unique_all"] = int(len({v for v in col.tolist()}))
                entry["n_unique_train"] = int(len({v for v in col[train_idx].tolist()}))
            else:
                num = self._to_float(col)
                finite = np.isfinite(num)
                entry.update({
                    "missing_rate_all": float(np.mean(~finite)),
                    "missing_rate_train": float(np.mean(~np.isfinite(num[train_idx]))),
                    "min": float(np.min(num[finite])) if finite.any() else None,
                    "max": float(np.max(num[finite])) if finite.any() else None,
                    "mean_train": (float(np.nanmean(num[train_idx]))
                                   if np.isfinite(num[train_idx]).any() else None),
                })
            out[name] = entry
        return out


def assert_no_label_derived_features(provenance: List[str], names: List[str]) -> None:
    """
    第四道洩漏閘門的 ingestion 端保證 (Regulation §12 L4)：
    ingestion 輸出的特徵矩陣中不得存在任何 label-derived 欄位。
    """
    bad = [n for n, p in zip(names, provenance)
           if p not in (PROVENANCE_RAW, PROVENANCE_ENCODED)
           and n not in PROVENANCE_LABEL_DERIVED_WHITELIST]
    if bad:
        raise AssertionError(f"偵測到非 raw 來源的特徵欄位：{bad}。"
                             f"label-derived descriptor 屬於 graph layer，"
                             f"且必須以 m_train 遮罩。")
