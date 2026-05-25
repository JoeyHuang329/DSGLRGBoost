"""
DS50_neighbor_features.py — 圖鄰居統計特徵工程
================================================
原 build_neighbor_features，搬出獨立模組。

對每個節點計算 in/out 鄰居的特徵聚合：
  - mean / std / max / min
  - label propagation 訊號（防時間洩漏）
  - NaN 比例
  - 度數結構欄位
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from typing import Optional


def build_neighbor_features(
    X_df: pd.DataFrame,
    edge_rows: np.ndarray,
    edge_cols: np.ndarray,
    num_nodes: int,
    train_mask: Optional[np.ndarray] = None,
    y: Optional[pd.Series] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    為每個節點計算 in/out 鄰居的特徵統計。

    Parameters
    ----------
    X_df       : 原始節點特徵 DataFrame，shape (N, F)
    edge_rows  : 邊起始節點索引
    edge_cols  : 邊終止節點索引
    num_nodes  : 節點總數
    train_mask : 用於計算 label propagation 特徵（防洩漏關鍵）
    y          : 標籤；若 None 跳過 label propagation 層
    verbose    : 是否印進度

    Returns
    -------
    pd.DataFrame, shape (N, F + augmented_dim)
    """
    if verbose:
        print("\n[Neighbor Features] 構建擴充版鄰居特徵...")

    feat_names = list(X_df.columns)
    n_feat     = len(feat_names)

    X_filled = X_df.fillna(0).values.astype(np.float32)
    X_sq     = X_filled ** 2
    X_isnan  = X_df.isna().values.astype(np.float32)

    # ── In / Out adjacency 建構 ──────────────────────────────────
    n_edges = len(edge_rows)
    A_in = sp.csr_matrix(
        (np.ones(n_edges, dtype=np.float32), (edge_cols, edge_rows)),
        shape=(num_nodes, num_nodes),
    )
    A_out = A_in.T.tocsr()

    in_deg  = np.array(A_in.sum(axis=1)).ravel().astype(np.float32)
    out_deg = np.array(A_out.sum(axis=1)).ravel().astype(np.float32)
    in_deg_safe  = np.where(in_deg  > 0, in_deg,  1.0)
    out_deg_safe = np.where(out_deg > 0, out_deg, 1.0)

    cols = {}

    # ── (1) Mean / Std ───────────────────────────────────────────
    in_mean  = A_in.dot(X_filled)  / in_deg_safe[:, None]
    in_var   = np.maximum(0, A_in.dot(X_sq)  / in_deg_safe[:, None]  - in_mean**2)
    in_std   = np.sqrt(in_var)
    out_mean = A_out.dot(X_filled) / out_deg_safe[:, None]
    out_var  = np.maximum(0, A_out.dot(X_sq) / out_deg_safe[:, None] - out_mean**2)
    out_std  = np.sqrt(out_var)

    in_mean[in_deg == 0]   = np.nan
    in_std[in_deg == 0]    = np.nan
    out_mean[out_deg == 0] = np.nan
    out_std[out_deg == 0]  = np.nan

    for j, name in enumerate(feat_names):
        cols[f'in_mean_{name}']  = in_mean[:, j]
        cols[f'in_std_{name}']   = in_std[:, j]
        cols[f'out_mean_{name}'] = out_mean[:, j]
        cols[f'out_std_{name}']  = out_std[:, j]

    # ── (2) In-鄰居 Max / Min ────────────────────────────────────
    if verbose:
        print("  計算 in-鄰居 max/min...")
    in_max = np.full((num_nodes, n_feat), -np.inf, dtype=np.float32)
    in_min = np.full((num_nodes, n_feat), +np.inf, dtype=np.float32)
    np.maximum.at(in_max, edge_cols, X_filled[edge_rows])
    np.minimum.at(in_min, edge_cols, X_filled[edge_rows])
    in_max[in_deg == 0] = np.nan
    in_min[in_deg == 0] = np.nan
    for j, name in enumerate(feat_names):
        cols[f'in_max_{name}'] = in_max[:, j]
        cols[f'in_min_{name}'] = in_min[:, j]

    # ── (3) Label propagation（防洩漏） ──────────────────────────
    if train_mask is not None and y is not None:
        if verbose:
            print("  計算 label propagation 特徵（僅用 train 標籤）...")
        y_arr = np.asarray(y).astype(np.float32)
        train_mask_arr = np.asarray(train_mask).astype(bool)
        train_pos = (train_mask_arr & (y_arr == 1)).astype(np.float32)
        train_neg = (train_mask_arr & (y_arr == 0)).astype(np.float32)

        in_pos_count = A_in.dot(train_pos)
        in_neg_count = A_in.dot(train_neg)
        in_labeled   = in_pos_count + in_neg_count
        in_pos_ratio = in_pos_count / np.maximum(in_labeled, 1)
        in_pos_ratio[in_labeled == 0] = np.nan

        cols['in_train_pos_count']  = in_pos_count
        cols['in_train_pos_ratio']  = in_pos_ratio
    elif verbose:
        print("  ⚠ 略過 label propagation（缺 train_mask 或 y）")

    # ── (4) 鄰居 NaN 比例 ────────────────────────────────────────
    if verbose:
        print("  計算鄰居 NaN 比例...")
    in_nan_count  = A_in.dot(X_isnan).sum(axis=1) / max(n_feat, 1)
    out_nan_count = A_out.dot(X_isnan).sum(axis=1) / max(n_feat, 1)
    in_nan_ratio  = np.asarray(in_nan_count).ravel()  / in_deg_safe
    out_nan_ratio = np.asarray(out_nan_count).ravel() / out_deg_safe
    in_nan_ratio[in_deg == 0]   = np.nan
    out_nan_ratio[out_deg == 0] = np.nan
    cols['in_nbr_nan_ratio']  = in_nan_ratio
    cols['out_nbr_nan_ratio'] = out_nan_ratio

    # ── (5) 度數結構特徵 ─────────────────────────────────────────
    cols['in_degree']   = in_deg
    cols['out_degree']  = out_deg
    cols['in_log_deg']  = np.log1p(in_deg)
    cols['out_log_deg'] = np.log1p(out_deg)
    cols['deg_ratio']   = in_deg / np.maximum(out_deg, 1)

    nbr_df = pd.DataFrame(cols, index=X_df.index)
    X_aug  = pd.concat([X_df, nbr_df], axis=1)

    if verbose:
        print(f"  原始 X: {X_df.shape}  →  擴增 X: {X_aug.shape}")
    return X_aug
