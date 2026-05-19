"""
DSGLRGBoost — LightGBM + 動態符號圖拉普拉斯正則化
====================================================
資料流：
  DGraphFinLoader.get_edges()
        ↓
  LaplacianGradientEngine  (圖結構初始化，訓練前一次性完成)
        ↓
  DSLObjectiveLGB (每輪樹生長注入 Focal Loss + 拓樸梯度)
        ↓
  lgb.train(fobj=dsl_obj)
"""
from sklearn.metrics import roc_auc_score
import numpy as np
import lightgbm as lgb
from sklearn.metrics import average_precision_score
import scipy.sparse as sp
import warnings
import yaml
from typing import Optional, Tuple
import pandas as pd

from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DS32_data_splitter import TemporalDataSplitter


# ══════════════════════════════════════════════════════════════════════════════
# Section 1  DSL-Gradient Engine
# ══════════════════════════════════════════════════════════════════════════════

def _validate_graph_inputs(row_indices, col_indices, weights, num_nodes):
    if len(row_indices) != len(col_indices) or len(row_indices) != len(weights):
        raise ValueError(
            f"row/col/weights 長度必須一致，"
            f"得到 {len(row_indices)}, {len(col_indices)}, {len(weights)}。"
        )
    if num_nodes <= 0:
        raise ValueError(f"num_nodes 必須為正整數，得到 {num_nodes}。")
    if len(row_indices) > 0:
        max_idx = max(row_indices.max(), col_indices.max())
        if max_idx >= num_nodes:
            raise ValueError(f"邊索引最大值 {max_idx} 超出 num_nodes={num_nodes} 範圍。")


class LaplacianGradientEngine:
    """
    動態符號圖拉普拉斯梯度運算引擎。

    數學流程：
      W         : 符號權重矩陣，值域 [-1, 1]
                  正邊(+1) = 同質共犯吸引力
                  負邊(-1) = 異質偽裝推斥力
      d̄_i       : 絕對度數 = Σ_j |W_ij|，避免正負邊互相抵銷
      L̃         : 對稱正規化拉普拉斯 = I - D̄^{-1/2} W D̄^{-1/2}
      g_topo    : λ * L̃ * f = λ * (L_norm_part*f - f)
      h_topo    : λ * diag(L̃)（對角近似，凸性防護）
    """

    def __init__(
        self,
        row_indices: np.ndarray,
        col_indices: np.ndarray,
        weights: np.ndarray,
        num_nodes: int,
        epsilon: float = 1e-8,
        symmetrize: bool = True,
    ) -> None:
        row_indices = np.asarray(row_indices, dtype=np.int32)
        col_indices = np.asarray(col_indices, dtype=np.int32)
        weights     = np.asarray(weights,     dtype=np.float32)
        _validate_graph_inputs(row_indices, col_indices, weights, num_nodes)

        self.num_nodes = num_nodes
        self.epsilon   = epsilon

        # 符號權重矩陣 W
        W_raw = sp.csr_matrix(
            (weights, (row_indices, col_indices)),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        if symmetrize:
            W_raw = (W_raw + W_raw.T).multiply(0.5)
        self.W_csr = W_raw.tocsr()

        # 絕對度數 d̄_i = Σ_j |W_ij|
        W_abs = sp.csr_matrix(
            (np.abs(self.W_csr.data), self.W_csr.indices, self.W_csr.indptr),
            shape=(num_nodes, num_nodes), dtype=np.float32,
        )
        self.d_bar = np.array(W_abs.sum(axis=1), dtype=np.float64).flatten()

        isolated = self.d_bar < epsilon
        if isolated.sum() > 0:
            warnings.warn(f"發現 {isolated.sum()} 個孤立節點，注入 epsilon={epsilon}。")
        self.d_bar[isolated] = epsilon

        # 對稱正規化：L_norm_part = D̄^{-1/2} W D̄^{-1/2}
        d_inv_sqrt = np.power(self.d_bar, -0.5, dtype=np.float64)
        D_inv_sqrt = sp.diags(d_inv_sqrt.astype(np.float32), format="csr")
        self.L_norm_part = D_inv_sqrt.dot(self.W_csr).dot(D_inv_sqrt)

        # Hessian 對角線：diag(L̃) = 1 - diag(L_norm_part)
        # 精確計算支援自環；凸性防護確保 h > 0
        diag_part = self.L_norm_part.diagonal().astype(np.float32)
        raw_h = 1.0 - diag_part
        self.hessian_diagonal = np.where(
            raw_h < epsilon, epsilon, raw_h
        ).astype(np.float32)

        self._ema_cache: Optional[np.ndarray] = None

    def compute_topological_gradients(
        self,
        preds_lagged: np.ndarray,
        lambda_reg: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        SpMV 拓樸梯度推演，複雜度 O(|E|)。

        符號說明：
          g_topo = λ*(L_norm_part*f - f)
          GBDT 使用「負梯度」更新，g_topo > 0 的節點預測值會被壓低。
          排斥邊(-1)使詐騙節點 g > 0 → 預測被壓低後與正常節點分離 ✓
        """
        if lambda_reg <= 0:
            raise ValueError(f"lambda_reg 必須 > 0，得到 {lambda_reg}。")
        f = np.ascontiguousarray(preds_lagged, dtype=np.float32)
        if f.shape[0] != self.num_nodes:
            raise ValueError(f"preds 長度 {f.shape[0]} 與 num_nodes {self.num_nodes} 不符。")

        spmv   = self.L_norm_part.dot(f)
        g_topo = lambda_reg * (spmv - f)
        h_topo = lambda_reg * self.hessian_diagonal

        return (
            np.ascontiguousarray(g_topo, dtype=np.float32),
            np.ascontiguousarray(h_topo, dtype=np.float32),
        )

    def update_ema_cache(
        self, current_preds: np.ndarray, alpha: float
    ) -> np.ndarray:
        """
        EMA 時間凍結快取：f_cache = α*f_current + (1-α)*f_cache
        切斷 GBDT 序列生長的梯度耦合死結；
        防止訓練初期預測震盪引發錯誤的推斥力。
        """
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha 必須在 (0, 1]，得到 {alpha}。")
        f = np.asarray(current_preds, dtype=np.float32)
        if self._ema_cache is None:
            self._ema_cache = f.copy()
        else:
            self._ema_cache = alpha * f + (1.0 - alpha) * self._ema_cache
        return self._ema_cache.copy()

    def reset_ema_cache(self) -> None:
        """跨 Fold 或重新訓練前呼叫，清除殘留快取。"""
        self._ema_cache = None


# ══════════════════════════════════════════════════════════════════════════════
# Section 2  Focal Loss（處理 1.27% 極端類別不平衡）
# ══════════════════════════════════════════════════════════════════════════════

def _focal_loss_grad_hess(
    preds: np.ndarray,
    labels: np.ndarray,
    gamma: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    二元 Focal Loss，對 logit 直接求導。
    推導來源：FL = -(1-p)^γ * [y*log(p) + (1-y)*log(1-p)]
    對 logit s 求導，令 p = sigmoid(s)：
      dFL/ds = (1-p)^γ * (p - y) - γ*(1-p)^(γ-1)*p * FL_cross_entropy_part
    化簡後：
      g = (1-p)^(γ-1) * (p - y) * [(1-p)*γ*log(p+ε)*y_complement + (1-p) - γ*p*log(1-p+ε)*y]
    實務上最穩定的寫法是直接用以下形式：
    """
    p = np.clip(
        1.0 / (1.0 + np.exp(-preds.astype(np.float64))),
        1e-7, 1.0 - 1e-7
    )
    y = labels.astype(np.float64)

    # 核心：(p - y) 是交叉熵的梯度方向
    ce_grad = p - y

    # Focal weight 作用在梯度上
    # 正例(y=1)：weight = (1-p)^γ，預測越準weight越小
    # 負例(y=0)：weight = p^γ，預測越準weight越小
    focal_w = np.where(y == 1, (1.0 - p) ** gamma, p ** gamma)

    # 修正項：Focal Loss 對 log 部分的額外導數
    # 正例修正：-γ * (1-p)^(γ-1) * p * log(p)
    # 負例修正：-γ * p^(γ-1) * (1-p) * log(1-p)
    correction = np.where(
        y == 1,
        -gamma * (1.0 - p) ** (gamma - 1) * p * np.log(p + 1e-10),
        -gamma * p ** (gamma - 1) * (1.0 - p) * np.log(1.0 - p + 1e-10),
    )

    g = focal_w * ce_grad + correction * (p - y)

    # Hessian：用 focal_w * p*(1-p) 近似，保證正定
    h = np.maximum(focal_w * p * (1.0 - p), 1e-6)

    return g.astype(np.float32), h.astype(np.float32)
def _binary_ce_grad_hess(
    preds: np.ndarray,
    labels: np.ndarray,
    pos_weight: float = 78.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    加權 Binary Cross-Entropy gradient/hessian。
    跟 LightGBM 內建 binary + scale_pos_weight 等效，但走 fobj 介面。
    
    這是給 GBDT 用的「正確」損失函數——
    所有樣本都有非零梯度，樹分裂時看得到完整訊號。
    """
    p = 1.0 / (1.0 + np.exp(-preds.astype(np.float64)))
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    y = labels.astype(np.float64)
    
    # 正樣本權重 = pos_weight, 負樣本權重 = 1
    w = np.where(y == 1, pos_weight, 1.0)
    
    g = w * (p - y)                       # 加權梯度
    h = w * p * (1.0 - p)                 # 加權 hessian
    h = np.maximum(h, 1e-6)
    
    return g.astype(np.float32), h.astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════════
# Section 3  LightGBM DSL 自定義目標函數
# ══════════════════════════════════════════════════════════════════════════════

class DSLObjectiveLGB:
    """
    LightGBM fobj 包裝器。

    每輪樹生長：
      1. Focal Loss 基礎梯度
      2. 更新全圖 EMA 預測快取（時間凍結）
      3. SpMV 計算拓樸梯度（僅取訓練節點子集）
      4. 疊加後回傳

    Parameters
    ----------
    engine : LaplacianGradientEngine
    train_node_indices : np.ndarray
        訓練節點在全圖中的全域索引。
        用途：從全圖 EMA 快取中精確抽取對應節點的拓樸梯度。
    lambda_schedule : callable(t: int) -> float
        接受當前輪次，回傳 λ 值。
        建議線性預熱：lambda t: min(0.3 * t / 50, 0.3)
    ema_alpha_schedule : callable(t: int) -> float
        接受當前輪次，回傳 EMA α 值。
        建議隨收斂加速：lambda t: min(0.3 + 0.012 * t, 0.9)
    focal_gamma : float
        Focal Loss γ 參數，預設 2.0。
    """

    def __init__(
        self,
        engine: LaplacianGradientEngine,
        train_node_indices: np.ndarray,
        lambda_schedule=None,
        ema_alpha_schedule=None,
        focal_gamma: float = 2.0,
    ) -> None:
        self.engine             = engine
        self.train_idx          = np.asarray(train_node_indices, dtype=np.int64)
        self.lambda_schedule    = lambda_schedule    or (lambda t: 0.1)
        self.ema_alpha_schedule = ema_alpha_schedule or (lambda t: min(0.3 + 0.012 * t, 0.9))
        self.focal_gamma        = focal_gamma
        self._round             = 0

        # 全圖預測快取（形狀 = num_nodes），訓練集以外節點初始化為 0
        self._full_preds_cache = np.zeros(engine.num_nodes, dtype=np.float32)
    def __call__(self, preds, train_data):
        labels = train_data.get_label()
        t      = self._round
        self._round += 1
        
        # Stage 3.6: focal_loss 對樹模型有害，改用加權 binary CE
        g_focal, h_focal = _binary_ce_grad_hess(preds, labels, pos_weight=78.0)
        
        # 2) 更新全圖快取（僅訓練節點部分）
        self._full_preds_cache[self.train_idx] = preds.astype(np.float32)
        
        # 3) EMA 平滑 → SpMV 拓樸梯度（全圖計算，O(|E|)）
        alpha    = self.ema_alpha_schedule(t)
        lambda_t = self.lambda_schedule(t)
        f_lagged = self.engine.update_ema_cache(self._full_preds_cache, alpha)
        
        g_topo_full, h_topo_full = self.engine.compute_topological_gradients(
            f_lagged, lambda_t
        )
        
        # 4) 抽取訓練節點子集 → 疊加
        g_topo = g_topo_full[self.train_idx]
        h_topo = h_topo_full[self.train_idx]
        
        return (g_focal + g_topo).astype(np.float32), (h_focal + h_topo).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Section 4  訓練函式
# ══════════════════════════════════════════════════════════════════════════════

def pr_auc_eval(preds, train_data):
    """LightGBM feval：自定義 PR-AUC，配合 fobj 使用。"""
    labels = train_data.get_label()
    proba  = 1.0 / (1.0 + np.exp(-preds))
    score  = average_precision_score(labels, proba)
    return 'pr_auc', score, True             # True = higher is better
def run_lightgbm_dsl(
    X_train, y_train,
    X_val,   y_val,
    X_test,  y_test,
    train_node_indices: np.ndarray,
    engine: LaplacianGradientEngine,
    lambda_schedule=None,
    ema_alpha_schedule=None,
    focal_gamma: float = 2.0,
    num_boost_round: int = 300,
    early_stopping_rounds: int = 30,
) -> np.ndarray:
    """
    LightGBM + DSL 完整訓練流程。

    注意：使用自定義 fobj 時：
      - objective 不填（由 fobj 完全接管）
      - metric 改用 binary_logloss 監控 early stopping
      - predict() 輸出為原始 logit，需手動 sigmoid
    """
    print("\n─── LightGBM + DSL 拓樸正則化 ───")

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data   = lgb.Dataset(X_val,   label=y_val, reference=train_data)

    dsl_obj = DSLObjectiveLGB(
        engine=engine,
        train_node_indices=train_node_indices,
        lambda_schedule=lambda_schedule,
        ema_alpha_schedule=ema_alpha_schedule,
        focal_gamma=focal_gamma,
    )

    params = {
        'metric':            'None',          # 關掉內建 metric（會輸出怪數字）
        'verbose':           -1,
        'seed':              42,
        # 跟 baseline 同樣超參
        'num_leaves':        255,
        'max_depth':         -1,
        'min_child_samples': 100,
        'learning_rate':     0.05,
        'feature_fraction':  0.8,
        'bagging_fraction':  0.8,
        'bagging_freq':      5,
        'lambda_l1':         0.1,
        'lambda_l2':         1.0,
        'n_jobs':            -1,
    }
    params['objective'] = dsl_obj
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=num_boost_round,
        valid_sets=[val_data],
        feval=pr_auc_eval,                           # ← 新增自定義 metric
        callbacks=[
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=50),
        ],
    )
    
    raw_preds = model.predict(X_test)
    preds     = 1.0 / (1.0 + np.exp(-raw_preds))
    pr_auc    = average_precision_score(y_test, preds)
    print(f"LightGBM + DSL  Test PR-AUC: {pr_auc:.4f}")
    return model, preds                              # ← 多回傳 model


# ══════════════════════════════════════════════════════════════════════════════
# Section 5  主程式
# ══════════════════════════════════════════════════════════════════════════════
def build_neighbor_features(X_df, edge_rows, edge_cols, num_nodes,
                            train_mask=None, y=None):
    """
    為每個節點計算 in/out 鄰居的特徵統計。
    
    Stage 2.0 特徵: in/out × mean/std × 17 = 68 + 度數結構 5 = 73
    Stage 2.5 增量: in_max(17) + in_min(17) + label_prop(2) + nan_ratio(2) = 38
    總計: 73 + 38 = 111 欄
    
    Parameters
    ----------
    train_mask, y : 用於計算 label propagation 特徵；防洩漏關鍵
    """
    print("\n[Stage 2.5] 構建擴充版鄰居特徵...")
    feat_names = list(X_df.columns)
    n_feat = len(feat_names)
    
    X_filled = X_df.fillna(0).values.astype(np.float32)
    X_sq     = X_filled ** 2
    X_isnan  = X_df.isna().values.astype(np.float32)   # for NaN ratio feature
    
    # In / Out adjacency
    n_edges = len(edge_rows)
    A_in  = sp.csr_matrix(
        (np.ones(n_edges, dtype=np.float32), (edge_cols, edge_rows)),
        shape=(num_nodes, num_nodes),
    )
    A_out = A_in.T.tocsr()
    
    in_deg  = np.array(A_in.sum(axis=1)).ravel().astype(np.float32)
    out_deg = np.array(A_out.sum(axis=1)).ravel().astype(np.float32)
    in_deg_safe  = np.where(in_deg  > 0, in_deg,  1.0)
    out_deg_safe = np.where(out_deg > 0, out_deg, 1.0)
    
    cols = {}
    
    # ─── (1) Mean / Std (Stage 2 原有) ───
    in_mean  = (A_in.dot(X_filled)) / in_deg_safe[:, None]
    in_var   = np.maximum(0, A_in.dot(X_sq)/in_deg_safe[:, None] - in_mean**2)
    in_std   = np.sqrt(in_var)
    out_mean = (A_out.dot(X_filled)) / out_deg_safe[:, None]
    out_var  = np.maximum(0, A_out.dot(X_sq)/out_deg_safe[:, None] - out_mean**2)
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
    
    # ─── (A) In-鄰居 Max / Min ───
    # sparse matrix max/min 沒有原生 reduce，用 groupby 寫
    print("  計算 in-鄰居 max/min...")
    in_max = np.full((num_nodes, n_feat), -np.inf, dtype=np.float32)
    in_min = np.full((num_nodes, n_feat), +np.inf, dtype=np.float32)
    # 用 numpy.maximum.at / minimum.at 分散更新（O(|E|*F)）
    # edge: src=edge_rows[k], dst=edge_cols[k]
    # → dst 的 in-neighbor 是 src
    # 對 dst 取所有 src 的 X 做 max/min
    np.maximum.at(in_max, edge_cols, X_filled[edge_rows])
    np.minimum.at(in_min, edge_cols, X_filled[edge_rows])
    in_max[in_deg == 0] = np.nan
    in_min[in_deg == 0] = np.nan
    for j, name in enumerate(feat_names):
        cols[f'in_max_{name}'] = in_max[:, j]
        cols[f'in_min_{name}'] = in_min[:, j]
    
    # ─── (B) Label propagation（防洩漏版） ───
    if train_mask is not None and y is not None:
        print("  計算 label propagation 特徵（僅用 train 標籤）...")
        y_arr = np.asarray(y).astype(np.float32)
        # 只把 train 集合裡 label=1 的節點的「貢獻」傳出去
        train_pos_mask = (np.asarray(train_mask).astype(bool)) & (y_arr == 1)
        train_neg_mask = (np.asarray(train_mask).astype(bool)) & (y_arr == 0)
        
        train_pos_signal = train_pos_mask.astype(np.float32)
        train_neg_signal = train_neg_mask.astype(np.float32)
        
        # 對每個節點 i, 算 in-鄰居中 train 詐騙的個數
        in_pos_count = A_in.dot(train_pos_signal)
        in_neg_count = A_in.dot(train_neg_signal)
        in_labeled_count = in_pos_count + in_neg_count
        in_pos_ratio = in_pos_count / np.maximum(in_labeled_count, 1)
        in_pos_ratio[in_labeled_count == 0] = np.nan
        
        cols['in_train_pos_count']  = in_pos_count
        cols['in_train_pos_ratio']  = in_pos_ratio
    else:
        print("  ⚠ 略過 label propagation（缺 train_mask 或 y）")
    
    # ─── (C) 鄰居 NaN 比例 ───
    print("  計算鄰居 NaN 比例...")
    in_nan_count  = A_in.dot(X_isnan).sum(axis=1) / max(n_feat, 1)
    out_nan_count = A_out.dot(X_isnan).sum(axis=1) / max(n_feat, 1)
    in_nan_ratio  = np.asarray(in_nan_count).ravel()  / in_deg_safe
    out_nan_ratio = np.asarray(out_nan_count).ravel() / out_deg_safe
    in_nan_ratio[in_deg == 0]   = np.nan
    out_nan_ratio[out_deg == 0] = np.nan
    cols['in_nbr_nan_ratio']  = in_nan_ratio
    cols['out_nbr_nan_ratio'] = out_nan_ratio
    
    # ─── 度數結構特徵 ───
    cols['in_degree']    = in_deg
    cols['out_degree']   = out_deg
    cols['in_log_deg']   = np.log1p(in_deg)
    cols['out_log_deg']  = np.log1p(out_deg)
    cols['deg_ratio']    = in_deg / np.maximum(out_deg, 1)
    
    nbr_df = pd.DataFrame(cols, index=X_df.index)
    X_aug = pd.concat([X_df, nbr_df], axis=1)
    
    print(f"  原始 X: {X_df.shape}  →  擴增 X: {X_aug.shape}")
    return X_aug
def evaluate_full(name, y_true, y_score, threshold=None, n_bootstrap=200, seed=42):
    """
    完整評估指標報表，仿照 ablation 表格式。
    
    Parameters
    ----------
    name : str            報表標題（例如 "train" / "val" / "test"）
    y_true : array-like   真實標籤
    y_score : array-like  模型預測機率（已 sigmoid）
    threshold : float     若 None，自動找 F1 最佳的 threshold
    n_bootstrap : int     F1 95% CI 的 bootstrap 重抽次數
    
    Returns
    -------
    dict : 完整 metric dict
    """
    from sklearn.metrics import (
        average_precision_score, roc_auc_score,
        precision_score, recall_score, f1_score,
        confusion_matrix, precision_recall_curve,
    )
    
    y_true  = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    
    # 1) Threshold-free
    ap     = average_precision_score(y_true, y_score)
    rocauc = roc_auc_score(y_true, y_score)
    
    # 2) Recall@K%（前 K% 高分裡，抓到多少詐騙）
    def recall_at_top_pct(k):
        thr = np.percentile(y_score, 100 - k)
        return recall_score(y_true, (y_score >= thr).astype(int), zero_division=0)
    rec_at_1 = recall_at_top_pct(1)
    rec_at_5 = recall_at_top_pct(5)
    
    # 3) 找最佳 F1 threshold（如果沒給）
    if threshold is None:
        prec, rec, thr_arr = precision_recall_curve(y_true, y_score)
        f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        # thr_arr 比 prec/rec 短 1，最後一個點是 recall=0 的退化點
        best_idx = np.argmax(f1s[:-1])
        threshold = float(thr_arr[best_idx])
    
    pred = (y_score >= threshold).astype(int)
    p_pt = precision_score(y_true, pred, zero_division=0)
    r_pt = recall_score(y_true, pred, zero_division=0)
    f_pt = f1_score(y_true, pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    
    # 4) F1 95% CI（bootstrap）
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_f1 = np.empty(n_bootstrap, dtype=np.float32)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        boot_f1[i] = f1_score(y_true[idx], pred[idx], zero_division=0)
    f1_lo, f1_hi = np.percentile(boot_f1, [2.5, 97.5])
    
    metrics = {
        'name': name,
        'AP': ap, 'ROC_AUC': rocauc,
        'Precision': p_pt, 'Recall': r_pt,
        'Recall@1%': rec_at_1, 'Recall@5%': rec_at_5,
        'F1_point': f_pt, 'F1_CI95_lo': f1_lo, 'F1_CI95_hi': f1_hi,
        'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
        'threshold': threshold,
    }
    
    # 印成跟 ablation 表一樣的格式
    print(f"\n  ┌─ {name.upper():^10s} ─────────────────────────────────────")
    print(f"  │ AP / AUCPR  : {ap:.4f}        ROC_AUC    : {rocauc:.4f}")
    print(f"  │ Precision   : {p_pt:.4f}        Recall     : {r_pt:.4f}")
    print(f"  │ Recall@1%   : {rec_at_1:.4f}        Recall@5%  : {rec_at_5:.4f}")
    print(f"  │ F1 (point)  : {f_pt:.4f}        F1 95% CI  : [{f1_lo:.4f}, {f1_hi:.4f}]")
    print(f"  │ TP={tp:6d}    FP={fp:6d}    FN={fn:5d}    TN={tn:7d}")
    print(f"  │ threshold   : {threshold:.6f}")
    print(f"  └─────────────────────────────────────────────────────────")
    return metrics
def assign_signed_weights(edge_rows, edge_cols, labels, node_birth_times,
                          warmup_end, train_end):
    """
    生成符號邊權重（防時間洩漏）：
    - 跨類別邊（一端 fraud 一端正常）→ -1（排斥）
    - 其他邊 → +1（吸引）
    
    安全條件：邊兩端都必須在 train_end 之前出生，才能用其 label。
    """
    n_edges = len(edge_rows)
    weights = np.ones(n_edges, dtype=np.float32)
    
    labels_arr = np.asarray(labels)
    times_arr  = np.asarray(node_birth_times)
    
    # 時間防洩漏：兩端都 ≤ train_end
    src_in_train = times_arr[edge_rows] <= train_end
    dst_in_train = times_arr[edge_cols] <= train_end
    both_in_train = src_in_train & dst_in_train
    
    # 兩端都有 label
    src_labeled = np.isin(labels_arr[edge_rows], [0, 1])
    dst_labeled = np.isin(labels_arr[edge_cols], [0, 1])
    both_labeled = src_labeled & dst_labeled
    
    # 跨類別
    cross_class = (labels_arr[edge_rows] != labels_arr[edge_cols])
    
    is_negative = both_in_train & both_labeled & cross_class
    weights[is_negative] = -1.0
    
    print(f"\n[Stage 3] 簽名邊統計:")
    print(f"  總邊數      : {n_edges:,}")
    print(f"  正邊  (+1)  : {(weights > 0).sum():,}")
    print(f"  負邊  (-1)  : {(weights < 0).sum():,}")
    print(f"  負邊比例    : {(weights < 0).mean()*100:.3f}%")
    print(f"  條件分解 (debug):")
    print(f"    兩端在 train: {both_in_train.sum():,}")
    print(f"    兩端有 label: {both_labeled.sum():,}")
    print(f"    跨類別      : {cross_class.sum():,}")
    print(f"    全部交集    : {is_negative.sum():,}")
    return weights
if __name__ == "__main__":

    # ── 1. 載入資料 ──────────────────────────────────────────────────────────
    print("啟動資料載入管線...")
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)

    loader = DGraphFinLoader(config)
    loader.execute_pipeline()

    X                = loader.get_node_features()
    y                = loader.get_labels()
    node_birth_times = loader._node_birth_times
    X = X.replace(-1, np.nan)
    print(f"NaN 比例（轉換後）: {X.isna().mean().mean():.2%}")

    edge_rows, edge_cols, edge_weights = loader.get_edges()
    num_nodes = len(y)

    # 先跑 splitter 拿 train_mask（label propagation 需要）
    print("計算 OOT 切分遮罩...")
    splitter   = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(labels=y, node_birth_times=node_birth_times)
    train_mask_for_features = (split_mask == 0).values

    # 再做特徵工程（傳入 train_mask）
    X = build_neighbor_features(
        X, edge_rows, edge_cols, num_nodes,
        train_mask=train_mask_for_features,
        y=y,
    )
    # 在 splitter 之前加這段做情報
    te = loader.get_temporal_edges()
    print(f"get_temporal_edges 回傳型態: {type(te)}")
    if isinstance(te, tuple):
        for i, item in enumerate(te):
            print(f"  [{i}] type={type(item).__name__}, "
                f"shape={getattr(item, 'shape', 'N/A')}, "
                f"dtype={getattr(item, 'dtype', 'N/A')}, "
                f"sample={item[:3] if hasattr(item, '__getitem__') else item}")
    print("=== A) 對齊檢查 ===")
    print("X.shape:", X.shape, "type:", type(X))
    assert len(split_mask) == len(y), "Mask 長度與節點數不符！"

    train_mask = split_mask == 0
    val_mask   = split_mask == 1
    test_mask  = split_mask == 2

    X_train = X[train_mask];  y_train = y[train_mask]
    X_val   = X[val_mask];    y_val   = y[val_mask]
    X_test  = X[test_mask];   y_test  = y[test_mask]
    print("=== B) 進 LightGBM 前的最後檢查 ===")

    # B.1 X 跟 y 的 index 是否一致 ← 最重要
    print("X.index head      :", list(X.index[:5]),   "tail:", list(X.index[-5:]))
    print("y.index head      :", list(y.index[:5]) if hasattr(y, 'index') else "y 是 numpy array",
        "type:", type(y).__name__)
    print("split_mask.index  :", list(split_mask.index[:5]))
    print("X.index 與 y.index 一致?",
        (X.index.equals(y.index) if hasattr(y, 'index') else "y 沒 index 沒法比"))
    print("X.index 與 mask.index 一致?", X.index.equals(split_mask.index))

    # B.2 切完之後的 shape 與 label 分布
    print("\n--- 切片後 ---")
    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_val  :", X_val.shape,   "y_val  :", y_val.shape)
    print("X_test :", X_test.shape,  "y_test :", y_test.shape)

    print("\ny_train unique:", dict(pd.Series(np.asarray(y_train)).value_counts()))
    print("y_val   unique:", dict(pd.Series(np.asarray(y_val)).value_counts()))
    print("y_test  unique:", dict(pd.Series(np.asarray(y_test)).value_counts()))

    # B.3 X_train 是否真的有訊號（每欄的 std 都該 > 0）
    desc = pd.DataFrame(np.asarray(X_train)).describe().T[['mean','std','min','max']]
    print("\nX_train 每欄統計（前 10 欄）:")
    print(desc.head(10).to_string())
    print(f"\nstd == 0 的欄數: {(desc['std'] == 0).sum()} / {len(desc)}")
    print(f"NaN 比例:        {pd.DataFrame(np.asarray(X_train)).isna().mean().mean():.4%}")

    # B.4 X 跟 y 的「同一行」是不是真的同一個節點
    # 拿 train 集合的第一個正樣本，反查它在 X 裡長怎樣
    y_train_arr = np.asarray(y_train)
    pos_positions = np.where(y_train_arr == 1)[0]
    print(f"\ntrain 裡第一個正樣本在切片後的 row position: {pos_positions[0] if len(pos_positions) else '無正樣本！'}")
    print(f"train 裡正樣本總數: {len(pos_positions)}（應該 ≈ {int(len(y_train_arr)*0.013):,}）")
    # 把 DGraph-Fin 的 sentinel -1 還原成 NaN，讓 LightGBM 用 missing-value 路徑處理
    # 訓練節點的全域索引（用於從全圖 EMA 快取抽取正確的拓樸梯度）
    train_node_indices = np.where(train_mask)[0]

    print(f"✅ 資料準備完成！")
    print(f"  Train: {len(y_train):,} | Val: {len(y_val):,} | Test: {len(y_test):,}")
    print(f"  詐騙率 (Train): {y_train.mean()*100:.2f}%")
    
    # ── 3. 初始化 DSL 引擎（訓練前一次性，之後每輪複用）──────────────────
    print("\n初始化 DSL-Gradient Engine...")
    edge_weights_signed = assign_signed_weights(
        edge_rows, edge_cols, y, node_birth_times,
        warmup_end=config['temporal_splits']['warmup_end'],
        train_end=config['temporal_splits']['train_end'],
    )
    engine = LaplacianGradientEngine(
        row_indices=edge_rows,
        col_indices=edge_cols,
        weights=edge_weights_signed,    # ← 改用簽名版
        num_nodes=num_nodes,
        epsilon=1e-8,
        symmetrize=True,
    )
    print(f"  節點數: {num_nodes:,} | 邊數: {engine.W_csr.nnz:,}")
    print(f"  正邊(吸引): {int((engine.W_csr.data > 0).sum()):,} | "
          f"負邊(排斥): {int((engine.W_csr.data < 0).sum()):,}")
    # ── 4. 排程設定 ──────────────────────────────────────────────────────────
    # Stage 3.5: λ 量級校準
    # 之前 0.3 太大壓死 focal loss，best_round 早停在第 8 輪
    # 量級分析：focal_loss gradient ~1e-4，L̃*f ~2，所以 λ ≈ 5e-5 ~ 1e-4 才對等
    LAMBDA_PEAK = 1e-3                    # 上限：0.3 → 1e-4（縮 3000 倍）
    LAMBDA_WARMUP = 100                   # 預熱：50 → 100（給梯度多點時間穩定）
    lambda_schedule = lambda t: max(
        min(LAMBDA_PEAK * t / LAMBDA_WARMUP, LAMBDA_PEAK),
        1e-6,                             # 下限：1e-4 → 1e-7（第 0 輪不能是 0）
    )
    # EMA α 不動（之前的設定沒問題）
    ema_alpha_schedule = lambda t: min(0.3 + 0.012 * t, 0.9)
    print(f"  詐騙率 Train: {y_train.mean()*100:.3f}%")
    print(f"  詐騙率 Val:   {y_val.mean()*100:.3f}%")
    print(f"  詐騙率 Test:  {y_test.mean()*100:.3f}%")

    if y_test.mean() < 0.001:
        raise RuntimeError(
            f"測試集詐騙率極低 ({y_test.mean()*100:.4f}%)，"
            f"PR-AUC 下界 ≈ {y_test.mean():.4f}，"
            f"請先檢查 TemporalDataSplitter 切分邏輯。"
        )
    # 在 run_lightgbm_dsl 之前，先跑這個純 baseline
    print("\n─── Pure LightGBM Baseline（無任何自定義）───")
    train_data_b = lgb.Dataset(X_train, label=y_train)
    val_data_b   = lgb.Dataset(X_val,   label=y_val, reference=train_data_b)

    params_baseline = {
        'objective':         'binary',
        'metric':            'average_precision',
        'scale_pos_weight':  78,
        
        # 模型容量
        'num_leaves':        255,
        'max_depth':         -1,
        'min_child_samples': 100,
        
        # 學習動態
        'learning_rate':     0.05,
        
        # 正則化
        'feature_fraction':  0.8,
        'bagging_fraction':  0.8,
        'bagging_freq':      5,
        'lambda_l1':         0.1,
        'lambda_l2':         1.0,
        
        # 雜項
        'verbose':           -1,
        'seed':              42,
        'n_jobs':            -1,
    }
    model_b = lgb.train(
        params_baseline, train_data_b,
        num_boost_round=800,                              # 300 → 800（lr 變小要更多輪）
        valid_sets=[val_data_b],
        callbacks=[
            lgb.early_stopping(50, verbose=False),        # 30 → 50
            lgb.log_evaluation(100),                      # 印少一點
        ],
    )
    # === 訓練完成，跑全方位報表 ===
    print(f"\n{'═'*70}")
    print(f"  Stage 2.5 完整評估報表 (best_round={model_b.best_iteration})")
    print(f"{'═'*70}")

    # 三集合的預測
    preds_train = model_b.predict(X_train)
    preds_val   = model_b.predict(X_val)
    preds_test  = model_b.predict(X_test)

    # Threshold 在 val 上選，套到 train/test（防止 test threshold 偷調）
    metrics_val   = evaluate_full('val',   y_val,   preds_val,   threshold=None)
    threshold_locked = metrics_val['threshold']
    metrics_train = evaluate_full('train', y_train, preds_train, threshold=threshold_locked)
    metrics_test  = evaluate_full('test',  y_test,  preds_test,  threshold=threshold_locked)

    # best_round / best_aucpr 額外印
    print(f"\n  best_round = {model_b.best_iteration}")
    print(f"  best_val_AP = {metrics_val['AP']:.4f}")
    # ══════════════════════════════════════════════════════════════════════════
    # Stage 3: DSL 訓練啟動
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n\n{'═'*70}")
    print(f"  Stage 3: DSL 訓練啟動")
    print(f"{'═'*70}")
    
    model_dsl, preds_test_dsl = run_lightgbm_dsl(
        X_train, y_train,
        X_val,   y_val,
        X_test,  y_test,
        train_node_indices=train_node_indices,
        engine=engine,
        lambda_schedule=lambda_schedule,
        ema_alpha_schedule=ema_alpha_schedule,
        focal_gamma=2.0,
        num_boost_round=800,
        early_stopping_rounds=50,
    )
    
    # === Stage 3 完整報表 ===
    print(f"\n{'═'*70}")
    print(f"  Stage 3 (DSL) 完整評估報表 (best_round={model_dsl.best_iteration})")
    print(f"{'═'*70}")
    
    def to_proba(raw):
        return 1.0 / (1.0 + np.exp(-raw))
    
    preds_train_dsl  = to_proba(model_dsl.predict(X_train))
    preds_val_dsl    = to_proba(model_dsl.predict(X_val))
    preds_test_dsl_p = to_proba(model_dsl.predict(X_test))
    
    metrics_val_dsl   = evaluate_full('val',   y_val,   preds_val_dsl,    threshold=None)
    thr_lock_dsl      = metrics_val_dsl['threshold']
    metrics_train_dsl = evaluate_full('train', y_train, preds_train_dsl,  threshold=thr_lock_dsl)
    metrics_test_dsl  = evaluate_full('test',  y_test,  preds_test_dsl_p, threshold=thr_lock_dsl)
    
    print(f"\n  best_round  = {model_dsl.best_iteration}")
    print(f"  best_val_AP = {metrics_val_dsl['AP']:.4f}")