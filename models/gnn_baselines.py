# 檔案位置：./models/gnn_baselines.py  (專案根目錄 models/ 之下)
#
# ════════════════════════════════════════════════════════════════════════════════
#  GNN Baselines（GCN / GraphSAGE）— 純 PyTorch 稀疏實作
#  GNN Baselines for the DSGLRGBoost OOT/PIT protocol — dependency-light PyTorch
# ════════════════════════════════════════════════════════════════════════════════
#
#  研究定位
#  ─────────────────────────────────────────────────────────────────
#  原始 DGraph-Fin 論文以「隨機 70/15/15」transductive 切分評估 GCN / GraphSAGE
#  等同質性 GNN。本研究主張：在「動態圖 + 嚴格 OOT/PIT」的反穿越紀律下重評這些
#  baseline，才能與我們的 DSGLRGBoost（符號圖拉普拉斯正則化 GBDT）公平對照。
#
#  因此本檔案提供的 GCN / GraphSAGE 並非「另一套隨機切分跑分」，而是要被餵入
#  與 train_v3 完全相同的：
#     (a) OOT 節點切分 V_train/V_val/V_test（依 node birth time，見 §3.2.2）；
#     (b) phase-end PIT 圖快照 G^(T_train) ⊆ G^(T_val) ⊆ G^(T_test)（見 §3.2.3）。
#  訊息傳遞（message passing）只在「當前階段合法的歷史快照」上進行，未來邊被物理
#  截斷，故 GNN baseline 與我們的方法承受相同的時序約束 → 對照才誠實可解讀。
#
#  為何不用 PyTorch-Geometric？
#  ─────────────────────────────────────────────────────────────────
#  1. 依賴輕量：PyG 需 torch-scatter / torch-sparse 與 torch+CUDA 版本精準對齊，
#     在 |V|≈3.7M 的環境部署常出問題。本檔案僅依賴 `torch` 一個套件。
#  2. 可稽核性：GCN（Kipf & Welling, 2017）與 GraphSAGE-mean（Hamilton et al., 2017）
#     的傳播數學在此以稀疏矩陣乘法「攤開」直寫，審稿人可逐行核對，無黑箱層。
#  3. 記憶體：全圖 full-batch 前傳以 torch.sparse.mm 完成，O(NNZ) 而非 O(N^2)。
#
#  傳播公式（canonical）
#  ─────────────────────────────────────────────────────────────────
#  GCN  :  H^{(l+1)} = σ( Â_sym · H^{(l)} W^{(l)} ),
#          Â_sym = D̂^{-1/2} (A+I) D̂^{-1/2}  （含自環、對稱正規化）
#  SAGE :  H^{(l+1)} = σ( H^{(l)} W_root + (D^{-1} A) H^{(l)} W_neigh ),
#          即 mean aggregator（不含自環，自身資訊由 root 線性層承載）
#
#  圖方向性
#  ─────────────────────────────────────────────────────────────────
#  原論文對 GAD 方法「convert DGraph into an undirected one for comparison」。
#  為忠實對齊，本 baseline 預設 to_undirected=True（與我方主方法保留有向相對照，
#  方向性影響可於消融以 to_undirected=False 檢視）。
# ════════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════════════════════
# §A  圖結構前處理：無向化 + 正規化稀疏鄰接
# ══════════════════════════════════════════════════════════════════════════════

def to_undirected(edge_index: torch.Tensor) -> torch.Tensor:
    """
    將有向 edge_index (2, E) 對稱化為無向 (2, 2E)：對每條 (u,v) 補上 (v,u)。
    重複邊與多重邊將於 build_normalized_adjacency 的 coalesce 階段合併。
    """
    src, dst = edge_index[0], edge_index[1]
    row = torch.cat([src, dst], dim=0)
    col = torch.cat([dst, src], dim=0)
    return torch.stack([row, col], dim=0)


def build_normalized_adjacency(
    edge_index: torch.Tensor,
    num_nodes: int,
    norm: str = "sym",
    add_self_loops: bool = True,
    make_undirected: bool = True,
    binarize: bool = True,
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    由 edge_index 建構正規化後的「稀疏」鄰接矩陣（coalesced sparse_coo_tensor）。

    參數
    ────
    edge_index     : (2, E) long，PIT 快照的合法歷史邊（src, dst）。
    num_nodes      : 全域節點數 |V|（即使該快照中多數節點為孤立點，仍以全域 N 為形狀）。
    norm           : 'sym'  → D̂^{-1/2} Â D̂^{-1/2}（GCN）；
                     'row'  → D^{-1} A（GraphSAGE mean aggregator）；
                     'none' → 不正規化（回傳二值 / 計數鄰接）。
    add_self_loops : True → 加入自環 I（GCN 需要；SAGE mean 不需要）。
    make_undirected: True → 對稱化（對齊原論文對 GAD 方法的無向化處理）。
    binarize       : True → 多重邊塌縮為 1（標準 GCN/SAGE 假設二值結構）；
                     False → 保留 coalesce 後的邊計數作為權重。

    回傳
    ────
    A_norm : torch.sparse_coo_tensor，shape=(N, N)，已 coalesce，可直接餵 torch.sparse.mm。
    """
    assert norm in ("sym", "row", "none"), f"未知 norm 模式: {norm}"
    if device is None:
        device = edge_index.device

    ei = to_undirected(edge_index) if make_undirected else edge_index
    ei = ei.to(device=device, dtype=torch.long)

    # ── 1) coalesce 合併重複 / 多重邊 ─────────────────────────────────────────
    vals = torch.ones(ei.size(1), dtype=dtype, device=device)
    A = torch.sparse_coo_tensor(ei, vals, (num_nodes, num_nodes)).coalesce()
    idx = A.indices()
    vals = A.values()
    if binarize:
        vals = torch.ones_like(vals)  # 多重邊 → 1

    # ── 2) 加入自環（GCN）────────────────────────────────────────────────────
    if add_self_loops:
        loop = torch.arange(num_nodes, device=device, dtype=torch.long)
        loop_idx = torch.stack([loop, loop], dim=0)
        idx = torch.cat([idx, loop_idx], dim=1)
        vals = torch.cat([vals, torch.ones(num_nodes, dtype=dtype, device=device)])
        # 二次 coalesce：若原圖已含 (i,i)，自環與其合併
        A = torch.sparse_coo_tensor(idx, vals, (num_nodes, num_nodes)).coalesce()
        idx = A.indices()
        vals = A.values()
        if binarize:
            vals = vals.clamp_(max=1.0)

    # ── 3) 度數計算（row-sum）─────────────────────────────────────────────────
    deg = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg.index_add_(0, idx[0], vals)

    # ── 4) 正規化 ─────────────────────────────────────────────────────────────
    if norm == "sym":
        dinv_sqrt = deg.pow(-0.5)
        dinv_sqrt[torch.isinf(dinv_sqrt)] = 0.0  # 孤立點（理論上加自環後 deg≥1，這裡仍防護）
        norm_vals = dinv_sqrt[idx[0]] * vals * dinv_sqrt[idx[1]]
    elif norm == "row":
        dinv = deg.reciprocal()
        dinv[torch.isinf(dinv)] = 0.0  # deg=0 的節點 → 鄰居均值貢獻 0（自身資訊由 root 線性層承載）
        norm_vals = dinv[idx[0]] * vals
    else:  # 'none'
        norm_vals = vals

    A_norm = torch.sparse_coo_tensor(idx, norm_vals, (num_nodes, num_nodes)).coalesce()
    return A_norm


# ══════════════════════════════════════════════════════════════════════════════
# §B  卷積層（純稀疏實作）
# ══════════════════════════════════════════════════════════════════════════════

class SparseGCNConv(nn.Module):
    """
    GCN 卷積層（Kipf & Welling, 2017）。
    前傳：out = Â_sym · (X W) + b
    其中 Â_sym 由 build_normalized_adjacency(norm='sym', add_self_loops=True) 預先算好並傳入，
    故本層本身不重算正規化（每個 PIT 快照只需正規化一次，避免每 epoch 重算）。
    """

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, adj_sym: torch.Tensor) -> torch.Tensor:
        h = self.lin(x)                       # (N, out)  先做特徵變換
        out = torch.sparse.mm(adj_sym, h)     # (N, out)  再做對稱正規化鄰域聚合
        if self.bias is not None:
            out = out + self.bias             # bias 在聚合後加，避免被正規化係數縮放
        return out


class SparseSAGEConv(nn.Module):
    """
    GraphSAGE mean aggregator 層（Hamilton et al., 2017）。
    前傳：out = X W_root + (D^{-1} A) X W_neigh
    其中 (D^{-1} A) 由 build_normalized_adjacency(norm='row', add_self_loops=False) 預算傳入。
    自身資訊由 root 線性層獨立承載，故鄰接「不含自環」。
    """

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.lin_root = nn.Linear(in_dim, out_dim, bias=bias)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_root.weight)
        nn.init.xavier_uniform_(self.lin_neigh.weight)
        if self.lin_root.bias is not None:
            nn.init.zeros_(self.lin_root.bias)

    def forward(self, x: torch.Tensor, adj_mean: torch.Tensor) -> torch.Tensor:
        h_neigh = torch.sparse.mm(adj_mean, x)        # (N, in) 鄰居均值
        return self.lin_root(x) + self.lin_neigh(h_neigh)


# ══════════════════════════════════════════════════════════════════════════════
# §C  模型（多層堆疊）
# ══════════════════════════════════════════════════════════════════════════════

class _BaseGNN(nn.Module):
    """GCN / GraphSAGE 共用骨架：L 層卷積 + (BatchNorm) + ReLU + Dropout。輸出為 2 類 logits。"""

    expects_norm: str = "sym"          # 子類覆寫：建鄰接時要用的 norm 模式
    expects_self_loops: bool = True    # 子類覆寫：建鄰接時是否加自環

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 2,
        num_layers: int = 2,
        dropout: float = 0.5,
        use_batchnorm: bool = True,
        l2_normalize: bool = False,   # SAGE 論文選用的逐節點 L2 正規化
    ):
        super().__init__()
        assert num_layers >= 1
        self.dropout = dropout
        self.l2_normalize = l2_normalize
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        for l in range(num_layers):
            self.convs.append(self._make_conv(dims[l], dims[l + 1]))
        if use_batchnorm:
            for l in range(num_layers - 1):       # 最後一層（輸出 logits）不加 BN
                self.bns.append(nn.BatchNorm1d(dims[l + 1]))
        self.use_batchnorm = use_batchnorm

    def _make_conv(self, in_dim: int, out_dim: int) -> nn.Module:
        raise NotImplementedError

    def reset_parameters(self):
        for c in self.convs:
            c.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        x        : (N, F) 全域節點特徵（已標準化）。
        adj_norm : 與本模型 expects_norm / expects_self_loops 相容的正規化稀疏鄰接，
                   對應「當前 PIT 階段快照」。訓練用 train 快照、驗證用 val 快照、測試用 test 快照。
        回傳      : (N, out_dim) 全節點 logits（下游只取目標節點子集計算 loss / 指標）。
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, adj_norm)
            if i < len(self.convs) - 1:
                if self.use_batchnorm:
                    x = self.bns[i](x)
                x = F.relu(x)
                if self.l2_normalize:
                    x = F.normalize(x, p=2.0, dim=1)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GCN(_BaseGNN):
    expects_norm = "sym"
    expects_self_loops = True

    def _make_conv(self, in_dim, out_dim):
        return SparseGCNConv(in_dim, out_dim)


class GraphSAGE(_BaseGNN):
    expects_norm = "row"
    expects_self_loops = False

    def _make_conv(self, in_dim, out_dim):
        return SparseSAGEConv(in_dim, out_dim)


# ══════════════════════════════════════════════════════════════════════════════
# §D  工廠函式
# ══════════════════════════════════════════════════════════════════════════════

_MODEL_REGISTRY = {
    "gcn": GCN,
    "graphsage": GraphSAGE,
    "sage": GraphSAGE,
}


def build_model(name: str, in_dim: int, **kwargs) -> _BaseGNN:
    """依名稱建立 GNN baseline。name ∈ {'gcn', 'graphsage'}。"""
    key = name.strip().lower()
    if key not in _MODEL_REGISTRY:
        raise ValueError(f"未知模型 '{name}'，可用：{sorted(set(_MODEL_REGISTRY))}")
    return _MODEL_REGISTRY[key](in_dim=in_dim, **kwargs)


# ══════════════════════════════════════════════════════════════════════════════
# §E  不平衡分類損失
# ══════════════════════════════════════════════════════════════════════════════

def compute_class_weights(y_train: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """
    反頻率類別權重：w_c = N / (C · n_c)。
    對 2 類而言，正類（詐騙）權重 ≈ n_neg/n_pos × 常數，與 train_c1.compute_scale_pos_weight 同精神。
    """
    counts = torch.bincount(y_train, minlength=num_classes).float()
    counts = counts.clamp(min=1.0)
    weights = counts.sum() / (num_classes * counts)
    return weights


def focal_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    二類 Focal Loss（Lin et al., 2017），語義對齊 DSL7 FocalLossEngine：
    alpha 為「正類（詐騙=1）」的權重，負類權重為 (1-alpha)；gamma 為聚焦參數。
    logits: (N, 2)；y: (N,) ∈ {0,1}。
    """
    logp = F.log_softmax(logits, dim=1)
    p = logp.exp().clamp(min=eps, max=1.0 - eps)
    y = y.long()
    logp_t = logp.gather(1, y.unsqueeze(1)).squeeze(1)
    p_t = p.gather(1, y.unsqueeze(1)).squeeze(1)
    alpha_t = torch.where(y == 1, torch.full_like(p_t, alpha), torch.full_like(p_t, 1.0 - alpha))
    loss = -alpha_t * (1.0 - p_t).pow(gamma) * logp_t
    return loss.mean()


def build_loss_fn(
    loss_type: str,
    y_train: torch.Tensor,
    device: torch.device,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
):
    """
    回傳 loss_fn(logits, y)。loss_type ∈ {'ce', 'weighted_ce', 'focal'}。
      - 'ce'          : 標準交叉熵（不加權；AUC 類排序指標下仍可用，但 recall 偏低）。
      - 'weighted_ce' : 反頻率加權交叉熵（高度不平衡下的標準作法，預設）。
      - 'focal'       : Focal Loss，與本研究主方法（DSL7）同損失族，利於 loss-controlled 對照。
    """
    lt = loss_type.strip().lower()
    if lt == "ce":
        return lambda logits, y: F.cross_entropy(logits, y.long())
    if lt == "weighted_ce":
        w = compute_class_weights(y_train.to(device)).to(device)
        return lambda logits, y: F.cross_entropy(logits, y.long(), weight=w)
    if lt == "focal":
        return lambda logits, y: focal_loss(logits, y, alpha=focal_alpha, gamma=focal_gamma)
    raise ValueError(f"未知 loss_type '{loss_type}'，可用：ce | weighted_ce | focal")


@torch.no_grad()
def predict_fraud_proba(logits: torch.Tensor) -> torch.Tensor:
    """由 2 類 logits 取 P(class=1)（詐騙機率），供 AUCPR / ROC-AUC / Recall@K 使用。"""
    return F.softmax(logits, dim=1)[:, 1]
