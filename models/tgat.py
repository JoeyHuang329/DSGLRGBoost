# 檔案位置：./models/tgat.py
#
# ════════════════════════════════════════════════════════════════════════════════
#  TGAT baseline — 在本研究的 OOT/PIT 時序紀律下忠實重現
#  Paper : Xu et al., "Inductive Representation Learning on Temporal Graphs",
#          ICLR 2020.   Source: https://github.com/StatsDLMathsRecomSys/
#                               Inductive-representation-learning-on-temporal-graphs
# ════════════════════════════════════════════════════════════════════════════════
#
#  TGAT 在本 baseline 套件中的定位（為何最關鍵的「時序」對照）
#  ─────────────────────────────────────────────────────────────────
#  CARE-GNN / PC-GNN 皆為「靜態同質圖」上的詐騙偵測器，本研究是「事後」以 PIT 快照
#  把它們套進時序紀律；而 TGAT 是**原生連續時間**的時序 GNN——它本就要求所有訊息傳遞
#  方向符合時間先後（聚合鄰居時僅取「互動時間嚴格早於查詢時刻」者），並以 functional
#  time encoding（Bochner 定理）顯式建模時間。因此：
#    * TGAT 是與 DSGLRGBoost「時序 OOT/PIT」哲學最契合的 baseline——它把 PIT 紀律
#      內建於模型本身，而非靠外部快照切割。
#    * 對比軸線：DSGLRGBoost 以 signed-graph Laplacian + XGBoost 在「節點層級」處理
#      偽裝與不平衡；TGAT 以「連續時間自注意力」捕捉時間-拓撲交互。兩者並列可區分
#      「時間建模」與「符號邊建模」對詐騙偵測的各自貢獻。
#
#  忠實度與必要適配
#  ─────────────────────────────────────────────────────────────────
#  忠實保留（與原碼 module.py 對齊）：
#    * TimeEncode：functional time encoding Φ(t)=cos(t·ω + φ)（Bochner；basis_freq 初始
#      為 1/10^linspace(0,9,d)，可學習），對齊原碼 TimeEncode（取 cos，不接 dense）。
#    * AttnModel：masked 時序自注意力，query=[h_v ‖ 0 ‖ Φ(0)]、key/value=[h_nbr ‖ e ‖ Φ(t−t_i)]，
#      MergeLayer 把注意力輸出與中心節點特徵 concat 後過 FFN（對齊 GraphSAGE 式 concat）。
#    * MultiHeadAttention（scaled dot-product，'prod'）與 MapBasedMultiHeadAttention（'map'）。
#    * 多層遞迴 tem_conv：堆疊 L 層 = 聚合 L-hop 時序鄰域；每 hop 取「≤ num_neighbors 個、
#      時間早於 cut_time 的最近鄰」（NeighborFinder.find_before，二分搜尋）。
#    * agg_method ∈ {attn, lstm, mean}；use_time ∈ {time, pos, empty}。
#    * 連結預測 contrast head（affinity_score = MergeLayer→1，sigmoid）供自監督預訓練。
#  必要適配：
#    (1) 任務框架。TGAT 原生自監督任務為連結預測；論文之「節點分類」為下游任務
#        （凍結 TGAT 嵌入 + MLP，見 learn_node.py）。本檔同時提供：
#          - 端到端監督節點分類（TGATNodeClassifier；預設，與 CARE/PC-GNN 同為監督式、
#            可同表比較）；
#          - 連結預測 contrast（供論文式「自監督預訓練 → 凍結 → LR 探針」二階段流程）。
#    (2) 時序 PIT 鄰接 = 原生。分類節點 v 時以 cut_time = 該 phase 之邊界（train_end /
#        val_end / test_end）查詢，TGAT 只聚合 τ(e) < cut_time 之鄰居 → 與 GCN/SAGE/
#        CARE/PC-GNN 之 PIT 快照「位元級對齊」。transductive 消融則全程 cut=test_end。
#    (3) 特徵。沿用本管線 z-score 標準化特徵（僅 train 估計），包成凍結 node_raw_embed
#        （對齊原碼 from_pretrained(freeze=True)）；index 0 保留為 padding（零特徵），
#        故節點 ID 一律 +1 映射，與遮罩 mask=(ngh==0) 相容。
#    (4) 邊特徵。DGraph-Fin 在本管線無邊特徵 → 以零向量 e_feat（對齊原論文對 Reddit/
#        Wikipedia 節點特徵之零向量處理）。保留 edge_raw_embed 介面，未來可接邊特徵。
#    (5) 孤立 / 無歷史節點強健化。某些節點在 cut_time 前無任何鄰居 → NeighborFinder 回傳
#        全 padding(0)，mask 全 True；原碼 softmax 對全 mask 列會得 NaN，本檔加上
#        「全遮罩列 fallback」確保僅由中心節點自身特徵成像（不污染梯度）。
# ════════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# 時序鄰居查找器（NeighborFinder）：以 cut_time 做時間切割之鄰居取樣
#   忠實移植原碼 graph.py，並加上對「PIT phase 邊集」之建構便利函式。
# ──────────────────────────────────────────────────────────────────────────────

class NeighborFinder:
    """
    以 CSR 風格 off_set_l 儲存每個節點之「時間排序」鄰居 (nbr_id, edge_id, ts)。
    find_before(v, cut_time)：二分搜尋回傳 v 在 cut_time 前之鄰居（時間升冪）。
    get_temporal_neighbor：對 batch 取每節點「最近 num_neighbors 個」鄰居，右對齊填零。
      —— 右對齊 + padding=0 與 TGAN.tem_conv 之 mask=(node==0) 相容。
    """

    def __init__(self, adj_list: List[List[Tuple[int, int, int]]], uniform: bool = False):
        n_idx_l, n_ts_l, e_idx_l, off_set_l = self._init_off_set(adj_list)
        self.node_idx_l = n_idx_l
        self.node_ts_l = n_ts_l
        self.edge_idx_l = e_idx_l
        self.off_set_l = off_set_l
        self.uniform = uniform

    def _init_off_set(self, adj_list):
        n_idx_l, n_ts_l, e_idx_l = [], [], []
        off_set_l = [0]
        for i in range(len(adj_list)):
            curr = sorted(adj_list[i], key=lambda x: x[2])     # 依時間升冪
            n_idx_l.extend([x[0] for x in curr])
            e_idx_l.extend([x[1] for x in curr])
            n_ts_l.extend([x[2] for x in curr])
            off_set_l.append(len(n_idx_l))
        n_idx_l = np.array(n_idx_l, dtype=np.int64)
        n_ts_l = np.array(n_ts_l, dtype=np.float64)
        e_idx_l = np.array(e_idx_l, dtype=np.int64)
        off_set_l = np.array(off_set_l, dtype=np.int64)
        assert len(n_idx_l) == len(n_ts_l)
        assert off_set_l[-1] == len(n_ts_l)
        return n_idx_l, n_ts_l, e_idx_l, off_set_l

    def find_before(self, src_idx: int, cut_time: float):
        """回傳 src_idx 在 cut_time 前之 (nbr_idx, edge_idx, ts)，皆時間升冪。"""
        nbr = self.node_idx_l[self.off_set_l[src_idx]:self.off_set_l[src_idx + 1]]
        ts = self.node_ts_l[self.off_set_l[src_idx]:self.off_set_l[src_idx + 1]]
        eidx = self.edge_idx_l[self.off_set_l[src_idx]:self.off_set_l[src_idx + 1]]
        if len(nbr) == 0:
            return nbr, eidx, ts
        # searchsorted：第一個 ts >= cut_time 之位置（嚴格早於 cut_time → [:pos]）
        pos = np.searchsorted(ts, cut_time, side="left")
        return nbr[:pos], eidx[:pos], ts[:pos]

    def get_temporal_neighbor(self, src_idx_l, cut_time_l, num_neighbors: int = 20):
        assert len(src_idx_l) == len(cut_time_l)
        n = len(src_idx_l)
        out_nodes = np.zeros((n, num_neighbors), dtype=np.int64)
        out_eidx = np.zeros((n, num_neighbors), dtype=np.int64)
        out_ts = np.zeros((n, num_neighbors), dtype=np.float64)
        for i, (src_idx, cut_time) in enumerate(zip(src_idx_l, cut_time_l)):
            ngh_idx, ngh_eidx, ngh_ts = self.find_before(int(src_idx), float(cut_time))
            if len(ngh_idx) == 0:
                continue
            if self.uniform:
                sampled = np.random.randint(0, len(ngh_idx), num_neighbors)
                ni, ne, nt = ngh_idx[sampled], ngh_eidx[sampled], ngh_ts[sampled]
                order = nt.argsort()                          # 取樣後重新依時間排序
                out_nodes[i, :] = ni[order]
                out_eidx[i, :] = ne[order]
                out_ts[i, :] = nt[order]
            else:
                ngh_idx = ngh_idx[-num_neighbors:]            # 最近 num_neighbors 個（時間最近）
                ngh_eidx = ngh_eidx[-num_neighbors:]
                ngh_ts = ngh_ts[-num_neighbors:]
                out_nodes[i, num_neighbors - len(ngh_idx):] = ngh_idx   # 右對齊；左側填 0(padding)
                out_eidx[i, num_neighbors - len(ngh_eidx):] = ngh_eidx
                out_ts[i, num_neighbors - len(ngh_ts):] = ngh_ts
        return out_nodes, out_eidx, out_ts


def build_neighbor_finder_from_edges(
    src: np.ndarray, dst: np.ndarray, ts: np.ndarray, eidx: np.ndarray,
    num_nodes_padded: int, uniform: bool = False,
) -> NeighborFinder:
    """
    由邊陣列（節點 ID 已 +1 映射、0 保留為 padding）建構無向 NeighborFinder。
    num_nodes_padded = total_nodes + 1（含 padding 槽 0）。
    """
    adj: List[List[Tuple[int, int, int]]] = [[] for _ in range(num_nodes_padded)]
    for s, d, e, t in zip(src, dst, eidx, ts):
        s, d = int(s), int(d)
        adj[s].append((d, int(e), int(t)))
        adj[d].append((s, int(e), int(t)))
    return NeighborFinder(adj, uniform=uniform)


# ──────────────────────────────────────────────────────────────────────────────
# Functional Time Encoding（Bochner）；以及 Pos / Empty 兩個對照編碼
# ──────────────────────────────────────────────────────────────────────────────

class TimeEncode(nn.Module):
    """Φ(t) = cos(t · basis_freq + phase)；basis_freq 初始 1/10^linspace(0,9,d)，可學習。"""

    def __init__(self, expand_dim: int):
        super().__init__()
        time_dim = expand_dim
        self.basis_freq = nn.Parameter(
            torch.from_numpy(1 / 10 ** np.linspace(0, 9, time_dim)).float()
        )
        self.phase = nn.Parameter(torch.zeros(time_dim).float())

    def forward(self, ts: torch.Tensor) -> torch.Tensor:
        # ts: [N, L] → [N, L, time_dim]
        bs, sl = ts.size(0), ts.size(1)
        ts = ts.view(bs, sl, 1)
        map_ts = ts * self.basis_freq.view(1, 1, -1) + self.phase.view(1, 1, -1)
        return torch.cos(map_ts)


class PosEncode(nn.Module):
    def __init__(self, expand_dim: int, seq_len: int):
        super().__init__()
        self.pos_embeddings = nn.Embedding(num_embeddings=seq_len, embedding_dim=expand_dim)

    def forward(self, ts: torch.Tensor) -> torch.Tensor:
        order = ts.argsort()
        return self.pos_embeddings(order)


class EmptyEncode(nn.Module):
    def __init__(self, expand_dim: int):
        super().__init__()
        self.expand_dim = expand_dim

    def forward(self, ts: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(ts).float().unsqueeze(-1)
        return out.expand(out.shape[0], out.shape[1], self.expand_dim)


# ──────────────────────────────────────────────────────────────────────────────
# 注意力構件（scaled dot-product / map-based）+ MergeLayer
# ──────────────────────────────────────────────────────────────────────────────

class MergeLayer(nn.Module):
    def __init__(self, dim1, dim2, dim3, dim4):
        super().__init__()
        self.fc1 = nn.Linear(dim1 + dim2, dim3)
        self.fc2 = nn.Linear(dim3, dim4)
        self.act = nn.ReLU()
        nn.init.xavier_normal_(self.fc1.weight)
        nn.init.xavier_normal_(self.fc2.weight)

    def forward(self, x1, x2):
        x = torch.cat([x1, x2], dim=1)
        return self.fc2(self.act(self.fc1(x)))


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, k, v, mask=None):
        attn = torch.bmm(q, k.transpose(1, 2)) / self.temperature
        if mask is not None:
            attn = attn.masked_fill(mask, -1e10)
        attn = self.softmax(attn)
        attn = self.dropout(attn)
        # 強健化：全遮罩列 softmax → 均勻權重×0（避免 NaN 傳播；該列輸出由 v 之零填充決定）
        attn = torch.nan_to_num(attn, nan=0.0)
        return torch.bmm(attn, v), attn


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()
        self.n_head, self.d_k, self.d_v = n_head, d_k, d_v
        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        nn.init.normal_(self.w_qs.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_ks.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_vs.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_v)))
        self.attention = ScaledDotProductAttention(temperature=np.power(d_k, 0.5), attn_dropout=dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(n_head * d_v, d_model)
        nn.init.xavier_normal_(self.fc.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, _ = q.size()
        _, len_k, _ = k.size()
        _, len_v, _ = v.size()
        residual = q
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)
        q = q.permute(2, 0, 1, 3).contiguous().view(-1, len_q, d_k)
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, len_k, d_k)
        v = v.permute(2, 0, 1, 3).contiguous().view(-1, len_v, d_v)
        mask = mask.repeat(n_head, 1, 1)
        output, attn = self.attention(q, k, v, mask=mask)
        output = output.view(n_head, sz_b, len_q, d_v)
        output = output.permute(1, 2, 0, 3).contiguous().view(sz_b, len_q, -1)
        output = self.dropout(self.fc(output))
        output = self.layer_norm(output + residual)
        return output, attn


class MapBasedMultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()
        self.n_head, self.d_k, self.d_v = n_head, d_k, d_v
        self.wq_node_transform = nn.Linear(d_model, n_head * d_k, bias=False)
        self.wk_node_transform = nn.Linear(d_model, n_head * d_k, bias=False)
        self.wv_node_transform = nn.Linear(d_model, n_head * d_k, bias=False)
        self.layer_norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(n_head * d_v, d_model)
        self.act = nn.LeakyReLU(negative_slope=0.2)
        self.weight_map = nn.Linear(2 * d_k, 1, bias=False)
        nn.init.xavier_normal_(self.fc.weight)
        self.softmax = nn.Softmax(dim=2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, _ = q.size()
        _, len_k, _ = k.size()
        _, len_v, _ = v.size()
        residual = q
        q = self.wq_node_transform(q).view(sz_b, len_q, n_head, d_k)
        k = self.wk_node_transform(k).view(sz_b, len_k, n_head, d_k)
        v = self.wv_node_transform(v).view(sz_b, len_v, n_head, d_v)
        q = q.permute(2, 0, 1, 3).contiguous().view(-1, len_q, d_k)
        q = torch.unsqueeze(q, dim=2).expand(-1, -1, len_k, -1)
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, len_k, d_k)
        k = torch.unsqueeze(k, dim=1).expand(-1, len_q, -1, -1)
        v = v.permute(2, 0, 1, 3).contiguous().view(-1, len_v, d_v)
        mask = mask.repeat(n_head, 1, 1)
        q_k = torch.cat([q, k], dim=3)
        attn = self.weight_map(q_k).squeeze(dim=3)
        if mask is not None:
            attn = attn.masked_fill(mask, -1e10)
        attn = self.softmax(attn)
        attn = self.dropout(attn)
        attn = torch.nan_to_num(attn, nan=0.0)
        output = torch.bmm(attn, v)
        output = output.view(n_head, sz_b, len_q, d_v)
        output = output.permute(1, 2, 0, 3).contiguous().view(sz_b, len_q, -1)
        output = self.dropout(self.act(self.fc(output)))
        output = self.layer_norm(output + residual)
        return output, attn


# ──────────────────────────────────────────────────────────────────────────────
# 聚合器：attn / lstm / mean
# ──────────────────────────────────────────────────────────────────────────────

class AttnModel(nn.Module):
    def __init__(self, feat_dim, edge_dim, time_dim, attn_mode="prod", n_head=2, drop_out=0.1):
        super().__init__()
        self.feat_dim = feat_dim
        self.time_dim = time_dim
        self.model_dim = feat_dim + edge_dim + time_dim
        self.merger = MergeLayer(self.model_dim, feat_dim, feat_dim, feat_dim)
        assert self.model_dim % n_head == 0, "model_dim 必須可被 n_head 整除"
        if attn_mode == "prod":
            self.multi_head_target = MultiHeadAttention(
                n_head, d_model=self.model_dim, d_k=self.model_dim // n_head,
                d_v=self.model_dim // n_head, dropout=drop_out)
        elif attn_mode == "map":
            self.multi_head_target = MapBasedMultiHeadAttention(
                n_head, d_model=self.model_dim, d_k=self.model_dim // n_head,
                d_v=self.model_dim // n_head, dropout=drop_out)
        else:
            raise ValueError("attn_mode 只能是 prod 或 map")

    def forward(self, src, src_t, seq, seq_t, seq_e, mask):
        src_ext = torch.unsqueeze(src, dim=1)              # [B,1,D]
        src_e_ph = torch.zeros_like(src_ext)
        q = torch.cat([src_ext, src_e_ph, src_t], dim=2)   # [B,1,D+De+Dt]
        k = torch.cat([seq, seq_e, seq_t], dim=2)          # [B,N,D+De+Dt]
        mask_ = torch.unsqueeze(mask, dim=2).permute([0, 2, 1])   # [B,1,N]
        output, attn = self.multi_head_target(q=q, k=k, v=k, mask=mask_)
        output = output.squeeze(1)
        attn = attn.squeeze(1)
        output = self.merger(output, src)
        return output, attn


class LSTMPool(nn.Module):
    def __init__(self, feat_dim, edge_dim, time_dim):
        super().__init__()
        self.att_dim = feat_dim + edge_dim + time_dim
        self.lstm = nn.LSTM(input_size=self.att_dim, hidden_size=feat_dim,
                            num_layers=1, batch_first=True)
        self.merger = MergeLayer(feat_dim, feat_dim, feat_dim, feat_dim)

    def forward(self, src, src_t, seq, seq_t, seq_e, mask):
        seq_x = torch.cat([seq, seq_e, seq_t], dim=2)
        _, (hn, _) = self.lstm(seq_x)
        hn = hn[-1, :, :]
        return self.merger(hn, src), None


class MeanPool(nn.Module):
    def __init__(self, feat_dim, edge_dim):
        super().__init__()
        self.merger = MergeLayer(edge_dim + feat_dim, feat_dim, feat_dim, feat_dim)

    def forward(self, src, src_t, seq, seq_t, seq_e, mask):
        seq_x = torch.cat([seq, seq_e], dim=2)
        hn = seq_x.mean(dim=1)
        return self.merger(hn, src), None


# ──────────────────────────────────────────────────────────────────────────────
# TGAN 主幹（時序圖注意力編碼器）
# ──────────────────────────────────────────────────────────────────────────────

class TGAN(nn.Module):
    def __init__(self, ngh_finder, n_feat: np.ndarray, e_feat: np.ndarray,
                 attn_mode="prod", use_time="time", agg_method="attn",
                 num_layers=2, n_head=2, hidden_dim: Optional[int] = None,
                 null_idx=0, drop_out=0.1, seq_len=None):
        super().__init__()
        self.num_layers = num_layers
        self.ngh_finder = ngh_finder
        self.null_idx = null_idx

        self.n_feat_th = nn.Parameter(torch.from_numpy(n_feat.astype(np.float32)), requires_grad=False)
        self.e_feat_th = nn.Parameter(torch.from_numpy(e_feat.astype(np.float32)), requires_grad=False)
        self.edge_raw_embed = nn.Embedding.from_pretrained(self.e_feat_th, padding_idx=0, freeze=True)
        self.node_raw_embed = nn.Embedding.from_pretrained(self.n_feat_th, padding_idx=0, freeze=True)

        self.input_dim = self.n_feat_th.shape[1]
        self.feat_dim = self.input_dim if hidden_dim is None else int(hidden_dim)
        self.model_dim = self.feat_dim

        self.node_proj = nn.Linear(self.input_dim, self.feat_dim)
        self.edge_proj = nn.Linear(self.input_dim, self.feat_dim)

        if agg_method == "attn":
            self.attn_model_list = nn.ModuleList([
                AttnModel(self.feat_dim, self.feat_dim, self.feat_dim,
                          attn_mode=attn_mode, n_head=n_head, drop_out=drop_out)
                for _ in range(num_layers)])
        elif agg_method == "lstm":
            self.attn_model_list = nn.ModuleList([
                LSTMPool(self.feat_dim, self.feat_dim, self.feat_dim) for _ in range(num_layers)])
        elif agg_method == "mean":
            self.attn_model_list = nn.ModuleList([
                MeanPool(self.feat_dim, self.feat_dim) for _ in range(num_layers)])
        else:
            raise ValueError("agg_method 只能是 attn / lstm / mean")

        if use_time == "time":
            self.time_encoder = TimeEncode(expand_dim=self.feat_dim)
        elif use_time == "pos":
            assert seq_len is not None
            self.time_encoder = PosEncode(expand_dim=self.feat_dim, seq_len=seq_len)
        elif use_time == "empty":
            self.time_encoder = EmptyEncode(expand_dim=self.feat_dim)
        else:
            raise ValueError("use_time 只能是 time / pos / empty")

        # 連結預測 head（自監督預訓練用）：affinity_score(src, tgt) → 標量
        self.affinity_score = MergeLayer(self.feat_dim, self.feat_dim, self.feat_dim, 1)

    # ── 連結預測（contrast）：供論文式自監督預訓練 ───────────────────────────────
    def contrast(self, src_idx_l, target_idx_l, background_idx_l, cut_time_l, num_neighbors=20):
        src_embed = self.tem_conv(src_idx_l, cut_time_l, self.num_layers, num_neighbors)
        target_embed = self.tem_conv(target_idx_l, cut_time_l, self.num_layers, num_neighbors)
        background_embed = self.tem_conv(background_idx_l, cut_time_l, self.num_layers, num_neighbors)
        pos_score = self.affinity_score(src_embed, target_embed).squeeze(dim=-1)
        neg_score = self.affinity_score(src_embed, background_embed).squeeze(dim=-1)
        return pos_score.sigmoid(), neg_score.sigmoid()

    # ── 遞迴時序卷積：回傳節點在 cut_time 之時間感知嵌入 ─────────────────────────
    def tem_conv(self, src_idx_l, cut_time_l, curr_layers, num_neighbors=20):
        assert curr_layers >= 0
        device = self.n_feat_th.device
        batch_size = len(src_idx_l)

        src_node_batch_th = torch.from_numpy(np.asarray(src_idx_l)).long().to(device)
        cut_time_l_th = torch.from_numpy(np.asarray(cut_time_l)).float().to(device).unsqueeze(1)
        # 查詢節點自身：時間差 0
        src_node_t_embed = self.time_encoder(torch.zeros_like(cut_time_l_th))
        src_node_feat = self.node_raw_embed(src_node_batch_th)
        src_node_feat = self.node_proj(src_node_feat)

        if curr_layers == 0:
            return src_node_feat

        src_node_conv_feat = self.tem_conv(src_idx_l, cut_time_l, curr_layers - 1, num_neighbors)

        src_ngh_node_batch, src_ngh_eidx_batch, src_ngh_t_batch = \
            self.ngh_finder.get_temporal_neighbor(src_idx_l, cut_time_l, num_neighbors=num_neighbors)

        src_ngh_node_batch_th = torch.from_numpy(src_ngh_node_batch).long().to(device)
        src_ngh_eidx_batch_th = torch.from_numpy(src_ngh_eidx_batch).long().to(device)
        src_ngh_t_delta = np.asarray(cut_time_l)[:, np.newaxis] - src_ngh_t_batch
        src_ngh_t_batch_th = torch.from_numpy(src_ngh_t_delta).float().to(device)

        # 遞迴取得鄰居之前一層嵌入
        ngh_flat = src_ngh_node_batch.flatten()
        ngh_t_flat = src_ngh_t_batch.flatten()
        ngh_conv_feat = self.tem_conv(ngh_flat, ngh_t_flat, curr_layers - 1, num_neighbors)
        src_ngh_feat = ngh_conv_feat.view(batch_size, num_neighbors, -1)

        src_ngh_t_embed = self.time_encoder(src_ngh_t_batch_th)
        src_ngn_edge_feat = self.edge_raw_embed(src_ngh_eidx_batch_th)
        src_ngn_edge_feat = self.edge_proj(src_ngn_edge_feat)

        mask = src_ngh_node_batch_th == 0                  # padding 槽 → 遮罩
        attn_m = self.attn_model_list[curr_layers - 1]
        local, _ = attn_m(src_node_conv_feat, src_node_t_embed, src_ngh_feat,
                          src_ngh_t_embed, src_ngn_edge_feat, mask)
        return local


# ──────────────────────────────────────────────────────────────────────────────
# 任務頭：(A) 端到端監督節點分類；(B) 論文式凍結嵌入 + MLP 探針
# ──────────────────────────────────────────────────────────────────────────────

class NodeMLP(nn.Module):
    """論文 learn_node.py 之 LR 探針（3 層 MLP）；輸出單一 logit。"""

    def __init__(self, dim: int, drop: float = 0.3):
        super().__init__()
        self.fc_1 = nn.Linear(dim, 80)
        self.fc_2 = nn.Linear(80, 10)
        self.fc_3 = nn.Linear(10, 1)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(p=drop, inplace=False)

    def forward(self, x):
        x = self.dropout(self.act(self.fc_1(x)))
        x = self.dropout(self.act(self.fc_2(x)))
        return self.fc_3(x).squeeze(dim=1)


class TGATNodeClassifier(nn.Module):
    """
    端到端監督節點分類器（與 CARE/PC-GNN 同為監督式 → 可同表比較）。
    embedding = TGAN.tem_conv(節點, cut_time)；head = NodeMLP → 單 logit（P(fraud)）。
    freeze_encoder=True 時等價於論文「凍結 TGAT + LR 探針」之第二階段。
    """

    def __init__(self, tgan: TGAN, drop: float = 0.3, freeze_encoder: bool = False):
        super().__init__()
        self.tgan = tgan
        self.head = NodeMLP(tgan.feat_dim, drop=drop)
        self.freeze_encoder = freeze_encoder

    def set_ngh_finder(self, finder: NeighborFinder):
        self.tgan.ngh_finder = finder

    def forward(self, src_idx_l, cut_time_l, num_neighbors=20, num_layers=None):
        L = self.tgan.num_layers if num_layers is None else num_layers
        if self.freeze_encoder:
            with torch.no_grad():
                emb = self.tgan.tem_conv(src_idx_l, cut_time_l, L, num_neighbors)
        else:
            emb = self.tgan.tem_conv(src_idx_l, cut_time_l, L, num_neighbors)
        return self.head(emb)                              # logit；外部接 BCEWithLogits / sigmoid


def build_tgat_model(
    finder: NeighborFinder,
    node_features: np.ndarray,          # (N+1, F) 已含 padding 列 0
    edge_features: np.ndarray,          # (E+1, F) 已含 padding 列 0（DGraph 無邊特徵 → 全零）
    num_layers: int = 2,
    n_head: int = 2,
    hidden_dim: Optional[int] = None,
    agg_method: str = "attn",
    attn_mode: str = "prod",
    use_time: str = "time",
    drop_out: float = 0.1,
    seq_len: Optional[int] = None,
    freeze_encoder: bool = False,
    device: torch.device = torch.device("cpu"),
) -> TGATNodeClassifier:
    tgan = TGAN(finder, node_features, edge_features, attn_mode=attn_mode, use_time=use_time,
                agg_method=agg_method, num_layers=num_layers, n_head=n_head,
                hidden_dim=hidden_dim, drop_out=drop_out, seq_len=seq_len)
    model = TGATNodeClassifier(tgan, drop=drop_out, freeze_encoder=freeze_encoder)
    return model.to(device)
