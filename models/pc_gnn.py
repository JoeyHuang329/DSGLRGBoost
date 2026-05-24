# 檔案位置：./models/pc_gnn.py
#
# ════════════════════════════════════════════════════════════════════════════════
#  PC-GNN baseline — 在本研究的 OOT/PIT 時序紀律下忠實重現
#  Paper : Liu et al., "Pick and Choose: A GNN-based Imbalanced Learning Approach
#          for Fraud Detection", WWW 2021.
#  Source: https://github.com/PonderLY/PC-GNN （Modified from YingtongDou/CARE-GNN）
# ════════════════════════════════════════════════════════════════════════════════
#
#  PC-GNN 在本 baseline 套件中的定位
#  ─────────────────────────────────────────────────────────────────
#  PC-GNN 與 CARE-GNN 系出同源（程式碼直接改自 CARE-GNN），同樣以 label-aware 相似度
#  處理詐騙者偽裝（heterophily），但把重心從 CARE 的「RL 自適應過濾」轉移到
#  **類別不平衡（imbalance）** 上，提出兩個機制：
#     * Pick（pick_step）：label-aware 之「節點」取樣器，依 degree / label-frequency
#       加權抽樣訓練節點，過取樣少數（詐騙）與高度數節點。取代 CARE 的等比例 under-sampling。
#     * Choose（choose_step_neighs）：label-aware 之「鄰居」過取樣。訓練時對每個正
#       （詐騙）中心節點，在常規 top-p 距離過濾後，**額外**自全域少數類池（train_pos）
#       取 ρ·num_sample 個最相似節點補入鄰居集 → 在鄰居層面再平衡。
#  與 DSGLRGBoost 的對比軸線：PC-GNN 以「重取樣（pick + choose）」對抗不平衡 +
#  以 top-p 過濾對抗偽裝；DSGLRGBoost 則以 signed Laplacian 對抗偽裝、以 Focal/權重對抗
#  不平衡。兩者並列可清楚分離「重取樣 vs 符號邊」兩條技術路線。
#
#  本檔對原始實作的忠實度與必要適配
#  ─────────────────────────────────────────────────────────────────
#  忠實保留：
#    * Pick：pick_step 依 smp_prob = degree / ((sum-len)·y + len) 加權抽樣，size=2·|pos|。
#    * Choose：choose_step_neighs（訓練）對正樣本做 ρ-比例少數類鄰居過取樣；
#              choose_step_test（測試）為純 top-p 過濾（固定門檻 0.5）。
#    * IntraAgg：每關係 [self_feats ⊕ mean(filtered neighbors)] → W_intra(2F→H) → ReLU。
#    * InterAgg：[self_feats ⊕ r1 ⊕ … ⊕ rR] → W_inter(R·H+F→H) → ReLU（無 Att/Weight/Mean
#                /GNN 變體；原碼 inter 參數未使用）。
#    * PCALayer：W(2→H)，scores = (W·z)^T，to_prob 用 sigmoid；損失 L = L_GNN + λ1·L_Simi。
#    * 無 RL 模組（PC-GNN 移除之；門檻固定 0.5）。
#  必要適配（與 CARE-GNN baseline 完全一致的紀律，確保同表可比）：
#    (1) 單關係 R=1（= 同質圖 / 原論文「Relation HOMO/ALL」）。程式泛化支援任意 R。
#    (2) 時序 PIT 鄰接：train→G^(T_train)、val→G^(T_val)、test→G^(T_test)（pit_inductive，
#        零穿越）；或全程 G^(T_test)（transductive，洩漏對照）。重用 NeighborStore。
#    (3) 孤立節點強健化（DGraph 大量孤立節點；原碼於 set.union / itemgetter 崩潰）。
#    (4) 特徵：沿用本管線 z-score 標準化（僅 train 估計），凍結 nn.Embedding；與其餘
#        baseline 同一特徵管線。
#    (5) pick_step 的 degree 取自「訓練階段 PIT 快照」之 NeighborStore（與 CARE 同源鄰接）。
#  忠實度校訂（依 WWW 2021 原始論文重新核對；標註論文 vs 公開倉庫之差異）
#  ─────────────────────────────────────────────────────────────────
#  [校訂 1] Pick 取樣機率 P(v)（Eq.1）。論文為 P(v) ∝ ‖Â(:,v)‖² / LF(C(v))，其中
#           Â = D^{-1/2}AD^{-1/2}（對稱正規化鄰接），‖Â(:,v)‖² 為其第 v 欄之 L2 範數平方
#           （連通度項）。公開倉庫 utils.pick_step 卻以 **raw degree** 取代之，為簡化實作，
#           與論文排序不同。本檔預設 connectivity='paper' 忠實實作 Eq.(1)，並保留
#           connectivity='repo' 以複現倉庫行為（NeighborStore.normalized_col_norm_sq 提供
#           ‖Â(:,v)‖² 之向量化計算，已對 dense 參照驗證至機器精度）。
#  [校訂 2] Choose 之 ρ⁺/ρ⁻ 語義（Eq.3/5/6）。論文：ρ⁻ = 各鄰域 top-50% 距離（分位數）作
#           欠取樣門檻；ρ⁺ = 少數類 top-k 距離，k = 少數類平均鄰域大小之半。公開倉庫以
#           num_sample = ceil(deg·0.5)（top-50% 計數，≈ρ⁻ 分位數）與 num_oversample =
#           int(num_sample·rho)（每節點過取樣計數）操作化之。本檔沿用倉庫之可執行操作化，
#           rho 即過取樣率；此處文件化論文與倉庫之差異，未改動以維持與官方參照之可重現性。
#  [校訂 3] 距離函式輸入（Eq.4）。論文用「每關係、每層」之學習嵌入 h^(ℓ)_{v,r} 經 U^(ℓ)_r
#           投影；公開倉庫（與本檔）對單層模型以共享 label_clf 作用於「原始輸入特徵」
#           （= S^(1)，CARE 式簡化）。論文官方設定即 L=1，h^(0)_{v,r}=x_v，故 1 層下兩者
#           等價——本研究亦採單層，故無需修正。
#  [校訂 4] L_dist 求和域（Eq.7）。論文對全體節點求和；倉庫（與本檔）以 mini-batch 節點
#           近似（標準小批次作法）。
# ════════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


# ──────────────────────────────────────────────────────────────────────────────
# 凍結特徵嵌入（與 care_gnn.build_feature_embedding 等價；本檔自含以利獨立使用）
# ──────────────────────────────────────────────────────────────────────────────

def build_feature_embedding(x: torch.Tensor) -> nn.Embedding:
    n, f = x.shape
    emb = nn.Embedding(n, f)
    emb.weight = nn.Parameter(x.detach().clone(), requires_grad=False)
    return emb


# ──────────────────────────────────────────────────────────────────────────────
# Pick：label-aware 節點取樣器（pick_step）
# ──────────────────────────────────────────────────────────────────────────────

def pick_step(
    idx_train: np.ndarray,
    y_train: np.ndarray,
    train_store,                      # NeighborStore（訓練 PIT 快照）
    size: int,
    rng: random.Random,
    connectivity: str = "paper",      # 'paper' = ‖Â(:,v)‖²（Eq.1）；'repo' = 原碼 raw degree
) -> List[int]:
    """
    Pick：label-balanced 節點取樣器。論文 Eq.(1)：
        P(v) ∝ ‖Â(:,v)‖² / LF(C(v))，  Â = D^{-1/2} A D^{-1/2}
    其中 ‖Â(:,v)‖² 為「對稱正規化鄰接」第 v 欄之 L2 範數平方（連通度項），LF 為類別頻率。
    少數（詐騙）類 LF 小 → 抽樣機率高；連通度高之節點亦較易被選 → 構成 label-balanced 子圖。

    ⚠ 論文 vs 公開倉庫差異（重要）：
      公開倉庫 utils.pick_step 以 **raw degree**（len(adj_list[node])）取代 Eq.(1) 的
      ‖Â(:,v)‖²，屬簡化實作，與論文 Eq.(1) 排序不同。本函式：
        connectivity='paper'（預設）→ 忠實實作 Eq.(1) 的 ‖Â(:,v)‖²；
        connectivity='repo'         → 複現公開倉庫之 raw-degree 行為（供對照 / 重現倉庫結果）。

    lf_train = (Σy − n)·y + n：正樣本 → Σy（正樣本數）、負樣本 → n（全 train 數），即類別頻率。
    強健化：孤立節點連通度 0 → 權重 0；全零權重時退回均勻抽樣（避免 random.choices 崩潰）。
    """
    idx_arr = np.asarray(idx_train, dtype=np.int64)
    idx_list = idx_arr.tolist()
    y = np.asarray(y_train).astype(np.float64)
    n = len(y)
    y_sum = float(y.sum())
    lf_train = (y_sum - n) * y + n                       # 類別頻率：pos→Σy；neg→n

    if connectivity == "paper":
        conn = train_store.normalized_col_norm_sq(idx_arr)   # ‖Â(:,v)‖²（Eq.1）
    elif connectivity == "repo":
        conn = np.array([train_store.degree(int(v)) for v in idx_list], dtype=np.float64)
    else:
        raise ValueError(f"未知 connectivity '{connectivity}'，可用：paper | repo")

    with np.errstate(divide="ignore", invalid="ignore"):
        smp_prob = np.where(lf_train > 0, conn / lf_train, 0.0)
    if not np.isfinite(smp_prob).any() or smp_prob.sum() <= 0:
        weights = None                                   # 全孤立 → 均勻抽樣
    else:
        weights = np.nan_to_num(smp_prob, nan=0.0, posinf=0.0, neginf=0.0).tolist()
    return rng.choices(idx_list, weights=weights, k=size)


# ──────────────────────────────────────────────────────────────────────────────
# Choose：label-aware 鄰居過濾 / 過取樣（choose_step_neighs / choose_step_test）
# ──────────────────────────────────────────────────────────────────────────────

def choose_step_neighs(
    center_scores: torch.Tensor,
    center_labels: torch.Tensor,
    neigh_scores_list: List[torch.Tensor],
    neighs_list: List[np.ndarray],
    minor_scores: torch.Tensor,       # train_pos 之 label-aware 分數 (|pos|, 2)
    minor_list: np.ndarray,           # train_pos 之節點 ID
    sample_list: List[int],
    sample_rate: float,
    device: torch.device,
) -> Tuple[List[set], List[list]]:
    """
    訓練期鄰居選擇（忠實對齊原碼 choose_step_neighs）。
    對每個中心節點：先依 L1 距離做 top-p 過濾；若中心為正樣本（label==1），額外自全域少數
    類池 minor_list 取 ρ·num_sample 個最相似節點補入（label-aware 少數類過取樣）。
    強健化：孤立中心節點（無鄰居）若為正樣本，仍可只由 minor 過取樣構成鄰居集；若為負樣本
    且無鄰居 → 空集合。
    """
    samp_neighs: List[set] = []
    samp_score_diff: List[list] = []
    for idx in range(len(center_scores)):
        neighs_indices = neighs_list[idx]
        deg = len(neighs_indices)
        center_s = center_scores[idx][0]
        num_sample = sample_list[idx]

        if deg == 0:
            selected_neighs: List[int] = []
            selected_score_diff: List[float] = []
        else:
            neigh_s = neigh_scores_list[idx][:, 0].view(-1, 1)
            center_rep = center_s.repeat(neigh_s.size(0), 1)
            score_diff = torch.abs(center_rep - neigh_s).squeeze(dim=1).view(-1)
            sorted_sd, sorted_idx = torch.sort(score_diff, dim=0, descending=False)
            sel = sorted_idx.tolist()
            if deg > num_sample + 1:
                selected_neighs = [int(neighs_indices[n]) for n in sel[:num_sample]]
                selected_score_diff = sorted_sd.tolist()[:num_sample]
            else:
                selected_neighs = [int(v) for v in neighs_indices]
                selected_score_diff = score_diff.tolist()
                if isinstance(selected_score_diff, float):
                    selected_score_diff = [selected_score_diff]

        # 少數類過取樣：僅對正中心節點（label==1）
        if int(center_labels[idx]) == 1 and minor_list is not None and len(minor_list) > 0:
            num_oversample = int(num_sample * sample_rate)
            if num_oversample > 0:
                center_minor = center_s.repeat(minor_scores.size(0), 1)
                sd_minor = torch.abs(center_minor - minor_scores[:, 0].view(-1, 1)).squeeze(dim=1).view(-1)
                sorted_sdm, sorted_mi = torch.sort(sd_minor, dim=0, descending=False)
                mi = sorted_mi.tolist()
                selected_neighs.extend([int(minor_list[n]) for n in mi[:num_oversample]])
                selected_score_diff.extend(sorted_sdm.tolist()[:num_oversample])

        samp_neighs.append(set(selected_neighs))
        samp_score_diff.append(selected_score_diff)
    return samp_neighs, samp_score_diff


def choose_step_test(
    center_scores: torch.Tensor,
    neigh_scores_list: List[torch.Tensor],
    neighs_list: List[np.ndarray],
    sample_list: List[int],
) -> Tuple[List[set], List[list]]:
    """測試期鄰居選擇：純 top-p 距離過濾（固定門檻；無少數類過取樣）。"""
    samp_neighs: List[set] = []
    samp_scores: List[list] = []
    for idx in range(len(center_scores)):
        neighs_indices = neighs_list[idx]
        deg = len(neighs_indices)
        if deg == 0:
            samp_neighs.append(set())
            samp_scores.append([])
            continue
        center_s = center_scores[idx][0]
        neigh_s = neigh_scores_list[idx][:, 0].view(-1, 1)
        center_rep = center_s.repeat(neigh_s.size(0), 1)
        score_diff = torch.abs(center_rep - neigh_s).squeeze(dim=1).view(-1)
        sorted_sd, sorted_idx = torch.sort(score_diff, dim=0, descending=False)
        sel = sorted_idx.tolist()
        num_sample = sample_list[idx]
        if deg > num_sample + 1:
            selected_neighs = [int(neighs_indices[n]) for n in sel[:num_sample]]
            selected_scores = sorted_sd.tolist()[:num_sample]
        else:
            selected_neighs = [int(v) for v in neighs_indices]
            selected_scores = score_diff.tolist()
            if isinstance(selected_scores, float):
                selected_scores = [selected_scores]
        samp_neighs.append(set(selected_neighs))
        samp_scores.append(selected_scores)
    return samp_neighs, samp_scores


# ──────────────────────────────────────────────────────────────────────────────
# Intra-relation 聚合器（每關係：[self ⊕ mean(filtered neighs)] → W → ReLU）
# ──────────────────────────────────────────────────────────────────────────────

class IntraAgg(nn.Module):
    def __init__(self, features: nn.Embedding, feat_dim: int, embed_dim: int,
                 train_pos: np.ndarray, rho: float, device: torch.device):
        super().__init__()
        self.features = features
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.train_pos = train_pos
        self.rho = rho
        self.device = device
        self.weight = nn.Parameter(torch.FloatTensor(2 * feat_dim, embed_dim))
        init.xavier_uniform_(self.weight)

    def forward(self, nodes, batch_labels, to_neighs_list, batch_scores,
                neigh_scores, pos_scores, sample_list, train_flag):
        if train_flag:
            samp_neighs, samp_scores = choose_step_neighs(
                batch_scores, batch_labels, neigh_scores, to_neighs_list,
                pos_scores, self.train_pos, sample_list, self.rho, self.device
            )
        else:
            samp_neighs, samp_scores = choose_step_test(
                batch_scores, neigh_scores, to_neighs_list, sample_list
            )

        n = len(samp_neighs)
        union = set()
        for s in samp_neighs:
            union |= s
        unique_nodes_list = list(union)
        unique_index = {nid: i for i, nid in enumerate(unique_nodes_list)}

        mask = torch.zeros(n, len(unique_nodes_list), device=self.device)
        col_idx, row_idx = [], []
        for i, s in enumerate(samp_neighs):
            for nid in s:
                row_idx.append(i)
                col_idx.append(unique_index[nid])
        if col_idx:
            mask[row_idx, col_idx] = 1.0
        num_neigh = mask.sum(1, keepdim=True).clamp(min=1.0)   # 強健化：零鄰居不除以零
        mask = mask.div(num_neigh)

        if unique_nodes_list:
            ids = torch.as_tensor(unique_nodes_list, dtype=torch.long, device=self.device)
            embed_matrix = self.features(ids)
        else:
            embed_matrix = torch.zeros(0, self.feat_dim, device=self.device)
        agg_feats = mask.mm(embed_matrix)                      # 孤立 → 零鄰居嵌入

        self_feats = self.features(torch.as_tensor(np.asarray(nodes), dtype=torch.long, device=self.device))
        cat_feats = torch.cat((self_feats, agg_feats), dim=1)  # [self ⊕ neigh]
        to_feats = F.relu(cat_feats.mm(self.weight))
        return to_feats, samp_scores


# ──────────────────────────────────────────────────────────────────────────────
# Inter-relation 聚合器（[self ⊕ r1 ⊕ … ⊕ rR] → W → ReLU）
# ──────────────────────────────────────────────────────────────────────────────

class InterAgg(nn.Module):
    def __init__(self, features: nn.Embedding, feat_dim: int, embed_dim: int,
                 train_pos: np.ndarray, adj_stores: Sequence,
                 intra_aggs: Sequence[IntraAgg], inter: str = "GNN",
                 device: torch.device = torch.device("cpu")):
        super().__init__()
        self.features = features
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.train_pos = train_pos
        self.adj_stores = list(adj_stores)
        self.R = len(self.adj_stores)
        self.intra_aggs = nn.ModuleList(intra_aggs)
        self.inter = inter                                     # 保留參數以對齊原碼（未使用）
        self.device = device
        self.dropout = 0.6
        self.thresholds = [0.5] * self.R                       # PC-GNN 門檻固定（無 RL）

        # [self_feats ⊕ R 個 intra 嵌入] → embed_dim
        self.weight = nn.Parameter(torch.FloatTensor(self.embed_dim * self.R + self.feat_dim, self.embed_dim))
        init.xavier_uniform_(self.weight)
        self.label_clf = nn.Linear(feat_dim, 2)                # label-aware 相似度量

        self.weights_log: List = []
        self.thresholds_log: List = [list(self.thresholds)]
        self.relation_score_log: List = []

    def set_adj_stores(self, adj_stores: Sequence):
        assert len(adj_stores) == self.R, "關係數需與初始化時一致"
        self.adj_stores = list(adj_stores)

    def forward(self, nodes: List[int], labels: Optional[torch.Tensor], train_flag: bool = True):
        nodes_arr = np.asarray(nodes, dtype=np.int64)

        to_neighs = []
        for store in self.adj_stores:
            to_neighs.append([store[int(v)] for v in nodes_arr])

        # batch + train_pos 之 unique 節點 → 一次性算 label-aware 分數
        id_pool = [nodes_arr, np.asarray(self.train_pos, dtype=np.int64)]
        for r in range(self.R):
            for arr in to_neighs[r]:
                if len(arr):
                    id_pool.append(arr)
        unique_nodes = np.unique(np.concatenate(id_pool))
        unique_t = torch.as_tensor(unique_nodes, dtype=torch.long, device=self.device)
        batch_scores = self.label_clf(self.features(unique_t))

        center_local = np.searchsorted(unique_nodes, nodes_arr)
        center_scores = batch_scores[torch.as_tensor(center_local, dtype=torch.long, device=self.device)]
        pos_local = np.searchsorted(unique_nodes, np.asarray(self.train_pos, dtype=np.int64))
        pos_scores = batch_scores[torch.as_tensor(pos_local, dtype=torch.long, device=self.device)]

        neigh_lists, neigh_scores = [], []
        for r in range(self.R):
            r_ids, r_sc = [], []
            for arr in to_neighs[r]:
                r_ids.append(arr)
                if len(arr):
                    loc = np.searchsorted(unique_nodes, arr)
                    r_sc.append(batch_scores[torch.as_tensor(loc, dtype=torch.long, device=self.device)].view(-1, 2))
                else:
                    r_sc.append(torch.zeros(0, 2, device=self.device))
            neigh_lists.append(r_ids)
            neigh_scores.append(r_sc)

        sample_nums = [
            [math.ceil(len(neigh_lists[r][i]) * self.thresholds[r]) for i in range(len(nodes_arr))]
            for r in range(self.R)
        ]

        relation_feats = []
        for r in range(self.R):
            feats_r, _ = self.intra_aggs[r].forward(
                nodes_arr, labels, neigh_lists[r], center_scores,
                neigh_scores[r], pos_scores, sample_nums[r], train_flag
            )
            relation_feats.append(feats_r)

        self_feats = self.features(torch.as_tensor(nodes_arr, dtype=torch.long, device=self.device))
        cat_feats = torch.cat([self_feats] + relation_feats, dim=1)   # [self ⊕ r1 ⊕ … ⊕ rR]
        combined = F.relu(cat_feats.mm(self.weight).t())              # (embed_dim, n)
        return combined, center_scores


# ──────────────────────────────────────────────────────────────────────────────
# PC-GNN 單層模型（Pick-Choose-Aggregate Layer）
# ──────────────────────────────────────────────────────────────────────────────

class PCALayer(nn.Module):
    def __init__(self, num_classes: int, inter1: InterAgg, lambda_1: float = 2.0, loss_fn=None):
        super().__init__()
        self.inter1 = inter1
        self.lambda_1 = lambda_1
        self.xent = nn.CrossEntropyLoss() if loss_fn is None else None
        self._loss_fn = loss_fn
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, inter1.embed_dim))
        init.xavier_uniform_(self.weight)
        self.epsilon = 0.1

    def _ce(self, scores, labels):
        if self._loss_fn is not None:
            return self._loss_fn(scores, labels)
        return self.xent(scores, labels.squeeze())

    def forward(self, nodes, labels, train_flag=True):
        embeds, label_scores = self.inter1(nodes, labels, train_flag)
        scores = self.weight.mm(embeds)                 # (num_classes, n)
        return scores.t(), label_scores                 # (n, num_classes)

    @torch.no_grad()
    def to_prob(self, nodes, labels=None, train_flag=False):
        gnn_logits, label_logits = self.forward(nodes, labels, train_flag)
        # 對齊原碼：PC-GNN 用 sigmoid（非 softmax）。取 class-1 分量作為 P(fraud)。
        return torch.sigmoid(gnn_logits), torch.sigmoid(label_logits)

    def loss(self, nodes, labels, train_flag=True):
        gnn_scores, label_scores = self.forward(nodes, labels, train_flag)
        simi_loss = self._ce(label_scores, labels)      # Eq.(7)  L_Simi
        gnn_loss = self._ce(gnn_scores, labels)         # Eq.(10) L_GNN
        return gnn_loss + self.lambda_1 * simi_loss     # Eq.(11) L_PCGNN


# ──────────────────────────────────────────────────────────────────────────────
# 建構工廠
# ──────────────────────────────────────────────────────────────────────────────

def build_pcgnn_model(
    features: nn.Embedding,
    feat_dim: int,
    emb_size: int,
    train_adj_stores: Sequence,
    train_pos: np.ndarray,
    rho: float = 0.5,
    lambda_1: float = 2.0,
    loss_fn=None,
    device: torch.device = torch.device("cpu"),
) -> PCALayer:
    """
    組裝 PC-GNN（PCALayer + InterAgg + R 個 IntraAgg）。
    train_adj_stores：訓練階段各關係之 NeighborStore（list，長度 = R）。
    train_pos       ：訓練集正樣本 ID（供 Choose 之少數類過取樣與 label-aware 分數）。
    """
    R = len(train_adj_stores)
    intra = [IntraAgg(features, feat_dim, emb_size, train_pos, rho, device) for _ in range(R)]
    inter1 = InterAgg(features, feat_dim, emb_size, train_pos, train_adj_stores, intra, device=device)
    return PCALayer(2, inter1, lambda_1=lambda_1, loss_fn=loss_fn).to(device)
