# 檔案位置：./models/care_gnn.py
#
# ════════════════════════════════════════════════════════════════════════════════
#  CARE-GNN baseline — 在本研究的 OOT/PIT 時序紀律下忠實重現
#  Paper : Dou et al., "Enhancing GNN-based Fraud Detectors against Camouflaged
#          Fraudsters", CIKM 2020.   Source: https://github.com/YingtongDou/CARE-GNN
# ════════════════════════════════════════════════════════════════════════════════
#
#  為何 CARE-GNN 是 DSGLRGBoost 最關鍵的對照組
#  ─────────────────────────────────────────────────────────────────
#  CARE-GNN 與本研究主方法處理「同一個問題」——詐騙者偽裝造成的異質性
#  （camouflage / heterophily）——但機制截然不同：
#     * CARE-GNN：以 label-aware 相似度「過濾」不相似（偽裝）鄰居（top-p + RL）。
#     * DSGLRGBoost：以 cosine 符號邊「保留但反號」不相似鄰居（signed Laplacian）。
#  兩者在同一軸線上正面對決，故 CARE-GNN 是檢驗本方法的最佳 GNN baseline。
#
#  本檔對原始實作的忠實度與必要適配
#  ─────────────────────────────────────────────────────────────────
#  忠實保留：label-aware 相似度量（單層 MLP 標籤預測器 + L1 距離）、自適應 top-p
#            鄰居過濾、RL 門檻更新（Bernoulli 多臂拉霸，Eq.5/6）、四種 inter-relation
#            聚合器（Att / Weight / Mean / GNN-threshold）、Eq.(11) 之 L_CARE 損失、
#            mini-batch + 等比例 under-sampling 訓練協議。
#  必要適配：
#    (1) 單關係 (R=1)。DGraph-Fin 在本管線中為同質圖（與主方法 DSGLRGBoost 完全同一張
#        圖），對應原論文「Relation ALL」之單關係 baseline 設定；程式仍泛化支援任意 R，
#        未來可直接餵入 edge_type 衍生之多關係鄰接。原碼硬編碼 3 關係的 /4.0 已修正為
#        /(R+1)。
#    (2) 時序 PIT 鄰接。鄰居取樣之圖快照來自 TemporalGraphDataModule 的 PIT 切片：
#        訓練於 G^(T_train)、驗證於 G^(T_val)、測試於 G^(T_test)（pit_inductive，零穿越），
#        與 GCN/GraphSAGE baseline 及主方法位元級一致。
#    (3) 孤立節點強健化。原碼假設 Yelp/Amazon 稠密圖、每節點皆有鄰居；DGraph-Fin 有大量
#        孤立 / 低度數節點。本檔對「零鄰居」節點以零鄰居嵌入處理（其資訊仍經 center_h 自環
#        式注入），避免原碼 itemgetter / 空集合 union 崩潰。
#    (4) RL 終止條件。原始公開倉庫 RLModule 內 `# TODO: add terminal condition` 從未實作
#        論文 Eq.(7) 之終止判定（stop_flag 恆為 True，RL 全程運行）。本檔「預設」忠實複現
#        倉庫行為，並提供 rl_terminal=True 選項實作 Eq.(7)（近十輪獎勵和 ≤2 即凍結門檻），
#        供需要論文嚴格規格者使用。
#    (5) 特徵預處理。沿用本管線之 z-score 標準化（僅由 train 節點估計，防洩漏），與
#        GCN/GraphSAGE baseline 完全相同的特徵管線 → 所有 baseline 立足點一致。
#        （原碼對其手工特徵做 row-normalize；對 17 維匿名稠密特徵不適用且會破壞可比性。）
# ════════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


# ──────────────────────────────────────────────────────────────────────────────
# 凍結特徵嵌入：把標準化後的節點特徵包成 nn.Embedding（requires_grad=False）
#   對齊原 CARE-GNN：features = nn.Embedding(N, F)，weight 為原始特徵且不更新。
# ──────────────────────────────────────────────────────────────────────────────

def build_feature_embedding(x: torch.Tensor) -> nn.Embedding:
    """x: (N, F) 標準化特徵張量 → 凍結 nn.Embedding。"""
    n, f = x.shape
    emb = nn.Embedding(n, f)
    emb.weight = nn.Parameter(x.detach().clone(), requires_grad=False)
    return emb


# ──────────────────────────────────────────────────────────────────────────────
# label-aware 相似度過濾（Eq. 2/3 + Section 3.3.1 top-p 取樣）
# ──────────────────────────────────────────────────────────────────────────────

def filter_neighs_ada_threshold(
    center_scores: torch.Tensor,
    neigh_scores_list: List[torch.Tensor],
    neighs_list: List[np.ndarray],
    sample_list: List[int],
) -> Tuple[List[set], List[list]]:
    """
    依 label-aware 距離以自適應門檻過濾鄰居（忠實對齊原碼 filter_neighs_ada_threshold）。
      center_scores     : (n, 2) 批次節點 label-aware 分數
      neigh_scores_list : list[(deg_i, 2)] 每個批次節點之鄰居分數
      neighs_list       : list[np.ndarray]  每個批次節點之鄰居 ID
      sample_list       : list[int]         每個批次節點保留之鄰居數 = ceil(deg·threshold)
    回傳 (samp_neighs, samp_scores)：保留鄰居 ID 集合、保留鄰居之 L1 距離（供 RL 距離統計）。
    對「零鄰居」節點回傳空集合與空距離（強健化，原碼未處理）。
    """
    samp_neighs: List[set] = []
    samp_scores: List[list] = []
    for idx in range(len(center_scores)):
        neighs_indices = neighs_list[idx]
        deg = len(neighs_indices)

        # 強健化：孤立節點（無鄰居）→ 空集合
        if deg == 0:
            samp_neighs.append(set())
            samp_scores.append([])
            continue

        center_s = center_scores[idx][0]                     # 取 class-0 分量（與原碼一致）
        neigh_s = neigh_scores_list[idx][:, 0].view(-1, 1)
        center_rep = center_s.repeat(neigh_s.size(0), 1)

        # Eq.(2)：中心節點與鄰居之 L1 距離；升冪排序（距離小=最相似）
        score_diff = torch.abs(center_rep - neigh_s).squeeze(dim=1)
        score_diff = score_diff.view(-1)                     # 確保 1-D（deg==1 時亦然）
        sorted_scores, sorted_indices = torch.sort(score_diff, dim=0, descending=False)
        selected_indices = sorted_indices.tolist()
        num_sample = sample_list[idx]

        # top-p 取樣（Section 3.3.1）：保留前 num_sample 個最相似鄰居
        if deg > num_sample + 1:
            selected_neighs = [int(neighs_indices[n]) for n in selected_indices[:num_sample]]
            selected_scores = sorted_scores.tolist()[:num_sample]
        else:
            selected_neighs = [int(v) for v in neighs_indices]
            selected_scores = score_diff.tolist()
            if isinstance(selected_scores, float):
                selected_scores = [selected_scores]

        samp_neighs.append(set(selected_neighs))
        samp_scores.append(selected_scores)
    return samp_neighs, samp_scores


# ──────────────────────────────────────────────────────────────────────────────
# RL 模組（Bernoulli 多臂拉霸；Eq. 5/6/7）
# ──────────────────────────────────────────────────────────────────────────────

def rl_module(
    relation_dist_log: List[List[float]],
    batch_dist_scores: List[List[list]],
    labels: torch.Tensor,
    thresholds: List[float],
    batch_num: int,
    step_size: float,
    rl_terminal: bool = False,
    reward_history: Optional[List[List[int]]] = None,
) -> Tuple[List[float], List[int], List[float], bool]:
    """
    依「相鄰兩輪正樣本平均鄰居距離」更新各關係之過濾門檻。
      relation_dist_log : 歷史各 batch 之各關係平均距離（呼叫端累積）
      batch_dist_scores : 當前 batch 各關係之 samp_scores（list over relations of list over nodes）
      labels            : 當前 batch 標籤（僅用正樣本計距離）
      thresholds        : 當前各關係門檻
      batch_num         : 一個 epoch 的 batch 數（用於偵測 epoch 邊界）
      step_size         : RL 動作步長 τ
      rl_terminal       : True → 啟用論文 Eq.(7) 終止判定；False → 複現公開倉庫行為（永不終止）
      reward_history    : rl_terminal 時各關係之歷史獎勵（呼叫端持有，用於 Eq.7）
    回傳 (relation_scores, rewards, new_thresholds, rl_active)。
    """
    R = len(thresholds)
    pos_index = (labels == 1).nonzero(as_tuple=False).view(-1).tolist()

    # 當前 batch 各關係之「正樣本平均鄰居距離」（Eq.5 的 batch 級分量）
    relation_scores: List[float] = []
    for r in range(R):
        scores_r = batch_dist_scores[r]
        if len(pos_index) == 0:
            relation_scores.append(0.0)
            continue
        neigh_count = 0
        pos_sum = 0.0
        for i in pos_index:
            s = scores_r[i]
            if isinstance(s, float):
                pos_sum += s
                neigh_count += 1
            else:
                pos_sum += float(sum(s))
                neigh_count += len(s)
        relation_scores.append(pos_sum / max(neigh_count, 1))  # 強健化：避免除以零

    # 僅在 epoch 邊界、且累積滿兩個 epoch 後才更新門檻
    if len(relation_dist_log) % batch_num != 0 or len(relation_dist_log) < 2 * batch_num:
        rewards = [0] * R
        new_thresholds = list(thresholds)
        rl_active = True
    else:
        prev = [sum(s) / batch_num for s in zip(*relation_dist_log[-2 * batch_num:-batch_num])]
        curr = [sum(s) / batch_num for s in zip(*relation_dist_log[-batch_num:])]
        # Eq.(6)：距離下降 → +1（門檻增大、納入更多相似鄰居）；上升 → -1
        rewards = [1 if prev[i] - curr[i] >= 0 else -1 for i in range(R)]
        new_thresholds = [
            thresholds[i] + step_size if rewards[i] == 1 else thresholds[i] - step_size
            for i in range(R)
        ]
        new_thresholds = [min(0.999, max(0.001, t)) for t in new_thresholds]
        rl_active = True

        # 論文 Eq.(7) 終止判定（公開倉庫未實作；本檔以 rl_terminal 選用）
        if rl_terminal and reward_history is not None:
            for i in range(R):
                reward_history[i].append(rewards[i])
            if all(len(reward_history[i]) >= 10 for i in range(R)):
                converged = all(abs(sum(reward_history[i][-10:])) <= 2 for i in range(R))
                if converged:
                    rl_active = False  # 近十輪震盪收斂 → 凍結門檻

    return relation_scores, rewards, new_thresholds, rl_active


# ──────────────────────────────────────────────────────────────────────────────
# Intra-relation 聚合器（Eq. 8）：對「過濾後」鄰居做 mean 聚合
# ──────────────────────────────────────────────────────────────────────────────

class IntraAgg(nn.Module):
    def __init__(self, features: nn.Embedding, feat_dim: int, device: torch.device):
        super().__init__()
        self.features = features
        self.feat_dim = feat_dim
        self.device = device

    def forward(self, nodes, to_neighs_list, batch_scores, neigh_scores, sample_list):
        # 依 label-aware 距離過濾鄰居
        samp_neighs, samp_scores = filter_neighs_ada_threshold(
            batch_scores, neigh_scores, to_neighs_list, sample_list
        )
        n = len(samp_neighs)

        # 收集過濾後鄰居之 unique 節點（可能為空：全批次皆孤立）
        union = set()
        for s in samp_neighs:
            union |= s
        unique_nodes_list = list(union)
        unique_index = {nid: i for i, nid in enumerate(unique_nodes_list)}

        # 建 mean 聚合遮罩 (n, |unique|)；孤立節點對應全零列
        mask = torch.zeros(n, len(unique_nodes_list), device=self.device)
        col_idx, row_idx = [], []
        for i, s in enumerate(samp_neighs):
            for nid in s:
                row_idx.append(i)
                col_idx.append(unique_index[nid])
        if col_idx:
            mask[row_idx, col_idx] = 1.0
        num_neigh = mask.sum(1, keepdim=True).clamp(min=1.0)   # 強健化：零鄰居 → 不除以零
        mask = mask.div(num_neigh)

        if unique_nodes_list:
            ids = torch.as_tensor(unique_nodes_list, dtype=torch.long, device=self.device)
            embed_matrix = self.features(ids)
        else:
            embed_matrix = torch.zeros(0, self.feat_dim, device=self.device)
        to_feats = F.relu(mask.mm(embed_matrix))               # 孤立節點 → 零鄰居嵌入
        return to_feats, samp_scores


# ──────────────────────────────────────────────────────────────────────────────
# Inter-relation 聚合器（Eq. 9 的四種變體；已泛化至任意 R 並修正 /4.0）
# ──────────────────────────────────────────────────────────────────────────────

def mean_inter_agg(R, self_feats, neigh_feats, embed_dim, weight, n, device):
    center_h = torch.mm(self_feats, weight)
    neigh_h = torch.mm(neigh_feats, weight)
    aggregated = torch.zeros(n, embed_dim, device=device)
    for r in range(R):
        aggregated += neigh_h[r * n:(r + 1) * n, :]
    # 修正：原碼硬編碼 /4.0（= 3 關係 + self）；泛化為 /(R+1)
    return F.relu((center_h + aggregated) / float(R + 1))


def weight_inter_agg(R, self_feats, neigh_feats, embed_dim, weight, alpha, n, device):
    center_h = torch.mm(self_feats, weight)
    neigh_h = torch.mm(neigh_feats, weight)
    w = F.softmax(alpha, dim=1)
    aggregated = torch.zeros(n, embed_dim, device=device)
    for r in range(R):
        aggregated += neigh_h[r * n:(r + 1) * n, :] * w[:, r]
    return F.relu(center_h + aggregated)


def att_inter_agg(R, att_layer, self_feats, neigh_feats, embed_dim, weight, a, n, dropout, training, device):
    center_h = torch.mm(self_feats, weight)
    neigh_h = torch.mm(neigh_feats, weight)
    # 注意：原碼此處有 `pdb.set_trace()` 除錯殘留，已移除。
    combined = torch.cat((center_h.repeat(R, 1), neigh_h), dim=1)
    e = att_layer(combined.mm(a))
    attention = torch.cat([e[r * n:(r + 1) * n, :] for r in range(R)], dim=1)
    ori_attention = F.softmax(attention, dim=1)
    attention = F.dropout(ori_attention, dropout, training=training)
    aggregated = torch.zeros(n, embed_dim, device=device)
    for r in range(R):
        aggregated += torch.mul(attention[:, r].unsqueeze(1).repeat(1, embed_dim),
                                neigh_h[r * n:(r + 1) * n, :])
    combined = F.relu(center_h + aggregated)
    att = F.softmax(torch.sum(ori_attention, dim=0), dim=0)
    return combined, att


def threshold_inter_agg(R, self_feats, neigh_feats, embed_dim, weight, threshold, n, device):
    """CARE-GNN 預設聚合器（Eq. 9）：以 RL 學到之門檻 p_r 作為關係聚合權重。"""
    center_h = torch.mm(self_feats, weight)
    neigh_h = torch.mm(neigh_feats, weight)
    aggregated = torch.zeros(n, embed_dim, device=device)
    for r in range(R):
        aggregated += neigh_h[r * n:(r + 1) * n, :] * threshold[r]
    return F.relu(center_h + aggregated)


# ──────────────────────────────────────────────────────────────────────────────
# Inter-relation 聚合主模組（含 label 預測器 + RL 狀態）
# ──────────────────────────────────────────────────────────────────────────────

class InterAgg(nn.Module):
    def __init__(
        self,
        features: nn.Embedding,
        feat_dim: int,
        embed_dim: int,
        adj_stores: Sequence,          # list[NeighborStore]，長度 = R（訓練階段快照）
        intra_aggs: Sequence[IntraAgg],
        inter: str = "GNN",
        step_size: float = 0.02,
        rl_terminal: bool = False,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.features = features
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.adj_stores = list(adj_stores)
        self.R = len(self.adj_stores)
        self.intra_aggs = nn.ModuleList(intra_aggs)
        self.inter = inter
        self.step_size = step_size
        self.rl_terminal = rl_terminal
        self.device = device
        self.dropout = 0.6

        self.RL = True
        self.batch_num = 0
        self.thresholds = [0.5] * self.R

        self.leakyrelu = nn.LeakyReLU(0.2)
        self.weight = nn.Parameter(torch.FloatTensor(feat_dim, embed_dim))
        init.xavier_uniform_(self.weight)
        self.alpha = nn.Parameter(torch.FloatTensor(embed_dim, self.R))
        init.xavier_uniform_(self.alpha)
        self.a = nn.Parameter(torch.FloatTensor(2 * embed_dim, 1))
        init.xavier_uniform_(self.a)

        # label-aware 相似度量：單層 MLP 標籤預測器（直接作用於原始特徵，對應 S^(1)）
        self.label_clf = nn.Linear(feat_dim, 2)

        # RL / 門檻歷史紀錄
        self.relation_dist_log: List[List[float]] = []
        self.thresholds_log: List[List[float]] = [list(self.thresholds)]
        self._reward_history: List[List[int]] = [[] for _ in range(self.R)]

    def set_adj_stores(self, adj_stores: Sequence):
        """切換鄰接快照（pit_inductive 下，train/val/test 各用不同 PIT 快照）。"""
        assert len(adj_stores) == self.R, "關係數需與初始化時一致"
        self.adj_stores = list(adj_stores)

    def forward(self, nodes: List[int], labels: Optional[torch.Tensor], train_flag: bool = True):
        nodes_arr = np.asarray(nodes, dtype=np.int64)

        # 各關係下，每個批次節點之 1-hop 鄰居（NeighborStore 之 CSR 切片）
        to_neighs = []
        for store in self.adj_stores:
            to_neighs.append([store[int(v)] for v in nodes_arr])

        # 批次涉及之 unique 節點（含中心節點本身）→ 一次性計算 label-aware 分數
        id_pool = [nodes_arr]
        for r in range(self.R):
            for arr in to_neighs[r]:
                if len(arr):
                    id_pool.append(arr)
        unique_nodes = np.unique(np.concatenate(id_pool))
        unique_t = torch.as_tensor(unique_nodes, dtype=torch.long, device=self.device)
        batch_features = self.features(unique_t)
        batch_scores = self.label_clf(batch_features)          # (|unique|, 2)

        # searchsorted：節點 ID → batch_scores 之局部索引（unique_nodes 已排序）
        center_local = np.searchsorted(unique_nodes, nodes_arr)
        center_scores = batch_scores[torch.as_tensor(center_local, dtype=torch.long, device=self.device)]

        # 各關係：鄰居 ID list + 鄰居分數 list（變長，per node）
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

        # 每關係每節點之保留鄰居數 = ceil(deg · threshold_r)
        sample_nums = [
            [math.ceil(len(neigh_lists[r][i]) * self.thresholds[r]) for i in range(len(nodes_arr))]
            for r in range(self.R)
        ]

        # Intra-relation 聚合（Eq. 8）
        relation_feats, relation_samp_scores = [], []
        for r in range(self.R):
            feats_r, sc_r = self.intra_aggs[r].forward(
                nodes_arr, neigh_lists[r], center_scores, neigh_scores[r], sample_nums[r]
            )
            relation_feats.append(feats_r)
            relation_samp_scores.append(sc_r)
        neigh_feats = torch.cat(relation_feats, dim=0)         # (R·n, feat_dim)

        self_feats = self.features(torch.as_tensor(nodes_arr, dtype=torch.long, device=self.device))
        n = len(nodes_arr)

        # Inter-relation 聚合（Eq. 9）
        if self.inter == "Att":
            combined, _ = att_inter_agg(self.R, self.leakyrelu, self_feats, neigh_feats,
                                        self.embed_dim, self.weight, self.a, n,
                                        self.dropout, self.training, self.device)
        elif self.inter == "Weight":
            combined = weight_inter_agg(self.R, self_feats, neigh_feats, self.embed_dim,
                                        self.weight, self.alpha, n, self.device)
        elif self.inter == "Mean":
            combined = mean_inter_agg(self.R, self_feats, neigh_feats, self.embed_dim,
                                      self.weight, n, self.device)
        else:  # "GNN"
            combined = threshold_inter_agg(self.R, self_feats, neigh_feats, self.embed_dim,
                                           self.weight, self.thresholds, n, self.device)

        # RL 門檻更新（僅訓練期）。對齊原碼：傳入「不含當前 batch」之歷史距離 log，
        # 由 rl_module 從當前 batch 之 samp_scores 算出 relation_scores，呼叫端事後 append。
        if self.RL and train_flag and labels is not None:
            rel_scores, _, new_thr, rl_active = rl_module(
                self.relation_dist_log, relation_samp_scores, labels, self.thresholds,
                max(self.batch_num, 1), self.step_size,
                rl_terminal=self.rl_terminal, reward_history=self._reward_history,
            )
            self.thresholds = new_thr
            self.RL = rl_active
            self.relation_dist_log.append(rel_scores)          # 事後 append（與原碼一致）
            self.thresholds_log.append(list(self.thresholds))

        return combined, center_scores


# ──────────────────────────────────────────────────────────────────────────────
# CARE-GNN 單層模型（Eq. 10/11）
# ──────────────────────────────────────────────────────────────────────────────

class OneLayerCARE(nn.Module):
    def __init__(self, num_classes: int, inter1: InterAgg, lambda_1: float = 2.0,
                 loss_fn=None):
        super().__init__()
        self.inter1 = inter1
        self.lambda_1 = lambda_1
        self.xent = nn.CrossEntropyLoss() if loss_fn is None else None
        self._loss_fn = loss_fn                                 # 可選：weighted_ce / focal
        self.weight = nn.Parameter(torch.FloatTensor(inter1.embed_dim, num_classes))
        init.xavier_uniform_(self.weight)

    def _ce(self, scores, labels):
        if self._loss_fn is not None:
            return self._loss_fn(scores, labels)
        return self.xent(scores, labels.squeeze())

    def forward(self, nodes, labels, train_flag=True):
        embeds, label_scores = self.inter1(nodes, labels, train_flag)
        gnn_scores = torch.mm(embeds, self.weight)
        return gnn_scores, label_scores

    @torch.no_grad()
    def to_prob(self, nodes, labels=None, train_flag=False):
        gnn_scores, label_scores = self.forward(nodes, labels, train_flag)
        return F.softmax(gnn_scores, dim=1), F.softmax(label_scores, dim=1)

    def loss(self, nodes, labels, train_flag=True):
        gnn_scores, label_scores = self.forward(nodes, labels, train_flag)
        simi_loss = self._ce(label_scores, labels)             # Eq.(4)  L_Simi
        gnn_loss = self._ce(gnn_scores, labels)                # Eq.(10) L_GNN
        return gnn_loss + self.lambda_1 * simi_loss            # Eq.(11) L_CARE


# ──────────────────────────────────────────────────────────────────────────────
# GraphSAGE-simple（CARE 倉庫所附之 baseline；同 mini-batch + under-sampling régime）
#   忠實移植 williamleif/graphsage-simple，並強健化孤立節點。
# ──────────────────────────────────────────────────────────────────────────────

class MeanAggregator(nn.Module):
    def __init__(self, features: nn.Embedding, device: torch.device, gcn: bool = False):
        super().__init__()
        self.features = features
        self.device = device
        self.gcn = gcn

    def forward(self, nodes, to_neighs, num_sample: Optional[int] = 10):
        import random as _rd
        if num_sample is not None:
            samp_neighs = [
                set(_rd.sample(list(tn), num_sample)) if len(tn) >= num_sample else set(int(x) for x in tn)
                for tn in to_neighs
            ]
        else:
            samp_neighs = [set(int(x) for x in tn) for tn in to_neighs]
        if self.gcn:
            samp_neighs = [s | {int(nodes[i])} for i, s in enumerate(samp_neighs)]   # 加自環

        union = set()
        for s in samp_neighs:
            union |= s
        unique_nodes_list = list(union)
        unique_index = {nid: i for i, nid in enumerate(unique_nodes_list)}

        mask = torch.zeros(len(samp_neighs), len(unique_nodes_list), device=self.device)
        col_idx = [unique_index[nid] for s in samp_neighs for nid in s]
        row_idx = [i for i in range(len(samp_neighs)) for _ in range(len(samp_neighs[i]))]
        if col_idx:
            mask[row_idx, col_idx] = 1.0
        num_neigh = mask.sum(1, keepdim=True).clamp(min=1.0)
        mask = mask.div(num_neigh)
        if unique_nodes_list:
            ids = torch.as_tensor(unique_nodes_list, dtype=torch.long, device=self.device)
            embed_matrix = self.features(ids)
        else:
            embed_matrix = torch.zeros(0, self.features.embedding_dim, device=self.device)
        return mask.mm(embed_matrix)


class Encoder(nn.Module):
    def __init__(self, features, feat_dim, embed_dim, adj_store, aggregator,
                 num_sample=10, gcn=False, device=torch.device("cpu")):
        super().__init__()
        self.features = features
        self.feat_dim = feat_dim
        self.embed_dim = embed_dim
        self.adj_store = adj_store
        self.aggregator = aggregator
        self.num_sample = num_sample
        self.gcn = gcn
        self.device = device
        self.weight = nn.Parameter(
            torch.FloatTensor(embed_dim, feat_dim if gcn else 2 * feat_dim)
        )
        init.xavier_uniform_(self.weight)

    def set_adj_store(self, adj_store):
        self.adj_store = adj_store

    def forward(self, nodes):
        nodes_arr = np.asarray(nodes, dtype=np.int64)
        neigh_feats = self.aggregator.forward(
            nodes_arr, [self.adj_store[int(v)] for v in nodes_arr], self.num_sample
        )
        index = torch.as_tensor(nodes_arr, dtype=torch.long, device=self.device)
        if not self.gcn:
            self_feats = self.features(index)
            combined = torch.cat((self_feats, neigh_feats), dim=1)
        else:
            combined = neigh_feats
        return F.relu(self.weight.mm(combined.t()))


class GraphSageSimple(nn.Module):
    """CARE 倉庫所附之 vanilla GraphSAGE baseline（gcn=True, sampled mean）。"""

    def __init__(self, num_classes: int, enc: Encoder, loss_fn=None):
        super().__init__()
        self.enc = enc
        self.xent = nn.CrossEntropyLoss() if loss_fn is None else None
        self._loss_fn = loss_fn
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, enc.embed_dim))
        init.xavier_uniform_(self.weight)

    def forward(self, nodes):
        embeds = self.enc(nodes)
        return self.weight.mm(embeds).t()

    @torch.no_grad()
    def to_prob(self, nodes):
        return F.softmax(self.forward(nodes), dim=1)

    def loss(self, nodes, labels):
        scores = self.forward(nodes)
        if self._loss_fn is not None:
            return self._loss_fn(scores, labels)
        return self.xent(scores, labels.squeeze())


# ──────────────────────────────────────────────────────────────────────────────
# 建構工廠：依設定組裝 CARE-GNN 或 GraphSAGE-simple
# ──────────────────────────────────────────────────────────────────────────────

def build_care_model(
    model: str,
    features: nn.Embedding,
    feat_dim: int,
    emb_size: int,
    train_adj_stores: Sequence,
    inter: str = "GNN",
    lambda_1: float = 2.0,
    step_size: float = 0.02,
    num_sample: int = 5,
    rl_terminal: bool = False,
    loss_fn=None,
    device: torch.device = torch.device("cpu"),
):
    """
    model='care' → OneLayerCARE（InterAgg + R 個 IntraAgg）
    model='sage' → GraphSageSimple（CARE 倉庫所附 baseline）
    train_adj_stores：訓練階段各關係之 NeighborStore（list，長度 = R）。
    """
    R = len(train_adj_stores)
    if model == "care":
        intra = [IntraAgg(features, feat_dim, device) for _ in range(R)]
        inter1 = InterAgg(features, feat_dim, emb_size, train_adj_stores, intra,
                          inter=inter, step_size=step_size, rl_terminal=rl_terminal, device=device)
        return OneLayerCARE(2, inter1, lambda_1=lambda_1, loss_fn=loss_fn).to(device)
    elif model == "sage":
        assert R == 1, "GraphSAGE-simple 對應單一同質圖（Relation ALL）"
        agg = MeanAggregator(features, device, gcn=True)
        enc = Encoder(features, feat_dim, emb_size, train_adj_stores[0], agg,
                      num_sample=num_sample, gcn=True, device=device)
        return GraphSageSimple(2, enc, loss_fn=loss_fn).to(device)
    raise ValueError(f"未知 model '{model}'，可用：care | sage")
