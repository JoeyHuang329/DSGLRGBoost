"""
graph/constants.py
==================
Graph layer 的常數與人工審核註記表。

延續 ingestion 層的規則：任何屬於資料語義或建模選擇的數字，都不得藏在程式碼深處，
必須登記於共用的 REVIEW_REGISTRY 並隨報告輸出。本檔案把 graph layer 新增的六個
決策點註冊進去。

數值常數的來源一律是方法文件 TABLE I (MODEL CONFIGURATION SETTINGS)。
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from data.canonical.constants import REVIEW_REGISTRY, ReviewItem


def _register(item: ReviewItem) -> ReviewItem:
    REVIEW_REGISTRY[item.token] = item
    return item


# --------------------------------------------------------------------------
# TABLE I 的數值常數（graph layer 用到的部分）
# --------------------------------------------------------------------------
COSINE_EPS: float = 1e-8          # 餘弦分母的守護項
TEMPERATURE_TAU: float = 1.0      # tanh(w / tau)
HOMOPHILY_DELTA: float = 1e-5     # 同質覆寫的相等容差
EXPERT_TOL: float = 1e-6          # 判定「這是 expert 邊」的容差 ||w|-1| < tol
TRUE_ZERO_EPS: float = 1e-7       # eps_0：絕對度數的結構性零判準
DEGREE_FLOOR: float = 1.0         # d_floor
CLIP_BOUND: float = 3.0           # theta_clip，正規化後的殘留裁剪（理論上恆不觸發）

#: 方法文件 §IV-A：判別維度剖析的預設取數
DEFAULT_TOP_K: int = 3

#: 度數定義的三種模式，見 §IV-B.5
DEGREE_MODE_ROW = "row"                    # d_v = sum_u |W_vu|，僅出邊（重現初步實驗）
DEGREE_MODE_SYMMETRIZE_W = "symmetrize_w"  # 先 W <- (W + W^T)/2 再取列和（方法文件主張的正確作法）
DEGREE_MODE_SYMMETRIC_D = "symmetric_degree"  # d_v = 1/2 sum_u(|W_vu| + |W_uv|)，不動 W
DEGREE_MODES = (DEGREE_MODE_ROW, DEGREE_MODE_SYMMETRIZE_W, DEGREE_MODE_SYMMETRIC_D)


# --------------------------------------------------------------------------
# 人工審核註記
# --------------------------------------------------------------------------
#: Graph layer 的決策已全部裁決，註記表清空。決策紀錄見 docs/實作債.md 與
#: docs/論文債.md；此處保留機器可讀版本，隨 graph_report.json 輸出。
GRAPH_RESOLVED_DECISIONS: Dict[str, Dict[str, Any]] = {
    "<<REVIEW:GRAPH_DEGREE_MODE>>": {
        "decision": "symmetrize_w",
        "evidence": ("實測性質矩陣：只有 symmetrize_w 讓 Theorem 1、Theorem 2、"
                     "Eq.(14)、unsigned 對照列和歸零四項同時成立。"
                     "row 模式下 DGraph-Fin 的 λ_max = 7.13、Elliptic 為 5.29，"
                     "遠超 Theorem 2 的界 2。"),
        "where": "configs/*.yaml :: laplacian.degree_mode",
    },
    "<<REVIEW:GRAPH_CRITICAL_FEATURES>>": {
        "decision": "只在 DGraph-Fin 啟用 [0,1,2]，其餘資料集停用",
        "evidence": ("特徵匿名化，C 是 domain assumption。前一版把它當全域預設，"
                     "在 Amazon 與 Elliptic 上分別誤觸發 0.62% 與 5.38% 的邊，"
                     "且毫無症狀。"),
        "where": "configs/<dataset>.yaml :: signed_graph.homophilic_override",
    },
    "<<REVIEW:GRAPH_HETERO_THRESHOLDS>>": {
        "decision": "一律 quantile 模式；fixed 模式未給門檻即拋錯",
        "evidence": "(5.7, -0.8) 是 DGraph-Fin 未標準化尺度上的常數，標準化後已失效。",
        "where": "configs/*.yaml :: signed_graph.heterophilic_override.threshold_mode",
    },
    "<<REVIEW:GRAPH_PROFILING_METRIC>>": {
        "decision": "mean_diff 為主，cohen_d 作為穩健性檢查",
        "evidence": ("實測：DGraph-Fin 的 K 由 [6,8,16] 變為 [6,8,2]（第三維不同），"
                     "Elliptic 為同一組但排序不同；下游影響極小 "
                     "(E_tot 660,013 vs 660,228，負邊比例同為 0.2795)。"
                     "兩者都要報告，並說明差異可忽略。"),
        "where": "configs/*.yaml :: signed_graph.heterophilic_override.profiling_metric",
    },
    "<<REVIEW:GRAPH_NONNEGATIVE_FALLBACK>>": {
        "decision": "不需要 —— 特徵標準化已解決退化問題",
        "evidence": ("置中後四個資料集的負邊比例：DGraph-Fin 27.95% / 26.98%、"
                     "Elliptic 17.50%、Amazon 44.67%、YelpChi 44.19%，全部通過退化閘門。"
                     "cos_shift 保留為備援但預設停用。"),
        "where": "configs/*.yaml :: signed_graph.cos_shift.enabled",
    },
    "<<REVIEW:GRAPH_NAN_FILL>>": {
        "decision": "zero（＝標準化後的訓練集平均）",
        "evidence": "順序為 -1 → NaN → 以訓練統計標準化 → 填 0，順序不可調換。",
        "where": "configs/*.yaml :: features.nan_fill",
    },
}


def table_i_defaults() -> Dict[str, Any]:
    """把 TABLE I 中屬於 graph layer 的參數集中回報，供報告交叉比對。"""
    return {
        "cosine_eps": COSINE_EPS,
        "temperature_tau": TEMPERATURE_TAU,
        "homophily_delta": HOMOPHILY_DELTA,
        "true_zero_eps": TRUE_ZERO_EPS,
        "degree_floor": DEGREE_FLOOR,
        "clip_bound": CLIP_BOUND,
        "top_k": DEFAULT_TOP_K,
    }


#: 方法文件 §IV-A / §IV-B 所報告的稽核值，作為 DGraph-Fin 的重現基準
DGRAPHFIN_REFERENCE: Dict[str, Any] = {
    "train_snapshot_edges": 1_958_619,
    "raw_cosine_positive_fraction": 0.7784,
    "raw_cosine_negative_fraction": 0.2216,
    "raw_cosine_mean": 0.4208,
    "homophilic_override_edges": 77_624,
    "homophilic_override_fraction": 0.0396,
    "heterophilic_override_edges": 56_995,
    "heterophilic_override_fraction": 0.0291,
    "final_positive_edges": 1_513_459,
    "final_negative_edges": 445_159,
    "final_zero_edges": 1,
    "expert_intervention_rate": 0.0687,
    "absolute_energy_E_tot": 1_009_691.75,
    "mean_absolute_degree": 0.273,
    "diagonal_mean_over_valid": 0.6572,
    "nnz_after_construction": 5_659_168,
    "nnz_after_compaction": 2_081_907,
    "profiled_node_diagonal": 1.0,
    "profiled_node_strongest_attraction": -0.3829,
    "profiled_node_strongest_repulsion": 0.3071,
    "profiled_node_row_sum": 0.5313,
    "selected_dims_K": (6, 8, 2),
    "V_valid_upper_bound": 1_536_383,
}
