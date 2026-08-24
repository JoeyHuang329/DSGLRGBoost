"""
graph/config.py
===============
Graph layer 的設定物件。

方法文件 §IV-B.2 的一句話是本檔案存在的理由：對稱化「是 graph layer 的明確選擇，
必須寫進 config 而非隱式發生」。同理適用於 C、(theta_H, theta_L)、K、
判別維度剖析的度量、以及 NaN 填補策略 —— 這些全部是可被審稿人質問的建模決定，
因此全部具名、全部可由 YAML 覆寫、全部進報告。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

from .constants import (
    CLIP_BOUND,
    COSINE_EPS,
    DEFAULT_TOP_K,
    DEGREE_FLOOR,
    DEGREE_MODE_ROW,
    DEGREE_MODES,
    EXPERT_TOL,
    HOMOPHILY_DELTA,
    TEMPERATURE_TAU,
    TRUE_ZERO_EPS,
)


@dataclass
class SignedWeightConfig:
    """§IV-A：Psi = Scale_tau . Over^- . Over^+ . Cos . Phi 的全部旋鈕。"""

    # ---- Cos ----
    cosine_eps: float = COSINE_EPS
    #: 餘弦位移 w = tanh(kappa (cos - theta_p))，theta_p 取訓練快照上餘弦分佈的
    #: quantile_p 分位數。這是一個**很強的先驗**：啟用時 quantile_p 直接等於
    #: 目標負邊比例。舊版預設 0.5（中位數）會使正負邊恰好各半，
    #: 那是設定造成的，不是資料的性質 —— 因此改為預設停用。
    cos_shift_enabled: bool = False
    cos_shift_quantile_p: float = 0.25
    cos_shift_kappa: float = 2.0
    #: 分位數在訓練快照上估計後凍結，套用於三個 phase
    freeze_quantile_on_train: bool = True
    #: 退化偵測：訓練快照的負邊比例低於此值時，符號機制形同不存在
    min_negative_ratio: float = 0.01
    degeneracy_action: str = "error"               # "error" | "warn"

    # ---- Over^+ 同質覆寫 ----
    #: 預設停用：critical_features 是 domain assumption，沒有跨資料集通用的理由。
    enable_homophilic_override: bool = False
    critical_features: Optional[Tuple[int, ...]] = None
    homophily_delta: float = HOMOPHILY_DELTA

    # ---- Over^- 異質覆寫 ----
    enable_heterophilic_override: bool = True
    top_k: int = DEFAULT_TOP_K
    profiling_metric: str = "mean_diff"            # "mean_diff" | "cohen_d"
    #: 預設 quantile：固定門檻 (5.7, -0.8) 是 DGraph-Fin 未標準化特徵尺度上的常數，
    #: 在其他資料集上、或在標準化之後，都不再有意義。
    hetero_threshold_mode: str = "quantile"        # "fixed" | "quantile"
    hetero_thresholds: Optional[Tuple[float, float]] = None   # (theta_H, theta_L)
    hetero_quantile_p: float = 0.01                # quantile 模式：theta_H = q_{1-p}, theta_L = q_p
    hetero_quantile_pooled: bool = True            # K 個維度共用一組門檻，或各自一組
    bidirectional: bool = True                     # 異質性是對稱關係，必須雙向判定

    # ---- Scale_tau ----
    temperature_tau: float = TEMPERATURE_TAU
    expert_tol: float = EXPERT_TOL

    # ---- 工程 ----
    nan_fill: str = "zero"                         # "zero" | "train_median" | "error"
    chunk_size: int = 1_000_000                    # 邊分塊大小，控制 Phi 的記憶體尖峰

    def validate(self) -> None:
        if self.profiling_metric not in ("mean_diff", "cohen_d"):
            raise ValueError(f"未知的 profiling_metric: {self.profiling_metric}")
        if self.hetero_threshold_mode not in ("fixed", "quantile"):
            raise ValueError(f"未知的 hetero_threshold_mode: {self.hetero_threshold_mode}")
        if self.nan_fill not in ("zero", "train_median", "error"):
            raise ValueError(f"未知的 nan_fill: {self.nan_fill}")
        if self.degeneracy_action not in ("error", "warn"):
            raise ValueError(f"未知的 degeneracy_action: {self.degeneracy_action}")
        if self.hetero_threshold_mode == "fixed" and not self.hetero_thresholds:
            raise ValueError("hetero_threshold_mode='fixed' 必須顯式提供 thresholds；"
                             "沒有任何一組固定門檻可以跨資料集通用。")
        if self.temperature_tau <= 0:
            raise ValueError("temperature_tau 必須為正。")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size 必須為正。")


@dataclass
class LaplacianConfig:
    """§IV-B：W -> L_bar -> L_tilde 的全部旋鈕。"""

    #: 見 <<REVIEW:GRAPH_DEGREE_MODE>>。這是本層影響最大的單一選擇。
    degree_mode: str = "symmetrize_w"
    true_zero_eps: float = TRUE_ZERO_EPS
    degree_floor: float = DEGREE_FLOOR
    #: 正規化後的殘留裁剪。§IV-B.4 證明理論上恆不觸發，因此它是保險絲而非計算的一部分。
    clip_bound: float = CLIP_BOUND
    #: 偽逆產生的顯式零是否剔除（方法文件的 compaction 步驟）
    eliminate_zeros: bool = True
    sort_indices: bool = True
    #: 是否計算 unsigned 對照運算子（w/o signs ablation 用 |W|）
    build_unsigned_control: bool = False
    #: 譜界驗證的冪次迭代輪數；0 表示跳過
    power_iterations: int = 50
    #: Theorem 2 的界被違反時的處置。實測 row 模式在有向圖上會違反，
    #: 而該界正是 lambda_base 得以一次校準的根據，因此預設為硬性失敗。
    spectral_bound_action: str = "error"           # "error" | "warn"

    def validate(self) -> None:
        if self.degree_mode not in DEGREE_MODES:
            raise ValueError(f"degree_mode 必須是 {DEGREE_MODES} 之一，收到 {self.degree_mode}")
        if self.spectral_bound_action not in ("error", "warn"):
            raise ValueError(f"未知的 spectral_bound_action: {self.spectral_bound_action}")
        if self.degree_floor <= 0:
            raise ValueError("degree_floor 必須為正，否則 0 <= s_v <= 1 的保證失效。")


@dataclass
class GraphLayerConfig:
    dataset: str = "dgraphfin"
    #: 切分協定；決定讀寫 <root>/<dataset>/<protocol>/ 的哪一份
    protocol: str = "oot"
    processed_root: str = "data/processed"
    out_root: str = "data/graph"
    phases: Tuple[str, ...] = ("train", "val", "test")
    #: L_tilde 只由哪一個 phase 的快照建立（§IV-C 的刻意不對稱）
    operator_phase: str = "train"
    signed: SignedWeightConfig = field(default_factory=SignedWeightConfig)
    laplacian: LaplacianConfig = field(default_factory=LaplacianConfig)
    seed: int = 42
    strict: bool = False
    #: 合併後的原始設定字典，供報告記錄來源
    raw_config: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        self.signed.validate()
        self.laplacian.validate()
        if self.operator_phase not in self.phases:
            raise ValueError("operator_phase 必須包含於 phases 中。")

    def as_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d.pop("raw_config", None)
        return d

    # ------------------------------------------------------------------
    @classmethod
    def from_experiment_config(cls, cfg: Dict[str, Any], dataset: str) -> "GraphLayerConfig":
        """由 common.config 合併後的設定字典建構。單一設定來源。"""
        from common.config import get_path

        out = cls()
        out.dataset = dataset
        out.processed_root = get_path(cfg, "paths.processed_root", out.processed_root)
        out.out_root = get_path(cfg, "paths.graph_root", out.out_root)

        s_ = out.signed
        s_.cosine_eps = float(get_path(cfg, "signed_graph.cosine_eps", s_.cosine_eps))
        s_.temperature_tau = float(get_path(cfg, "signed_graph.temperature_tau", s_.temperature_tau))
        s_.cos_shift_enabled = bool(get_path(cfg, "signed_graph.cos_shift.enabled", False))
        s_.cos_shift_quantile_p = float(get_path(cfg, "signed_graph.cos_shift.quantile_p", 0.25))
        s_.cos_shift_kappa = float(get_path(cfg, "signed_graph.cos_shift.kappa", 2.0))
        s_.enable_homophilic_override = bool(
            get_path(cfg, "signed_graph.homophilic_override.enabled", False))
        cf = get_path(cfg, "signed_graph.homophilic_override.critical_features")
        s_.critical_features = tuple(int(x) for x in cf) if cf else None
        s_.homophily_delta = float(get_path(cfg, "signed_graph.homophilic_override.delta",
                                            s_.homophily_delta))
        s_.enable_heterophilic_override = bool(
            get_path(cfg, "signed_graph.heterophilic_override.enabled", True))
        s_.top_k = int(get_path(cfg, "signed_graph.heterophilic_override.top_k", s_.top_k))
        s_.profiling_metric = get_path(cfg, "signed_graph.heterophilic_override.profiling_metric",
                                       s_.profiling_metric)
        s_.hetero_threshold_mode = get_path(cfg, "signed_graph.heterophilic_override.threshold_mode",
                                            s_.hetero_threshold_mode)
        th = get_path(cfg, "signed_graph.heterophilic_override.thresholds")
        s_.hetero_thresholds = (float(th[0]), float(th[1])) if th else None
        s_.hetero_quantile_p = float(get_path(cfg, "signed_graph.heterophilic_override.quantile_p",
                                              s_.hetero_quantile_p))
        s_.hetero_quantile_pooled = bool(get_path(cfg, "signed_graph.heterophilic_override.pooled", True))
        s_.bidirectional = bool(get_path(cfg, "signed_graph.heterophilic_override.bidirectional", True))
        s_.nan_fill = get_path(cfg, "features.nan_fill",
                               get_path(cfg, "signed_graph.nan_fill", s_.nan_fill))
        s_.chunk_size = int(get_path(cfg, "signed_graph.chunk_size", s_.chunk_size))
        s_.min_negative_ratio = float(
            get_path(cfg, "signed_graph.degeneracy.min_negative_ratio", s_.min_negative_ratio))
        s_.degeneracy_action = get_path(cfg, "signed_graph.degeneracy.on_violation",
                                        s_.degeneracy_action)

        l_ = out.laplacian
        l_.degree_mode = get_path(cfg, "laplacian.degree_mode", l_.degree_mode)
        l_.true_zero_eps = float(get_path(cfg, "laplacian.true_zero_eps", l_.true_zero_eps))
        l_.degree_floor = float(get_path(cfg, "laplacian.degree_floor", l_.degree_floor))
        l_.clip_bound = float(get_path(cfg, "laplacian.clip_bound", l_.clip_bound))
        l_.eliminate_zeros = bool(get_path(cfg, "laplacian.eliminate_zeros", True))
        l_.sort_indices = bool(get_path(cfg, "laplacian.sort_indices", True))
        l_.power_iterations = int(get_path(cfg, "laplacian.power_iterations", l_.power_iterations))
        l_.spectral_bound_action = get_path(cfg, "laplacian.spectral_bound_action",
                                            l_.spectral_bound_action)
        l_.build_unsigned_control = bool(get_path(cfg, "laplacian.build_unsigned_control", False))

        out.seed = int(get_path(cfg, "split.seed", out.seed))
        out.validate()
        return out
