"""
canonical/constants.py
======================
DSGLRGBoost Dataset Ingestion Contract 的全域常數、dtype 規範，
以及「需要人工審核」的決策註記表 (REVIEW REGISTRY)。

設計原則
--------
Ingestion 層唯一被允許硬編碼的東西就是「規範」本身；任何屬於資料語義的
假設 (例如 Elliptic 的切分點、DGraph-Fin 的 -1 是否代表缺失) 都不應該
藏在程式碼深處，而必須集中登記於 REVIEW_REGISTRY，並隨 ingestion_report.json
一起輸出，讓審稿人與未來的自己都能一眼看到「哪些數字是人選的」。

程式碼中凡是出現 `review("TOKEN")` 的地方，就是一個待確認的人工決策點。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

# --------------------------------------------------------------------------
# 1. Canonical label 語義 (Ingestion Regulation §7)
# --------------------------------------------------------------------------
LABEL_BENIGN: int = 0        # 良性
LABEL_FRAUD: int = 1         # 詐騙
LABEL_EXCLUDED: int = -1     # background / unsupervised / unknown：留在 topology，不進 supervised loss

# --------------------------------------------------------------------------
# 2. Split 語義 (Ingestion Regulation §10)
# --------------------------------------------------------------------------
SPLIT_MASKED: int = -1       # warm-up、background、或不可監督節點
SPLIT_TRAIN: int = 0
SPLIT_VAL: int = 1
SPLIT_TEST: int = 2
SPLIT_NAMES: Dict[int, str] = {
    SPLIT_MASKED: "masked",
    SPLIT_TRAIN: "train",
    SPLIT_VAL: "val",
    SPLIT_TEST: "test",
}
PHASES: List[str] = ["train", "val", "test"]

# --------------------------------------------------------------------------
# 3. Temporal capability (Ingestion Regulation §8)
# --------------------------------------------------------------------------
TEMPORAL_NATIVE: str = "native"            # Tier A：DGraph-Fin, Elliptic
TEMPORAL_DERIVED: str = "derived"          # Tier B：Credit Card (需人工確認 chronology)
TEMPORAL_UNAVAILABLE: str = "unavailable"  # Tier C：Amazon, YelpChi

# --------------------------------------------------------------------------
# 4. Sparse Representation Standard (Ingestion Regulation §13)
# --------------------------------------------------------------------------
DTYPE_NODE_ID = np.int32
DTYPE_EDGE_ENDPOINT = np.int32
DTYPE_EDGE_TYPE = np.int16
DTYPE_EDGE_TIME = np.int32
DTYPE_EDGE_WEIGHT = np.float32
DTYPE_FEATURE = np.float32
DTYPE_LABEL = np.int8
DTYPE_SPLIT = np.int8
DTYPE_BIRTH = np.int32

# Methodology §III-C：PIT snapshot 建構時所有權重初始化為 1，
# signed weight 由 graph layer 事後 in-place 取代。Ingestion 不得寫入 ±1 以外的權重。
UNIT_EDGE_WEIGHT: float = 1.0

# Methodology Table：boosting / operator 端的數值常數，ingestion 只負責產生
# 其中真正屬於「資料層」的那一個 —— prior center μ (由 training label 推導)。
PROBABILITY_CLIP_EPS: float = 1e-6

# 未出現於任何 incident edge 的節點，其 birth time 的佔位值 (Methodology Eq.2 註)
BIRTH_TIME_PLACEHOLDER_RULE: str = "b(v) := T_warm  (strict inequality in split rule excludes it)"


# --------------------------------------------------------------------------
# 5. Human-review registry
# --------------------------------------------------------------------------
@dataclass
class ReviewItem:
    """一個需要人工確認的資料語義決策。"""
    token: str                 # 於 README 中引用的替換符號
    dataset: str
    question: str              # 需要人回答的問題
    default: Any               # 程式目前採用的預設值 (可被 CLI 覆寫)
    risk: str                  # 若預設值錯誤會造成什麼後果
    where: str                 # 程式碼位置
    resolved: bool = False     # 人工確認後請改為 True (或以 --resolve-review TOKEN 宣告)
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        d = {
            "token": self.token,
            "dataset": self.dataset,
            "question": self.question,
            "default": self.default,
            "risk": self.risk,
            "where": self.where,
            "resolved": self.resolved,
        }
        if self.extra:
            d["extra"] = self.extra
        return d


REVIEW_REGISTRY: Dict[str, ReviewItem] = {}


def _register(item: ReviewItem) -> ReviewItem:
    REVIEW_REGISTRY[item.token] = item
    return item


#: 已由主持人裁決、不再需要人工確認的決策。保留於此作為決策紀錄，
#: 詳細理由與影響見 docs/實作債.md 與 docs/論文債.md。
RESOLVED_DECISIONS: Dict[str, Dict[str, Any]] = {
    "<<REVIEW:DGRAPHFIN_MISSING_SENTINEL>>": {
        "decision": "-1 是缺失值哨兵",
        "implementation": "adapters/dgraphfin.py 預設 missing_sentinel = -1，轉為 NaN",
        "downstream": ("特徵標準化後以 0 填補，0 即訓練集平均值；"
                       "這使餘弦相似度作用在置中後的特徵上，負邊得以自然產生。"),
    },
    "<<REVIEW:DGRAPHFIN_SPLIT_SOURCE>>": {
        "decision": "DGraph 原論文採 random 70/15/15",
        "implementation": "configs/dgraphfin.yaml :: split.random.ratios = [0.70, 0.15, 0.15]",
        "downstream": ("random 與 oot 兩種協定並存，輸出至 processed/<dataset>/<protocol>/，"
                       "random 於 temporal 資料集上為 transductive，報告中明確標記。"),
    },
    "<<REVIEW:DGRAPHFIN_CUT_POINTS>>": {
        "decision": "不沿用任何硬編碼切點，改由資料導出",
        "implementation": "preprocessing/cutpoints.py :: derive_cut_points()",
        "downstream": "比例由 configs 指定（可與他人論文對齊），切點由可監督節點的 birth time 分位數導出。",
    },
    "<<REVIEW:ELLIPTIC_CUT_POINTS>>": {
        "decision": "同上，與 DGraph-Fin 共用同一個機制",
        "implementation": "preprocessing/cutpoints.py",
        "downstream": "市場關閉事件（第 43 步）的位置改由 report.split.label_drift 觀察，而非預先寫死。",
    },
    "<<REVIEW:ELLIPTIC_BIRTH_SOURCE>>": {
        "decision": "統一走 edge_min（Eq.2），節點自帶 Time step 僅作交叉比對",
        "implementation": "configs/elliptic.yaml :: split.oot.birth_time_source",
        "downstream": "見 docs/論文債.md 第 2 節：兩者的差異與孤立節點的處理。",
    },
    "<<REVIEW:ELLIPTIC_EDGE_TIME_RULE>>": {
        "decision": "tau(e) = max(t_u, t_v)，以滿足 OOT 為原則",
        "implementation": "adapters/elliptic.py :: EDGE_TIME_RULE = 'max'",
        "downstream": "見 docs/論文債.md 第 2 節。",
    },
    "<<REVIEW:MULTIRELATION_UNION_VIEW>>": {
        "decision": "保留 homo，與文獻對齊",
        "implementation": "configs/{amazon,yelpchi}.yaml :: graph_construction.relations",
        "downstream": ("union 快照已顯式去重並記錄 multiplicity，"
                       "因此保留 homo 不會使同一條邊被計入兩次。"),
    },
    "<<REVIEW:STATIC_SPLIT_RATIO>>": {
        "decision": "不固定；由 configs/<dataset>.yaml 維護，base.yaml 提供預設",
        "implementation": "common/config.py + configs/",
        "downstream": "baseline 亦讀同一份切分，比較的公平性由設定檔而非程式碼保證。",
    },
    "<<REVIEW:CREDITCARD_CHRONOLOGY>>": {
        "decision": "列順序不代表時間順序",
        "implementation": "整個資料集移至 legacy/",
        "downstream": "見 <<REVIEW:CREDITCARD_EDGE_POLICY>>。",
    },
    "<<REVIEW:CREDITCARD_EDGE_POLICY>>": {
        "decision": "Credit Card 不是圖操作用的資料集，整份移出主線",
        "implementation": "legacy/datasets/creditcard/",
        "downstream": "adapters 註冊表不再包含 creditcard；EMPTY-BY-DESIGN 豁免路徑隨之退場。",
    },
    "<<REVIEW:CREDITCARD_FEATURE_KINDS>>": {
        "decision": "同上，隨資料集一併移出",
        "implementation": "legacy/datasets/creditcard/",
        "downstream": "-",
    },
    "<<REVIEW:PRIOR_RATE_SOURCE>>": {
        "decision": "一律採新切分的 training split 實測值；mu 的算式不變",
        "implementation": "preprocessing/split.py :: compute_prior()",
        "downstream": "0.0134 僅作為初步實驗的歷史紀錄印在報告中，不再作為預設值。",
    },
    "<<REVIEW:FEATURE_NORMALIZATION>>": {
        "decision": "啟用標準化（train-fitted）",
        "implementation": "configs/base.yaml :: features.normalize = standard",
        "downstream": ("這是新的資料處理方式，見 docs/論文債.md 第 1 節："
                       "置中是負邊得以存在的前提。"),
    },
}


def review(token: str, default: Any = None) -> Any:
    """取出某個待審決策目前採用的預設值；已裁決的決策不再存在於註記表中。"""
    item = REVIEW_REGISTRY.get(token)
    return item.default if item is not None else default


def unresolved_reviews(dataset: str | None = None) -> List[Dict[str, Any]]:
    """列出尚未經人工確認的決策 (供 ingestion_report.json 使用)。"""
    out = []
    for item in REVIEW_REGISTRY.values():
        if item.resolved:
            continue
        if dataset is not None and item.dataset not in (dataset, "all") \
                and dataset not in item.dataset:
            continue
        out.append(item.as_dict())
    return out


# --------------------------------------------------------------------------
# 6. Sanity Gate 檢查項目 (Ingestion Regulation §17)
# --------------------------------------------------------------------------
SANITY_GATE_ITEMS: List[str] = [
    "node ID continuous",
    "feature/label/node alignment",
    "all edge endpoints valid",
    "no NaN/Inf",
    "label mapping verified",
    "class distribution reported",
    "temporal capability declared",
    "split protocol declared",
    "leakage audit passed",
    "sparse representation verified",
    "relation count verified",
    "graph is not accidentally empty",
]


# --------------------------------------------------------------------------
# 7. Split protocol（新增：temporal 資料集同時支援 oot 與 random）
# --------------------------------------------------------------------------
PROTOCOL_OOT: str = "oot"
PROTOCOL_RANDOM: str = "random"
PROTOCOLS = (PROTOCOL_OOT, PROTOCOL_RANDOM)

#: snapshot 策略。random 協定在 temporal 資料集上是 transductive 的：
#: 節點劃分與時間無關，因此三個 phase 共用完整圖，未來拓撲對訓練節點可見。
#: 這是既有 GNN 文獻的通行作法，本框架允許但必須顯式標記。
SNAPSHOT_POLICY_PIT: str = "pit"
SNAPSHOT_POLICY_FULL: str = "full"
