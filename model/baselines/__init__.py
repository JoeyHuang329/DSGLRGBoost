"""
model/baselines/
================
其他模型的接入點。**本批次尚未實作任何 baseline**，這裡只定義契約，
使日後接入時不需要動訓練層或評估層。

契約
----
每個 baseline 實作一個可呼叫物件：

    fit(X_aug, labels, idx, graph) -> None
    predict_margin(X_aug) -> ndarray(N,)     # logit 尺度

然後以 `register_baseline(name)` 註冊。`model/run_train.py` 之外會有一支
`model/run_baseline.py` 負責走同一條評估路徑。

三條不可妥協的規則
------------------
1. **baseline 直接讀 `data/processed/<ds>/<protocol>/`。** 任何自帶
   preprocessing 的 baseline 都使比較失效 —— 這正是 ingestion 層存在的全部理由。
2. **指標一律用 `model/metrics.py`。** Recall@k% 有兩種讀法且會給出不同數字，
   各自實作就不可比。
3. **門檻在驗證集上選、套用到測試集。** 在測試集上選門檻再回報測試 F1
   是一種安靜的洩漏。

規劃中的 baseline（Phase 5，七個）：

    GCN、GraphSAGE、GAT          低通架構，異質性假設的對照
    CARE-GNN、PC-GNN             詐騙偵測專用（camouflage-aware / imbalance-aware）
    TGAT                         時序注意力；**只在 oot 協定下有意義**
    SLGNN                        signed Laplacian GNN（AAAI 2023）

SLGNN 是最重要的一個：它與本方法共用「有號 Laplacian」這個核心構件，
差別在於它把符號用在**訊息傳遞**上，本方法把符號用在**目標函數**上。
兩者的對照直接回答「符號語義的價值是否必須透過 message passing 才能取得」，
而那正是本篇的工程主張（無需鄰域聚合、CPU 即可）。
"""

from typing import Any, Callable, Dict

BASELINE_REGISTRY: Dict[str, Any] = {}

#: 兩種協定都要跑：random 與既有文獻對齊，oot 是本研究的主張
REQUIRED_PROTOCOLS = ("oot", "random")

#: 只在具 edge timestamp 的協定下有意義的 baseline
TEMPORAL_ONLY_BASELINES = ("tgat",)

#: 與本方法共用有號 Laplacian 構件的 baseline —— 對照時要特別小心
#: 它們的 signed weight 是**觀測到的**還是**推論出來的**：
#: SLGNN 原始設定用於已標註極性的網路，套到金融聯絡網路時
#: 必須沿用本專案 Phase 1 的權重，否則比較的是兩件不同的事。
SIGNED_BASELINES = ("slgnn",)

PLANNED_BASELINES = ("gcn", "graphsage", "gat", "caregnn", "pcgnn", "tgat", "slgnn")


def register_baseline(name: str) -> Callable:
    def deco(cls):
        BASELINE_REGISTRY[name] = cls
        return cls
    return deco


def get_baseline(name: str):
    if name not in BASELINE_REGISTRY:
        raise KeyError(
            f"未註冊的 baseline '{name}'。目前已註冊：{list(BASELINE_REGISTRY)}。"
            f"Phase 5 才會填入：{PLANNED_BASELINES}。")
    return BASELINE_REGISTRY[name]


__all__ = ["BASELINE_REGISTRY", "register_baseline", "get_baseline",
           "REQUIRED_PROTOCOLS", "TEMPORAL_ONLY_BASELINES",
           "SIGNED_BASELINES", "PLANNED_BASELINES"]
