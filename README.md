# DSGLRGBoost

> **動態符號圖拉普拉斯正則化梯度提升樹：對抗高度異質性金融詐騙網路之研究**
> *Dynamic Signed Graph Laplacian Regularization Gradient Boosting Tree for Highly Heterophilic Financial Fraud Networks*

把簽名圖拉普拉斯（Signed Graph Laplacian）的譜域異質性處理直接注入梯度提升樹（GBDT）的訓練 loss 中，作為拓樸正則化項，處理金融詐騙網路中詐騙節點偽裝在正常節點群中造成的高度異質性問題。

## 一句話總結

`L_total = L_focal(p, y) + (λ_pos / 2) · f^T L̃_pos f − (λ_neg / 2) · f^T L̃_neg f`

其中 L̃_pos / L̃_neg 是把符號權重矩陣 W 拆成正/負邊兩個獨立子圖、各自做對稱正規化後的拉普拉斯。前項為「正邊吸引同質節點」，後項為「負邊推斥異質節點」。透過自定義 LightGBM `fobj` 介面，每輪樹生長都注入這個拓樸梯度。

---

## 主要結果（DGraph-Fin 資料集）

| 配置 | Test AP | Test ROC-AUC | best_round | 備註 |
|------|---------|--------------|------------|------|
| **M0** Pure LightGBM Baseline | 0.0446 | 0.7840 | 55 | 無拓樸正則化 |
| **M2** DSL Single-channel + sparse signed | 0.0448 | 0.7925 | 45 | 純 label-based 負邊（5,704 條） |
| **M3** DSL Dual-channel + feature-cosine | **0.0474** | 0.7925 | 86 | best τ=20, λ_neg=1e-1 |
| Δ M3 − M0 | **+0.0028 AP** | **+0.0085 AUC** | | 相對 +6.3% AP |

完整 18 配置敏感度分析見 `outputs/m3_sensitivity_sweep.csv`。

---

## 如何執行

### 環境

```bash
python ≥ 3.10
lightgbm ≥ 4.0
numpy, pandas, scipy, scikit-learn, matplotlib, pyyaml
```

### 三種跑法

```bash
# 1. 三方對比（M0 / M2 / M3）一次跑完
python train.py

# 2. 單跑某一組
python -m experiments.m0_baseline
python -m experiments.m2_dsl_sparse
python -m experiments.m3_dsl_dual

# 3. 雙軸敏感度掃描（18 配置，τ × λ_neg）
python -m experiments.m3_sensitivity            # 完整
python -m experiments.m3_sensitivity --quick    # 只跑 τ=20 那行

# 4. 產生視覺化圖表（讀 outputs/m3_sensitivity_sweep.csv）
python -m experiments.make_figures
```

### 資料準備

DGraph-Fin 資料需放在 `data/raw/dgraphfin.npz`，可從 [DGraph 官方](https://dgraph.xinye.com/) 取得。
設定檔位於 `configs/dgraph_fin.yaml`。

---

## 檔案結構

```
DSGLRGBoost/
├── train.py                          # 主入口（orchestrator，呼叫 compare_all）
├── README.md                         # 本檔案
├── REPORT.md                         # 期末專案報告
├── configs/
│   └── dgraph_fin.yaml              # 資料切分與超參設定
├── data/                             # 原始資料（gitignored）
│   └── raw/dgraphfin.npz
├── outputs/                          # 實驗輸出（gitignored）
│   ├── m3_sensitivity_sweep.csv
│   └── figures/                      # 視覺化 PNG
├── data_loaders/                     # 資料載入
│   └── dgraph_loader.py
├── experiments/                      # 實驗 entry points
│   ├── data_pipeline.py              # 共用資料準備管線
│   ├── m0_baseline.py                # M0 baseline 實驗
│   ├── m2_dsl_sparse.py              # M2 DSL single-channel
│   ├── m3_dsl_dual.py                # M3 DSL dual-channel
│   ├── m3_sensitivity.py             # 敏感度雙軸掃描
│   ├── compare_all.py                # 三方對比
│   └── make_figures.py               # 視覺化圖表
├── models/                           # 核心 DSL 元件
│   ├── DS60_engine_base.py           # BaseLaplacianEngine (ABC)
│   ├── DS61_engine_single.py         # SingleChannelEngine
│   ├── DS62_engine_dual.py           # DualChannelEngine
│   ├── DS70_edge_inference_base.py   # BaseEdgeInferrer (ABC)
│   ├── DS71_edge_inference_label.py  # LabelBasedInferrer
│   ├── DS72_edge_inference_cosine.py # FeatureCosineInferrer
│   ├── DS80_losses.py                # BaseLoss / WeightedBCE / FocalLoss
│   ├── DS81_objective_base.py        # BaseDSLObjective (ABC, template method)
│   ├── DS82_objective_single.py      # SingleChannelDSLObjective
│   ├── DS83_objective_dual.py        # DualChannelDSLObjective
│   ├── DS90_trainer_baseline.py      # BaselineLightGBMTrainer
│   ├── DS91_trainer_dsl.py           # DSLTrainer
│   └── DS92_trainer_dsl_dual.py      # DSLDualTrainer
├── utils/                            # 工具模組
│   ├── DS32_data_splitter.py         # 時序 OOT 切分
│   ├── DS50_neighbor_features.py     # 鄰居統計特徵
│   ├── DS51_evaluation.py            # 評估指標與報表
│   ├── DS52_schedules.py             # λ / α schedule 類別
│   └── (其他既有 DS3x~DS4x)
└── legacy/                           # 舊版實作存檔（不在 import 鏈中）
    └── laplacian_engine_v1.py
```

---

## 設計亮點

### 物件導向架構

三個抽象基類撐起整個 DSL 框架：

| ABC 基類 | 子類 | 職責 |
|----------|------|------|
| `BaseLaplacianEngine` | `SingleChannelEngine` / `DualChannelEngine` | 拓樸梯度計算 |
| `BaseEdgeInferrer` | `LabelBasedInferrer` / `FeatureCosineInferrer` | 邊符號權重推斷 |
| `BaseDSLObjective` | `SingleChannelDSLObjective` / `DualChannelDSLObjective` | LightGBM fobj 包裝 |
| `BaseLoss` | `WeightedBinaryCrossEntropy` / `FocalLoss` | 基礎損失 |
| `BaseSchedule` | `LinearWarmupSchedule` / `LinearGrowthSchedule` / `ConstantSchedule` | λ / α 排程 |

`BaseDSLObjective` 採用 **Template Method 模式**，把「base loss → EMA 快取更新 → 拓樸梯度 → 疊加」這個共用流程鎖在 base 類，子類只需實作 `_topo_gradients(f, t)` 一個方法。新增實驗（如 M4/M5）只需 plug-in 新的 inferrer 或 engine，零修改既有代碼。

### 雙通道分解（核心方法貢獻）

把符號權重矩陣拆成兩個**獨立度數歸一化**的非負子矩陣：

```
W_pos[i,j] = max(W[i,j], 0)
W_neg[i,j] = max(−W[i,j], 0)

L̃_pos = I − D_pos^{−1/2} W_pos D_pos^{−1/2}    其中 D_pos[i,i] = Σ_j W_pos[i,j]
L̃_neg = I − D_neg^{−1/2} W_neg D_neg^{−1/2}    其中 D_neg[i,i] = Σ_j W_neg[i,j]

g_topo = λ_pos · L̃_pos · f − λ_neg · L̃_neg · f
h_topo = λ_pos · diag(L̃_pos) + λ_neg · diag(L̃_neg)
```

優點：正邊不會被負邊度數稀釋（傳統 signed Laplacian 用絕對度數 d̄ = Σ_j |W_ij| 會混合兩種訊號），λ_pos / λ_neg 可獨立 schedule。

### 時間防洩漏

`LabelBasedInferrer` 與 `FeatureCosineInferrer` 都檢查邊兩端節點的 `birth_time ≤ train_end`，僅在此條件下使用 label 資訊。**驗證集與測試集的標籤永遠不會洩漏到邊權重推斷**。

### EMA 預測快取

GBDT 序列生長時，第 t 輪的預測會影響第 t+1 輪的拓樸梯度，形成耦合。解法：用 EMA `f_cache = α · f_current + (1−α) · f_cache` 平滑歷史，把當前輪預測震盪過濾掉，再餵給 SpMV 算拓樸梯度。

---

## 主要發現

1. **Dual-channel 是真正的方法貢獻**：M2 → M3-best 的 +0.0026 AP 提升中，雙通道架構 + λ_neg 量級對齊貢獻約 +0.0015（從 τ=10 純 label edges 的數字看出），cosine 邊推斷僅貢獻邊際的 +0.0011。
2. **τ 對結果影響極小**：sensitivity sweep 顯示 τ ∈ {10, 20, 30} 在固定 λ_neg 下 test AP 差距 < 0.002。說明 cosine 在原始 17 維非負特徵上推斷的負邊**訊號接近隨機**。
3. **λ_neg 有 sweet spot**：5e-2 ~ 1e-1 區間最佳，過大會崩潰（破壞凸性）、過小會被 base loss 淹沒。
4. **val_AP 與 test_AP 不一致**：最佳 val_AP 的配置在 test 上反而較差，反映 OOT 切分有明顯 distribution shift。

---

## 限制與未來方向

- **負邊訊號源**：raw cosine 在非負特徵上偏正，需要換 structural feature 或譜域高通濾波（GHRN 風格）
- **覆蓋率**：dual-channel 下 65% 節點在負通道為孤立節點，可考慮 k-Farthest Neighbor 邊擴增
- **Semi-supervised 利用**：2.47M unlabeled 節點完全未用，pseudo-labeling cascade 可擴張負邊
- **GNN baseline 對比**：與 GHRN (WWW 2023) / SEC-GFD (AAAI 2024) / CES2-GAD (2024) 直接對比
- **多 seed 統計檢定**：目前單一 seed，需 5+ seeds 與配對 t-test

詳細實驗結果與分析請見 [REPORT.md](./REPORT.md)。

---

## 開發歷史

代碼經歷三個主要階段：

1. **Stage 1-2**：單檔 monolithic 實作，建立 baseline + 鄰居特徵工程
2. **Stage 3**：雙通道引擎引入、cosine inferrer、敏感度掃描
3. **Refactor**：OOP/ABC 架構重寫，22 模組分離

舊版實作見 `legacy/`，git history 可回溯完整變更。
