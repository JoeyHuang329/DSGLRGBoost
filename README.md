# DSGLRGBoost-TANET

**Dynamic Signed Graph Laplacian Regularization for Gradient Boosting** ——
把有號圖拉普拉斯結構透過**目標函數**（而非 message passing）注入梯度提升樹，
在四個公開詐騙偵測資料集上評估：兩個時序資料集（DGraph-Fin、Elliptic）採
嚴格的時間切分（OOT）＋隨機切分對照，兩個靜態資料集（Amazon、YelpChi）採
隨機切分；全管線附五通道洩漏稽核。

核心組成：有號邊權重（標準化特徵餘弦 + 標籤覆寫）、單／雙通道正規化
Laplacian、七維有號拓撲描述子 Φ、WeightedBCE + 拓撲懲罰的複合目標
（XGBoost custom objective）、λ 暖啟動與延遲 EMA 快取。

## 目前的主要結果（單 seed 定稿 + 多種子驗證中）

- **Φ 描述子是增益主體**：DGraph-Fin OOT test AP 0.02678 → 0.04000
  （+49.4%，bootstrap CI 分離）。
- **Laplacian 懲罰是條件性修正項**：效果由正規化後運算子的對角優勢決定
  （平均絕對度數 d̄ ≥ 1 才安全）；d̄ < 1 時單通道最差 −23.1%（Elliptic OOT），
  **雙通道正規化把損失完全救回**（λ_neg/λ_pos = 1）。
- 權威數字：根目錄 `Ablation.csv`／`Dual_channel.csv`（= `data/phase46/` 的
  training_report），整理與批次判讀見 `實驗數據彙整.md`。

## 目錄結構

```
data/        攝取層：adapters（5 資料集）→ canonical graph → 稽核 → 切分 → PIT 快照
graph/       圖層：有號權重、單/雙通道 Laplacian 運算子、七維描述子
model/       模型層：複合目標、trainer、評估（AP/ROC-AUC/Recall@k + bootstrap CI）
configs/     base.yaml + 各資料集覆寫
scripts/     phase8/：多種子執行與彙總
legacy/      前期 Track B 參考實作（LightGBM + DS6x–DS9x）與歷史文件
data/model*  data/phase45–46, phase8*：訓練報告（JSON，入 git）
```

分層契約與細節：`README_1_ingestion.md`（攝取）→ `README_2.md`（圖層）→
`README_3.md`（描述子）→ `README_4.md`（模型層，現行版）。

## 環境

```
Python 3.10+；套件見 requirements.txt（xgboost≥2.0、lightgbm≥4.1、
numpy/scipy/pandas/scikit-learn/pyarrow/networkx）。全程 CPU，無 GPU 需求。
```

## 資料準備

原始檔放在 `data/`（gitignored；檔案向團隊雲端硬碟索取）：

| 資料集 | 檔案 |
|---|---|
| DGraph-Fin | `data/dgraphfin.npz` |
| Elliptic++ | `data/Elliptic++ Dataset/txs_{features,classes,edgelist}.csv` |
| Amazon | `data/Amazon.mat` |
| YelpChi | `data/YelpChi.mat` |

## 執行

```bash
# 0) 自我測試（不需資料）
python -m data.selftest_ingestion
python -m graph.selftest_graph
python -m model.selftest_model

# 1) 攝取 → 2) 圖層 → 3) 描述子 → 4) 訓練（以 Elliptic OOT 為例）
python -m data.run_ingestion --dataset elliptic --split-protocol both
python -m graph.run_graph_layer --dataset elliptic --protocol oot --build-unsigned-control
python -m graph.run_descriptors --dataset elliptic --protocol oot
python -m model.run_train --dataset elliptic --protocol oot --arm all --seed 42

# 多種子（Phase 8）：單場景流／DGraph-Fin 全自動／彙總
bash scripts/phase8/run_stream.sh elliptic oot
bash scripts/phase8/run_dgf.sh
python scripts/phase8/aggregate.py
```

五個 ablation arm：`vanilla`（純特徵）、`wo_laplacian`（+Φ、λ=0）、
`wo_signs`（無號運算子）、`wo_mu`（懲罰中心 0）、`full`；
雙通道：`--channels dual --lambda-neg-ratio 1`。
輸出一律為 `<out-root>/<dataset>/<protocol>/training_report.json`。

## 文件地圖

| 文件 | 內容 |
|---|---|
| `實驗數據彙整.md` | 全部實驗批次的整理與權威性判定 |
| `論文協作_ver5.md` | 論文素材與可抄英文段（框架定案） |
| `論文段落_實驗設定與消融.md` | §V-A／§V-C 英文稿（經逐數反證） |
| `未來執行計畫_ver5.md` | Phase 5–10 路線圖 |
| `交接文件_TrackB_20260827.md` | 交接總覽：現況、已知債、重現指令 |
| `論文債_ver5.md`／`實作債.md` | 登記在案的寫作債與工程債 |

閱讀注意：
- **方法文件（各處引用的「方法文件 §IV」、Eq.(2)/(14)、Theorem 1/2、
  Corollary 4）不在本 repo**，由黃旭寬持有——接手前先索取，否則
  Φ 與有號權重的數學本體只能從 `graph/descriptors.py`、`configs/base.yaml`
  的 docstring/註解反推。
- README_1–4 是逐版歷史快照（README_4 為現行版）；其中 `docs/` 前綴的
  路徑是舊佈局，實際檔案在根目錄與 `legacy/`；README_2/3 的實驗結論
  已被 `實驗數據彙整.md` 取代。
- 編號對映：`data/phase45`＝計畫 Phase 4.5、`data/phase46`＝Phase 4.6、
  `data/phase8*`＝ver5 Phase 8（多種子）。舊文件（含
  `model/baselines/__init__.py`）說的「Phase 5＝baseline」是 ver4 編號，
  ver5 已改為 Phase 6。

## 團隊

指導老師：陳昭伶。Track A：黃旭寬（XGBoost 重建管線、力場理論、μ 平移）。
Track B：張恩碩（LightGBM 前期實作、雙通道分解、λ_neg 掃描、多種子）。
