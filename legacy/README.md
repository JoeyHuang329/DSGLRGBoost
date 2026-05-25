# legacy/

舊版實作存檔，**不在主程式 import 鏈中**。保留供：

1. 對照論文舊版實驗的程式碼狀態
2. 必要時拿出來跑舊邏輯交叉驗證

## 內容

| 檔案 | 來源 | 取代它的新模組 |
|------|------|----------------|
| `laplacian_engine_v1.py` | `utils/laplacian_engine.py`（孤兒未使用） | `models/DS60~DS62_engine_*.py` |

## 舊版 monolithic train.py

舊的單檔 `train.py`（含 `LaplacianGradientEngine`、`DSLObjectiveLGB`、`DSLObjectiveDualLGB` 等內嵌類別）未複製進 legacy。

要還原請用：

```bash
git log -- train.py                # 找到舊版 commit
git show <commit_hash>:train.py > legacy/train_monolith_v1.py
```

新架構下重現舊結果的對應關係：

| 舊配置 | 新進入點 |
|--------|----------|
| Pure LightGBM Baseline | `python -m experiments.m0_baseline` |
| Stage 3 (sparse signed DSL) | `python -m experiments.m2_dsl_sparse` |
| Stage 3.7 (dual + sim neg DSL) | `python -m experiments.m3_dsl_dual` |
| 全部一次跑完 + 對比表 | `python train.py`（新 orchestrator） |
