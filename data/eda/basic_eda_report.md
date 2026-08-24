(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python3 data/eda/basic_eda_amazon.py
==================================================
  Amazon 詐騙偵測資料集 - 初步結構探索分析  
==================================================
預期資料路徑: /mnt/d/Projects/DSGLRGBoost-TANET/data/eda/../Amazon.mat

資料載入成功！開始解析內部欄位...

欄位名稱 (Key): homo
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (11944, 11944)
  - 非零元素數量 (NNZ): 8796784
  - 稀疏度 (Sparsity): 6.1663%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): net_upu
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (11944, 11944)
  - 非零元素數量 (NNZ): 351216
  - 稀疏度 (Sparsity): 0.2462%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): net_usu
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (11944, 11944)
  - 非零元素數量 (NNZ): 7132958
  - 稀疏度 (Sparsity): 5.0000%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): net_uvu
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (11944, 11944)
  - 非零元素數量 (NNZ): 2073474
  - 稀疏度 (Sparsity): 1.4534%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): features
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (11944, 25)
  - 非零元素數量 (NNZ): 174488
  - 稀疏度 (Sparsity): 58.4354%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): label
  - 基礎型態: <class 'numpy.ndarray'>
  - 維度 (Shape): (1, 11944)
  - 資料型別 (Dtype): float64
  - 統計摘要: 最大值 = 1.0000, 最小值 = 0.0000
--------------------------------------------------
初步探索完成。請根據上述的維度與 NNZ 數據，構思您的圖建構策略。


(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python3 data/eda/basic_eda_creditcard.py
==================================================
  信用卡詐騙資料集 - 實際欄位動態探索分析  
==================================================
預期資料路徑: /mnt/d/Projects/DSGLRGBoost-TANET/data/eda/../Kaggle_Credit_Card_Fraud.csv

--- 基礎資料結構 ---
資料維度 (Shape): (10000, 10) (列數, 欄位數)
欄位名稱: ['transaction_id', 'amount', 'transaction_hour', 'merchant_category', 'foreign_transaction', 'location_mismatch', 'device_trust_score', 'velocity_last_24h', 'cardholder_age', 'is_fraud']

--- 統計摘要 (自動選取前 5 個數值特徵與標籤) ---
                       count         mean          std  min       25%       50%      75%       max
transaction_id       10000.0  5000.500000  2886.895680  1.0  2500.750  5000.500  7500.25  10000.00
amount               10000.0   175.949849   175.392827  0.0    50.905   122.095   242.48   1471.04
transaction_hour     10000.0    11.593300     6.922708  0.0     6.000    12.000    18.00     23.00
foreign_transaction  10000.0     0.097800     0.297059  0.0     0.000     0.000     0.00      1.00
location_mismatch    10000.0     0.085700     0.279935  0.0     0.000     0.000     0.00      1.00
is_fraud             10000.0     0.015100     0.121957  0.0     0.000     0.000     0.00      1.00


--- 類別型特徵 (Categorical Features) 觀察 ---
  - 欄位 'merchant_category' 共有 5 種相異類別。
    高頻類別分佈: {'Food': 2093, 'Clothing': 2050, 'Travel': 1990}


--- 標籤類別不平衡分析 (Class Distribution) ---
  - 類別 0 (詐騙=0): 9849 筆資料 (98.4900%)
  - 類別 1 (詐騙=1): 151 筆資料 (1.5100%)

初步探索完成。請思考如何利用這些具備實體意義的特徵（如 merchant_category）來建構圖結構。


(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python3 data/eda/basic_eda_dgraphfin.py
==================================================
  DGraph-Fin 金融詐騙資料集 - 初步結構探索分析  
==================================================
預期資料路徑: /mnt/d/Projects/DSGLRGBoost-TANET/data/eda/../dgraphfin.npz

資料載入成功！檔案內包含的陣列鍵值 (Keys): ['x', 'y', 'edge_index', 'edge_type', 'edge_timestamp', 'train_mask', 'valid_mask', 'test_mask']

--- 欄位名稱 (Key): 'x' ---
  - 維度 (Shape): (3700550, 17)
  - 資料型別 (Dtype): float64
  - 前 3 筆資料:
[[ 0.  5. -1. -1. -1. -1. -1. -1. -1. -1.  0. -1. -1. -1. -1. -1. -1.]
 [-1. -1. -1. -1. -1. -1. -1. -1. -1. -1.  0. -1. -1. -1. -1. -1. -1.]
 [ 0.  5. -1. -1. -1. -1. -1. -1. -1. -1.  0. -1. -1. -1. -1. -1. -1.]]
  -> 研判：這極可能是節點的特徵矩陣 (Features)。
--------------------------------------------------
--- 欄位名稱 (Key): 'y' ---
  - 維度 (Shape): (3700550,)
  - 資料型別 (Dtype): int64
  - 前 3 筆資料: [2 3 2]
  -> 研判：這極可能是節點的標籤 (Labels, 0=正常, 1=詐騙, 等等)。
--------------------------------------------------
--- 欄位名稱 (Key): 'edge_index' ---
  - 維度 (Shape): (4300999, 2)
  - 資料型別 (Dtype): int64
  - 前 3 筆資料:
[[ 476699 2915516]
 [ 347800 1271242]
 [ 154317 2104635]]
  -> 研判：這極可能是邊的連結列表 (Source, Target)。
--------------------------------------------------
--- 欄位名稱 (Key): 'edge_type' ---
  - 維度 (Shape): (4300999,)
  - 資料型別 (Dtype): int64
  - 前 3 筆資料: [10 10 10]
  -> 研判：這極可能是邊的屬性或種類，暗示圖中可能存在多種互動行為。
--------------------------------------------------
--- 欄位名稱 (Key): 'edge_timestamp' ---
  - 維度 (Shape): (4300999,)
  - 資料型別 (Dtype): int64
  - 前 3 筆資料: [254 266 240]
  -> 研判：這極可能就是我們在尋找的時間戳/時間步欄位！這對於動態圖分析至關重要。
--------------------------------------------------
--- 欄位名稱 (Key): 'train_mask' ---
  - 維度 (Shape): (857899,)
  - 資料型別 (Dtype): int64
  - 前 3 筆資料: [2735458 3025736 2659385]
--------------------------------------------------
--- 欄位名稱 (Key): 'valid_mask' ---
  - 維度 (Shape): (183862,)
  - 資料型別 (Dtype): int64
  - 前 3 筆資料: [1809844  875125 2741099]
--------------------------------------------------
--- 欄位名稱 (Key): 'test_mask' ---
  - 維度 (Shape): (183840,)
  - 資料型別 (Dtype): int64
  - 前 3 筆資料: [ 101097 2114589  549711]
--------------------------------------------------
初步探索完成。DGraph-Fin 是一個巨型圖，請根據上述的維度數據評估您的記憶體開銷。


(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python3 data/eda/basic_eda_elliptic.py
==================================================
  Elliptic 比特幣交易資料集 (txs) - 修正版探索  
==================================================
預期資料夾路徑: /mnt/d/Projects/DSGLRGBoost-TANET/data/eda/../Elliptic++ Dataset

--- 載入 節點標籤 (Classes): txs_classes.csv ---
  - 資料維度 (Shape): (203769, 2)
  - 標籤欄位名稱: class
  - 標籤分佈 (Class Distribution):
    類別 '3': 157205 筆
    類別 '2': 42019 筆
    類別 '1': 4545 筆
--------------------------------------------------
--- 載入 圖結構邊界 (Edgelist): txs_edgelist.csv ---
  - 資料維度 (Shape): (234355, 2)
  - 研判: 這是 Source 到 Target 的有向邊。
  - 前 3 筆邊界:
    txId1     txId2
230425980   5530458
232022460 232438397
230460314 230459870
--------------------------------------------------
--- 載入 節點特徵 (Features): txs_features.csv ---
  - 資料維度 (Shape): (203769, 184)
  - 研判: 第 0 欄為 txId，第 1 欄 'Time step' 推測為時間步。
  - 'Time step' 的極值: Min=1, Max=49
--------------------------------------------------


(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python3 data/eda/basic_eda_yelpchi.py
==================================================
  YelpChi 詐騙偵測資料集 - 初步結構探索分析  
==================================================
預期資料路徑: /mnt/d/Projects/DSGLRGBoost-TANET/data/eda/../YelpChi.mat

資料載入成功！開始解析內部欄位...

欄位名稱 (Key): homo
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (45954, 45954)
  - 非零元素數量 (NNZ): 7693958
  - 稀疏度 (Sparsity): 0.364337%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): net_rur
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (45954, 45954)
  - 非零元素數量 (NNZ): 98630
  - 稀疏度 (Sparsity): 0.004670%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): net_rtr
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (45954, 45954)
  - 非零元素數量 (NNZ): 1147232
  - 稀疏度 (Sparsity): 0.054326%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): net_rsr
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (45954, 45954)
  - 非零元素數量 (NNZ): 6805486
  - 稀疏度 (Sparsity): 0.322265%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): features
  - 基礎型態: <class 'scipy.sparse._csc.csc_matrix'>
  - 稀疏矩陣維度: (45954, 32)
  - 非零元素數量 (NNZ): 1469088
  - 稀疏度 (Sparsity): 99.902076%
  - 矩陣儲存格式: csc
--------------------------------------------------
欄位名稱 (Key): label
  - 基礎型態: <class 'numpy.ndarray'>
  - 維度 (Shape): (1, 45954)
  - 資料型別 (Dtype): int64
  - 統計摘要: 最大值 = 1.0000, 最小值 = 0.0000
--------------------------------------------------
初步探索完成。請特別留意 YelpChi 特有的多重關係 (Multi-relation) 矩陣。