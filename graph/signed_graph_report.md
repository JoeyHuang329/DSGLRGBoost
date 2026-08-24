(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do
  python -m data.run_ingestion --dataset $ds --split-protocol both
  for p in oot random; do
    python -m graph.run_graph_layer --dataset $ds --protocol $p --build-unsigned-control
  done
done
for ds in amazon yelpchi; do
  python -m data.run_ingestion --dataset $ds
  python -m graph.run_graph_layer --dataset $ds --protocol random --build-unsigned-control
done
==========================================================================
  DSGLRGBoost Dataset Ingestion — dgraphfin  [oot]
==========================================================================
[1/9] Adapter 完成：N=3,700,550  E=4,300,999  F=17  relations=['edge_type_1', 'edge_type_2', 'edge_type_3', 'edge_type_4', 'edge_type_5', 'edge_type_6', 'edge_type_7', 'edge_type_8', 'edge_type_9', 'edge_type_10', 'edge_type_11']  temporal=native
[2/9] Schema check：PASS
[3/9] Label audit：supervisable=1,225,601  fraud=15,509  rate=0.012654199857865651
[4/9] Birth time：source=edge_min  range=[1, 821]
      切點由資料導出：T=(warm=44, train=390, val=506, test=821)  目標比例=[0.7, 0.15, 0.15]  實際比例={'train': 0.7008, 'val': 0.15, 'test': 0.1493}
[5/9] Split (oot)：train=759,964(0.011341326694422367)  val=162,639(0.01432620712129317)  test=161,891(0.014614771667356431)
[6/9] Prior：p_train=0.011341  mu=-4.4679
[7/9] Feature：17 -> 17 dims  normalize=standard  nan=31423772
[8/9] Snapshots：train(nnz=1,915,831,kind=pit)  val(nnz=2,857,966,kind=pit)  test(nnz=4,300,999,kind=pit)  per_relation=False
[9/9] Sanity Gate
[       PASS       ] node ID continuous               
[       PASS       ] feature/label/node alignment     
[       PASS       ] all edge endpoints valid         
[       PASS       ] no NaN/Inf                       
[       PASS       ] label mapping verified           
[       PASS       ] class distribution reported      
[       PASS       ] temporal capability declared     
[       PASS       ] split protocol declared          
[       PASS       ] leakage audit passed             
[       PASS       ] sparse representation verified   
[       PASS       ] relation count verified          
[       PASS       ] graph is not accidentally empty  
-------------------------------------------------------
[       PASS       ] allowed_to_train = True

輸出：
  nodes              data/processed/dgraphfin/oot/canonical_nodes.parquet
  edges              data/processed/dgraphfin/oot/canonical_edges.parquet
  features           data/processed/dgraphfin/oot/features.npz
  labels             data/processed/dgraphfin/oot/labels.npy
  splits             data/processed/dgraphfin/oot/splits.npz
  snapshot_train     data/processed/dgraphfin/oot/snapshots/train.npz
  snapshot_val       data/processed/dgraphfin/oot/snapshots/val.npz
  snapshot_test      data/processed/dgraphfin/oot/snapshots/test.npz
  report             data/processed/dgraphfin/oot/ingestion_report.json

耗時 23.60s；verdict = PASS

==========================================================================
  DSGLRGBoost Dataset Ingestion — dgraphfin  [random]
==========================================================================
[1/9] Adapter 完成：N=3,700,550  E=4,300,999  F=17  relations=['edge_type_1', 'edge_type_2', 'edge_type_3', 'edge_type_4', 'edge_type_5', 'edge_type_6', 'edge_type_7', 'edge_type_8', 'edge_type_9', 'edge_type_10', 'edge_type_11']  temporal=native
[2/9] Schema check：PASS
[3/9] Label audit：supervisable=1,225,601  fraud=15,509  rate=0.012654199857865651
[4/9] Birth time：source=edge_min  range=[1, 821]
      [注意] 在具時間語義的資料集上採 random 切分：節點劃分與時間無關，三個 phase 共用完整圖，訓練節點看得到未來拓撲。這是既有 GNN 文獻的通行協定，本框架允許但必須在論文中明確標記為 transductive，且其數字不得與同一資料集的 OOT 數字寫在同一個 claim 之下。
[5/9] Split (random)：train=857,920(0.012653860499813502)  val=183,840(0.01265230635335074)  test=183,841(0.012657677014376553)
[6/9] Prior：p_train=0.012654  mu=-4.3571
[7/9] Feature：17 -> 17 dims  normalize=standard  nan=31423772
[8/9] Snapshots：train(nnz=4,300,999,kind=static_full)  val(nnz=4,300,999,kind=static_full)  test(nnz=4,300,999,kind=static_full)  per_relation=False
[9/9] Sanity Gate
[       PASS       ] node ID continuous               
[       PASS       ] feature/label/node alignment     
[       PASS       ] all edge endpoints valid         
[       PASS       ] no NaN/Inf                       
[       PASS       ] label mapping verified           
[       PASS       ] class distribution reported      
[       PASS       ] temporal capability declared     
[       PASS       ] split protocol declared          
[       PASS       ] leakage audit passed             
[       PASS       ] sparse representation verified   
[       PASS       ] relation count verified          
[       PASS       ] graph is not accidentally empty  
-------------------------------------------------------
[       PASS       ] allowed_to_train = True

輸出：
  nodes              data/processed/dgraphfin/random/canonical_nodes.parquet
  edges              data/processed/dgraphfin/random/canonical_edges.parquet
  features           data/processed/dgraphfin/random/features.npz
  labels             data/processed/dgraphfin/random/labels.npy
  splits             data/processed/dgraphfin/random/splits.npz
  snapshot_train     data/processed/dgraphfin/random/snapshots/train.npz
  snapshot_val       data/processed/dgraphfin/random/snapshots/val.npz
  snapshot_test      data/processed/dgraphfin/random/snapshots/test.npz
  report             data/processed/dgraphfin/random/ingestion_report.json

耗時 23.47s；verdict = PASS

==========================================================================
  Dataset Statistics (可直接作為論文 Table 的來源)
==========================================================================
dataset                N             E     F     temporal               split               verdict
dgraphfin      3,700,550     4,300,999    17       native                 oot                  PASS
dgraphfin      3,700,550     4,300,999    17       native              random                  PASS
==========================================================================
  DSGLRGBoost Graph Layer — dgraphfin  [oot]
==========================================================================
[1/5] Ingestion 產物：N=3,700,550  F=17  V_train=759,964  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[6, 8, 16]  metric=mean_diff  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.003254）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz= 1,915,831  pos=0.7205  neg=0.2795  zero=0  rho_exp=0.0394  E_tot=660,013.32
      val    nnz= 2,857,966  pos=0.7285  neg=0.2715  zero=0  rho_exp=0.0418  E_tot=992,070.50
      test   nnz= 4,300,999  pos=0.7330  neg=0.2670  zero=0  rho_exp=0.0426  E_tot=1,498,121.38
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=660,013.32 vs E_tot=660,013.32  match=True
      nnz 7,284,342 -> 5,781,224  (自環 0)
      有效節點 2,197,432 / 3,700,550  力場外 40.62%
      對角均值 0.2910236716270447  恆等式 match=True
      列和非零列 822,064  1 在核空間中=False
      取消質量 kappa>0.5 的節點 41,718  signed 機制有效=True
      譜界估計 lambda_max=1.9922 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=1.724e-11  match=True
      w/o signs 對照：列和非零列 0  （應為 0）
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/dgraphfin/oot/signed/train.npz
  val          data/graph/dgraphfin/oot/signed/val.npz
  test         data/graph/dgraphfin/oot/signed/test.npz
  operator     data/graph/dgraphfin/oot/operator.npz
  report       data/graph/dgraphfin/oot/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_CRITICAL_FEATURES>>  (dgraphfin)  預設值 = (0, 1, 2)
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 23.30s

==========================================================================
  DSGLRGBoost Graph Layer — dgraphfin  [random]
==========================================================================
[1/5] Ingestion 產物：N=3,700,550  F=17  V_train=857,920  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[10, 6, 8]  metric=mean_diff  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.003235）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz= 4,300,999  pos=0.7302  neg=0.2698  zero=0  rho_exp=0.0427  E_tot=1,494,008.13
      val    nnz= 4,300,999  pos=0.7302  neg=0.2698  zero=0  rho_exp=0.0427  E_tot=1,494,008.13
      test   nnz= 4,300,999  pos=0.7302  neg=0.2698  zero=0  rho_exp=0.0427  E_tot=1,494,008.13
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=1,494,008.13 vs E_tot=1,494,008.13  match=True
      nnz 11,695,070 -> 11,695,070  (自環 0)
      有效節點 3,700,550 / 3,700,550  力場外 0.00%
      對角均值 0.3764948844909668  恆等式 match=True
      列和非零列 1,583,043  1 在核空間中=False
      取消質量 kappa>0.5 的節點 160,225  signed 機制有效=True
      譜界估計 lambda_max=1.9662 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=1.398e-10  match=True
      w/o signs 對照：列和非零列 0  （應為 0）
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/dgraphfin/random/signed/train.npz
  val          data/graph/dgraphfin/random/signed/val.npz
  test         data/graph/dgraphfin/random/signed/test.npz
  operator     data/graph/dgraphfin/random/operator.npz
  report       data/graph/dgraphfin/random/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_CRITICAL_FEATURES>>  (dgraphfin)  預設值 = (0, 1, 2)
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 30.68s

==========================================================================
  DSGLRGBoost Dataset Ingestion — elliptic  [oot]
==========================================================================
[1/9] Adapter 完成：N=203,769  E=234,355  F=182  relations=['txs_txs']  temporal=native
[2/9] Schema check：PASS
[3/9] Label audit：supervisable=46,564  fraud=4,545  rate=0.09760759384932566
[4/9] Birth time：source=edge_min  range=[1, 49]
      [注意] 三個 phase 的詐騙率相差 4.34 倍 (0.0273 ~ 0.1182)。這可能是真實的 regime change，也可能是切點落在資料生成過程的斷點上。兩者的區別必須由領域證據判定，不能由指標判定。
      [注意] 實際比例與目標最大偏離 3.03%：時間步的離散性使切分無法更貼近目標，該資料集的時間解析度可能不足以支撐這組比例。
      切點由資料導出：T=(warm=1, train=37, val=43, test=49)  目標比例=[0.7, 0.15, 0.15]  實際比例={'train': 0.7046, 'val': 0.1757, 'test': 0.1197}
[5/9] Split (oot)：train=31,294(0.11823352719371126)  val=7,806(0.08749679733538304)  test=5,317(0.02727101749106639)
[6/9] Prior：p_train=0.118234  mu=-2.0093
[7/9] Feature：182 -> 182 dims  normalize=standard  nan=16405
[8/9] Snapshots：train(nnz=174,856,kind=pit)  val(nnz=206,646,kind=pit)  test(nnz=234,355,kind=pit)  per_relation=False
[9/9] Sanity Gate
[       PASS       ] node ID continuous               
[       PASS       ] feature/label/node alignment     
[       PASS       ] all edge endpoints valid         
[       PASS       ] no NaN/Inf                       
[       PASS       ] label mapping verified           
[       PASS       ] class distribution reported      
[       PASS       ] temporal capability declared     
[       PASS       ] split protocol declared          
[       PASS       ] leakage audit passed             
[       PASS       ] sparse representation verified   
[       PASS       ] relation count verified          
[       PASS       ] graph is not accidentally empty  
-------------------------------------------------------
[       PASS       ] allowed_to_train = True

輸出：
  nodes              data/processed/elliptic/oot/canonical_nodes.parquet
  edges              data/processed/elliptic/oot/canonical_edges.parquet
  features           data/processed/elliptic/oot/features.npz
  labels             data/processed/elliptic/oot/labels.npy
  splits             data/processed/elliptic/oot/splits.npz
  snapshot_train     data/processed/elliptic/oot/snapshots/train.npz
  snapshot_val       data/processed/elliptic/oot/snapshots/val.npz
  snapshot_test      data/processed/elliptic/oot/snapshots/test.npz
  report             data/processed/elliptic/oot/ingestion_report.json

耗時 21.64s；verdict = PASS

==========================================================================
  DSGLRGBoost Dataset Ingestion — elliptic  [random]
==========================================================================
[1/9] Adapter 完成：N=203,769  E=234,355  F=182  relations=['txs_txs']  temporal=native
[2/9] Schema check：PASS
[3/9] Label audit：supervisable=46,564  fraud=4,545  rate=0.09760759384932566
[4/9] Birth time：source=edge_min  range=[1, 49]
      [注意] 在具時間語義的資料集上採 random 切分：節點劃分與時間無關，三個 phase 共用完整圖，訓練節點看得到未來拓撲。這是既有 GNN 文獻的通行協定，本框架允許但必須在論文中明確標記為 transductive，且其數字不得與同一資料集的 OOT 數字寫在同一個 claim 之下。
[5/9] Split (random)：train=32,595(0.09762233471391318)  val=6,985(0.09763779527559055)  test=6,984(0.0975085910652921)
[6/9] Prior：p_train=0.097622  mu=-2.2239
[7/9] Feature：182 -> 182 dims  normalize=standard  nan=16405
[8/9] Snapshots：train(nnz=234,355,kind=static_full)  val(nnz=234,355,kind=static_full)  test(nnz=234,355,kind=static_full)  per_relation=False
[9/9] Sanity Gate
[       PASS       ] node ID continuous               
[       PASS       ] feature/label/node alignment     
[       PASS       ] all edge endpoints valid         
[       PASS       ] no NaN/Inf                       
[       PASS       ] label mapping verified           
[       PASS       ] class distribution reported      
[       PASS       ] temporal capability declared     
[       PASS       ] split protocol declared          
[       PASS       ] leakage audit passed             
[       PASS       ] sparse representation verified   
[       PASS       ] relation count verified          
[       PASS       ] graph is not accidentally empty  
-------------------------------------------------------
[       PASS       ] allowed_to_train = True

輸出：
  nodes              data/processed/elliptic/random/canonical_nodes.parquet
  edges              data/processed/elliptic/random/canonical_edges.parquet
  features           data/processed/elliptic/random/features.npz
  labels             data/processed/elliptic/random/labels.npy
  splits             data/processed/elliptic/random/splits.npz
  snapshot_train     data/processed/elliptic/random/snapshots/train.npz
  snapshot_val       data/processed/elliptic/random/snapshots/val.npz
  snapshot_test      data/processed/elliptic/random/snapshots/test.npz
  report             data/processed/elliptic/random/ingestion_report.json

耗時 21.12s；verdict = PASS

==========================================================================
  Dataset Statistics (可直接作為論文 Table 的來源)
==========================================================================
dataset                N             E     F     temporal               split               verdict
elliptic         203,769       234,355   182       native                 oot                  PASS
elliptic         203,769       234,355   182       native              random                  PASS
==========================================================================
  DSGLRGBoost Graph Layer — elliptic  [oot]
==========================================================================
[1/5] Ingestion 產物：N=203,769  F=182  V_train=31,294  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[52, 88, 54]  metric=mean_diff  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.001015）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz=   174,856  pos=0.8250  neg=0.1750  zero=0  rho_exp=0.0000  E_tot=57,596.07
      val    nnz=   206,646  pos=0.8436  neg=0.1564  zero=0  rho_exp=0.0000  E_tot=68,230.64
      test   nnz=   234,355  pos=0.8597  neg=0.1403  zero=0  rho_exp=0.0000  E_tot=78,323.38
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=57,596.07 vs E_tot=57,596.07  match=True
      nnz 553,481 -> 501,183  (自環 0)
      有效節點 151,471 / 203,769  力場外 25.67%
      對角均值 0.3565848171710968  恆等式 match=True
      列和非零列 40,719  1 在核空間中=False
      取消質量 kappa>0.5 的節點 573  signed 機制有效=True
      譜界估計 lambda_max=1.8086 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=9.625e-11  match=True
      w/o signs 對照：列和非零列 0  （應為 0）
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/elliptic/oot/signed/train.npz
  val          data/graph/elliptic/oot/signed/val.npz
  test         data/graph/elliptic/oot/signed/test.npz
  operator     data/graph/elliptic/oot/operator.npz
  report       data/graph/elliptic/oot/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NONNEGATIVE_FALLBACK>>  (amazon / yelpchi / elliptic)  預設值 = quantile_shift
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 2.68s

==========================================================================
  DSGLRGBoost Graph Layer — elliptic  [random]
==========================================================================
[1/5] Ingestion 產物：N=203,769  F=182  V_train=32,595  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[52, 54, 88]  metric=mean_diff  thresholds=quantile
      train  nnz=   234,355  pos=0.8196  neg=0.1804  zero=0  rho_exp=0.0000  E_tot=73,838.83
      val    nnz=   234,355  pos=0.8196  neg=0.1804  zero=0  rho_exp=0.0000  E_tot=73,838.83
      test   nnz=   234,355  pos=0.8196  neg=0.1804  zero=0  rho_exp=0.0000  E_tot=73,838.83
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=73,838.83 vs E_tot=73,838.83  match=True
      nnz 672,479 -> 672,479  (自環 0)
      有效節點 203,769 / 203,769  力場外 0.00%
      對角均值 0.34148457646369934  恆等式 match=True
      列和非零列 55,411  1 在核空間中=False
      取消質量 kappa>0.5 的節點 902  signed 機制有效=True
      譜界估計 lambda_max=1.7275 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=1.610e-10  match=True
      w/o signs 對照：列和非零列 0  （應為 0）
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/elliptic/random/signed/train.npz
  val          data/graph/elliptic/random/signed/val.npz
  test         data/graph/elliptic/random/signed/test.npz
  operator     data/graph/elliptic/random/operator.npz
  report       data/graph/elliptic/random/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NONNEGATIVE_FALLBACK>>  (amazon / yelpchi / elliptic)  預設值 = quantile_shift
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 3.09s

==========================================================================
  DSGLRGBoost Dataset Ingestion — amazon
==========================================================================
[1/9] Adapter 完成：N=11,944  E=18,354,432  F=25  relations=['homo', 'net_upu', 'net_usu', 'net_uvu']  temporal=unavailable
[2/9] Schema check：PASS
[3/9] Label audit：supervisable=11,944  fraud=821  rate=0.06873744139316812
[4/9] Birth time：N/A (static dataset，依 Regulation §15 不得虛構)
[5/9] Split (random)：train=4,777(0.06866234038099225)  val=2,389(0.06864796986186689)  test=4,778(0.06885726245290917)
[6/9] Prior：p_train=0.068662  mu=-2.6074
[7/9] Feature：25 -> 25 dims  normalize=standard  nan=0
[8/9] Snapshots：train(nnz=10,845,414,kind=static_full)  val(nnz=10,845,414,kind=static_full)  test(nnz=10,845,414,kind=static_full)  per_relation=True
[9/9] Sanity Gate
[       PASS       ] node ID continuous               
[       PASS       ] feature/label/node alignment     
[       PASS       ] all edge endpoints valid         
[       PASS       ] no NaN/Inf                       
[       PASS       ] label mapping verified           
[       PASS       ] class distribution reported      
[       PASS       ] temporal capability declared     
[       PASS       ] split protocol declared          
[       PASS       ] leakage audit passed             
[       PASS       ] sparse representation verified   
[       PASS       ] relation count verified          
[       PASS       ] graph is not accidentally empty  
-------------------------------------------------------
[       PASS       ] allowed_to_train = True

輸出：
  nodes              data/processed/amazon/random/canonical_nodes.parquet
  edges              data/processed/amazon/random/canonical_edges.parquet
  features           data/processed/amazon/random/features.npz
  labels             data/processed/amazon/random/labels.npy
  splits             data/processed/amazon/random/splits.npz
  snapshot_train     data/processed/amazon/random/snapshots/train.npz
  snapshot_val       data/processed/amazon/random/snapshots/val.npz
  snapshot_test      data/processed/amazon/random/snapshots/test.npz
  report             data/processed/amazon/random/ingestion_report.json

耗時 33.10s；verdict = PASS

==========================================================================
  DSGLRGBoost Graph Layer — amazon  [random]
==========================================================================
[1/5] Ingestion 產物：N=11,944  F=25  V_train=4,777  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[19, 18, 15]  metric=mean_diff  thresholds=quantile
      train  nnz=10,845,414  pos=0.5533  neg=0.4467  zero=0  rho_exp=0.0000  E_tot=3,467,490.50
      val    nnz=10,845,414  pos=0.5533  neg=0.4467  zero=0  rho_exp=0.0000  E_tot=3,467,490.50
      test   nnz=10,845,414  pos=0.5533  neg=0.4467  zero=0  rho_exp=0.0000  E_tot=3,467,490.50
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=3,467,490.51 vs E_tot=3,467,490.50  match=True
      nnz 10,857,358 -> 10,857,358  (自環 0)
      有效節點 11,944 / 11,944  力場外 0.00%
      對角均值 0.9999056458473206  恆等式 match=True
      列和非零列 11,944  1 在核空間中=False
      取消質量 kappa>0.5 的節點 11,941  signed 機制有效=True
      譜界估計 lambda_max=1.1802 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=6.385e-10  match=True
      w/o signs 對照：列和非零列 0  （應為 0）
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/amazon/random/signed/train.npz
  val          data/graph/amazon/random/signed/val.npz
  test         data/graph/amazon/random/signed/test.npz
  operator     data/graph/amazon/random/operator.npz
  report       data/graph/amazon/random/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NONNEGATIVE_FALLBACK>>  (amazon / yelpchi / elliptic)  預設值 = quantile_shift
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 13.00s

==========================================================================
  DSGLRGBoost Dataset Ingestion — yelpchi
==========================================================================
[1/9] Adapter 完成：N=45,954  E=15,745,306  F=32  relations=['homo', 'net_rur', 'net_rtr', 'net_rsr']  temporal=unavailable
[2/9] Schema check：PASS
[3/9] Label audit：supervisable=45,954  fraud=6,677  rate=0.14529747138442792
[4/9] Birth time：N/A (static dataset，依 Regulation §15 不得虛構)
[5/9] Split (random)：train=18,382(0.1453051898596453)  val=9,190(0.14526659412404788)  test=18,382(0.1453051898596453)
[6/9] Prior：p_train=0.145305  mu=-1.7719
[7/9] Feature：32 -> 32 dims  normalize=standard  nan=0
[8/9] Snapshots：train(nnz=7,693,958,kind=static_full)  val(nnz=7,693,958,kind=static_full)  test(nnz=7,693,958,kind=static_full)  per_relation=True
[9/9] Sanity Gate
[       PASS       ] node ID continuous               
[       PASS       ] feature/label/node alignment     
[       PASS       ] all edge endpoints valid         
[       PASS       ] no NaN/Inf                       
[       PASS       ] label mapping verified           
[       PASS       ] class distribution reported      
[       PASS       ] temporal capability declared     
[       PASS       ] split protocol declared          
[       PASS       ] leakage audit passed             
[       PASS       ] sparse representation verified   
[       PASS       ] relation count verified          
[       PASS       ] graph is not accidentally empty  
-------------------------------------------------------
[       PASS       ] allowed_to_train = True

輸出：
  nodes              data/processed/yelpchi/random/canonical_nodes.parquet
  edges              data/processed/yelpchi/random/canonical_edges.parquet
  features           data/processed/yelpchi/random/features.npz
  labels             data/processed/yelpchi/random/labels.npy
  splits             data/processed/yelpchi/random/splits.npz
  snapshot_train     data/processed/yelpchi/random/snapshots/train.npz
  snapshot_val       data/processed/yelpchi/random/snapshots/val.npz
  snapshot_test      data/processed/yelpchi/random/snapshots/test.npz
  report             data/processed/yelpchi/random/ingestion_report.json

耗時 27.73s；verdict = PASS

==========================================================================
  DSGLRGBoost Graph Layer — yelpchi  [random]
==========================================================================
[1/5] Ingestion 產物：N=45,954  F=32  V_train=18,382  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[5, 22, 21]  metric=mean_diff  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.01049）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz= 7,693,958  pos=0.5581  neg=0.4419  zero=0  rho_exp=0.0000  E_tot=1,625,758.79
      val    nnz= 7,693,958  pos=0.5581  neg=0.4419  zero=0  rho_exp=0.0000  E_tot=1,625,758.79
      test   nnz= 7,693,958  pos=0.5581  neg=0.4419  zero=0  rho_exp=0.0000  E_tot=1,625,758.79
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=1,625,758.79 vs E_tot=1,625,758.79  match=True
      nnz 7,739,912 -> 7,739,899  (自環 0)
      有效節點 45,941 / 45,954  力場外 0.03%
      對角均值 0.9985604882240295  恆等式 match=True
      列和非零列 42,906  1 在核空間中=False
      取消質量 kappa>0.5 的節點 40,982  signed 機制有效=True
      譜界估計 lambda_max=1.7459 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=6.039e-10  match=True
      w/o signs 對照：列和非零列 0  （應為 0）
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/yelpchi/random/signed/train.npz
  val          data/graph/yelpchi/random/signed/val.npz
  test         data/graph/yelpchi/random/signed/test.npz
  operator     data/graph/yelpchi/random/operator.npz
  report       data/graph/yelpchi/random/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NONNEGATIVE_FALLBACK>>  (amazon / yelpchi / elliptic)  預設值 = quantile_shift
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 9.55s

========

### 2.3 條件性：`profiling_metric` 的一次性確認（`實作債.md` B2）

標準化之後 `mean_diff` 與 `cohen_d` 應該趨於一致（標準化本身就把尺度除掉了）。
跑一次 `--profiling-metric cohen_d`，比對選出的 K：

- 相同 → 論文中一句話帶過，這項債務消滅
- 不同 → 兩者都報告，並說明採用哪一個及理由

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m graph.run_graph_layer --dataset dgraphfin --protocol oot --profiling-metric mean_diff
==========================================================================
  DSGLRGBoost Graph Layer — dgraphfin  [oot]
==========================================================================
[1/5] Ingestion 產物：N=3,700,550  F=17  V_train=759,964  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[6, 8, 16]  metric=mean_diff  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.003254）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz= 1,915,831  pos=0.7205  neg=0.2795  zero=0  rho_exp=0.0394  E_tot=660,013.32
      val    nnz= 2,857,966  pos=0.7285  neg=0.2715  zero=0  rho_exp=0.0418  E_tot=992,070.50
      test   nnz= 4,300,999  pos=0.7330  neg=0.2670  zero=0  rho_exp=0.0426  E_tot=1,498,121.38
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=660,013.32 vs E_tot=660,013.32  match=True
      nnz 7,284,342 -> 5,781,224  (自環 0)
      有效節點 2,197,432 / 3,700,550  力場外 40.62%
      對角均值 0.2910236716270447  恆等式 match=True
      列和非零列 822,064  1 在核空間中=False
      取消質量 kappa>0.5 的節點 41,718  signed 機制有效=True
      譜界估計 lambda_max=1.9922 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=1.724e-11  match=True
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/dgraphfin/oot/signed/train.npz
  val          data/graph/dgraphfin/oot/signed/val.npz
  test         data/graph/dgraphfin/oot/signed/test.npz
  operator     data/graph/dgraphfin/oot/operator.npz
  report       data/graph/dgraphfin/oot/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_CRITICAL_FEATURES>>  (dgraphfin)  預設值 = (0, 1, 2)
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 14.54s

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m graph.run_graph_layer --dataset dgraphfin --protocol oot --profiling-metric cohen_d
==========================================================================
  DSGLRGBoost Graph Layer — dgraphfin  [oot]
==========================================================================
[1/5] Ingestion 產物：N=3,700,550  F=17  V_train=759,964  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[6, 8, 2]  metric=cohen_d  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.003254）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz= 1,915,831  pos=0.7205  neg=0.2795  zero=0  rho_exp=0.0396  E_tot=660,228.28
      val    nnz= 2,857,966  pos=0.7285  neg=0.2715  zero=0  rho_exp=0.0419  E_tot=992,385.50
      test   nnz= 4,300,999  pos=0.7330  neg=0.2670  zero=0  rho_exp=0.0427  E_tot=1,498,571.75
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=660,228.28 vs E_tot=660,228.28  match=True
      nnz 7,284,342 -> 5,781,224  (自環 0)
      有效節點 2,197,432 / 3,700,550  力場外 40.62%
      對角均值 0.2911129891872406  恆等式 match=True
      列和非零列 822,064  1 在核空間中=False
      取消質量 kappa>0.5 的節點 41,779  signed 機制有效=True
      譜界估計 lambda_max=1.9920 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=1.737e-11  match=True
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/dgraphfin/oot/signed/train.npz
  val          data/graph/dgraphfin/oot/signed/val.npz
  test         data/graph/dgraphfin/oot/signed/test.npz
  operator     data/graph/dgraphfin/oot/operator.npz
  report       data/graph/dgraphfin/oot/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_CRITICAL_FEATURES>>  (dgraphfin)  預設值 = (0, 1, 2)
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 14.73s

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m graph.run_graph_layer --dataset dgraphfin --protocol oot
==========================================================================
  DSGLRGBoost Graph Layer — dgraphfin  [oot]
==========================================================================
[1/5] Ingestion 產物：N=3,700,550  F=17  V_train=759,964  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[6, 8, 16]  metric=mean_diff  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.003254）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz= 1,915,831  pos=0.7205  neg=0.2795  zero=0  rho_exp=0.0394  E_tot=660,013.32
      val    nnz= 2,857,966  pos=0.7285  neg=0.2715  zero=0  rho_exp=0.0418  E_tot=992,070.50
      test   nnz= 4,300,999  pos=0.7330  neg=0.2670  zero=0  rho_exp=0.0426  E_tot=1,498,121.38
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=660,013.32 vs E_tot=660,013.32  match=True
      nnz 7,284,342 -> 5,781,224  (自環 0)
      有效節點 2,197,432 / 3,700,550  力場外 40.62%
      對角均值 0.2910236716270447  恆等式 match=True
      列和非零列 822,064  1 在核空間中=False
      取消質量 kappa>0.5 的節點 41,718  signed 機制有效=True
      譜界估計 lambda_max=1.9922 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=1.724e-11  match=True
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/dgraphfin/oot/signed/train.npz
  val          data/graph/dgraphfin/oot/signed/val.npz
  test         data/graph/dgraphfin/oot/signed/test.npz
  operator     data/graph/dgraphfin/oot/operator.npz
  report       data/graph/dgraphfin/oot/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_CRITICAL_FEATURES>>  (dgraphfin)  預設值 = (0, 1, 2)
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 14.65s

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m graph.run_graph_layer --dataset elliptic  --protocol oot --profiling-metric mean_diff
==========================================================================
  DSGLRGBoost Graph Layer — elliptic  [oot]
==========================================================================
[1/5] Ingestion 產物：N=203,769  F=182  V_train=31,294  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[52, 88, 54]  metric=mean_diff  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.001015）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz=   174,856  pos=0.8250  neg=0.1750  zero=0  rho_exp=0.0000  E_tot=57,596.07
      val    nnz=   206,646  pos=0.8436  neg=0.1564  zero=0  rho_exp=0.0000  E_tot=68,230.64
      test   nnz=   234,355  pos=0.8597  neg=0.1403  zero=0  rho_exp=0.0000  E_tot=78,323.38
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=57,596.07 vs E_tot=57,596.07  match=True
      nnz 553,481 -> 501,183  (自環 0)
      有效節點 151,471 / 203,769  力場外 25.67%
      對角均值 0.3565848171710968  恆等式 match=True
      列和非零列 40,719  1 在核空間中=False
      取消質量 kappa>0.5 的節點 573  signed 機制有效=True
      譜界估計 lambda_max=1.8086 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=9.625e-11  match=True
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/elliptic/oot/signed/train.npz
  val          data/graph/elliptic/oot/signed/val.npz
  test         data/graph/elliptic/oot/signed/test.npz
  operator     data/graph/elliptic/oot/operator.npz
  report       data/graph/elliptic/oot/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NONNEGATIVE_FALLBACK>>  (amazon / yelpchi / elliptic)  預設值 = quantile_shift
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 2.29s

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m graph.run_graph_layer --dataset elliptic  --protocol oot --profiling-metric cohen_d
==========================================================================
  DSGLRGBoost Graph Layer — elliptic  [oot]
==========================================================================
[1/5] Ingestion 產物：N=203,769  F=182  V_train=31,294  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[52, 54, 88]  metric=cohen_d  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.001015）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz=   174,856  pos=0.8250  neg=0.1750  zero=0  rho_exp=0.0000  E_tot=57,596.07
      val    nnz=   206,646  pos=0.8436  neg=0.1564  zero=0  rho_exp=0.0000  E_tot=68,230.64
      test   nnz=   234,355  pos=0.8597  neg=0.1403  zero=0  rho_exp=0.0000  E_tot=78,323.38
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=57,596.07 vs E_tot=57,596.07  match=True
      nnz 553,481 -> 501,183  (自環 0)
      有效節點 151,471 / 203,769  力場外 25.67%
      對角均值 0.3565848171710968  恆等式 match=True
      列和非零列 40,719  1 在核空間中=False
      取消質量 kappa>0.5 的節點 573  signed 機制有效=True
      譜界估計 lambda_max=1.8086 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=9.625e-11  match=True
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/elliptic/oot/signed/train.npz
  val          data/graph/elliptic/oot/signed/val.npz
  test         data/graph/elliptic/oot/signed/test.npz
  operator     data/graph/elliptic/oot/operator.npz
  report       data/graph/elliptic/oot/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NONNEGATIVE_FALLBACK>>  (amazon / yelpchi / elliptic)  預設值 = quantile_shift
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 2.27s

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m graph.run_graph_layer --dataset elliptic  --protocol oot
==========================================================================
  DSGLRGBoost Graph Layer — elliptic  [oot]
==========================================================================
[1/5] Ingestion 產物：N=203,769  F=182  V_train=31,294  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[52, 88, 54]  metric=mean_diff  thresholds=quantile
      [警告] 訓練集上的特徵均值明顯偏離 0（最大 |mean| = 0.001015）。未置中的特徵會使餘弦系統性偏正，負邊比例將由特徵的平移量而非資料的異質性決定。建議在 ingestion 以 features.normalize=standard 置中。
      train  nnz=   174,856  pos=0.8250  neg=0.1750  zero=0  rho_exp=0.0000  E_tot=57,596.07
      val    nnz=   206,646  pos=0.8436  neg=0.1564  zero=0  rho_exp=0.0000  E_tot=68,230.64
      test   nnz=   234,355  pos=0.8597  neg=0.1403  zero=0  rho_exp=0.0000  E_tot=78,323.38
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=57,596.07 vs E_tot=57,596.07  match=True
      nnz 553,481 -> 501,183  (自環 0)
      有效節點 151,471 / 203,769  力場外 25.67%
      對角均值 0.3565848171710968  恆等式 match=True
      列和非零列 40,719  1 在核空間中=False
      取消質量 kappa>0.5 的節點 573  signed 機制有效=True
      譜界估計 lambda_max=1.8086 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=9.625e-11  match=True
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/elliptic/oot/signed/train.npz
  val          data/graph/elliptic/oot/signed/val.npz
  test         data/graph/elliptic/oot/signed/test.npz
  operator     data/graph/elliptic/oot/operator.npz
  report       data/graph/elliptic/oot/graph_report.json

需要人工確認的決策：
  - <<REVIEW:GRAPH_DEGREE_MODE>>  (all)  預設值 = row
  - <<REVIEW:GRAPH_HETERO_THRESHOLDS>>  (all)  預設值 = (5.7, -0.8)
  - <<REVIEW:GRAPH_PROFILING_METRIC>>  (all)  預設值 = mean_diff
  - <<REVIEW:GRAPH_NONNEGATIVE_FALLBACK>>  (amazon / yelpchi / elliptic)  預設值 = quantile_shift
  - <<REVIEW:GRAPH_NAN_FILL>>  (all)  預設值 = zero

耗時 2.32s