# cd /mnt/d/Projects/DSGLRGBoost-TANET
# conda create --name DSGLRGBoost python=3.11 -y
# conda update -n base -c conda-forge conda
# conda init bash
# source ~/.bashrc
# conda activate DSGLRGBoost
# python --version
# pip install -r requirements.txt

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m data.run_ingestion --dataset dgraphfin --split-protocol both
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

耗時 24.23s；verdict = PASS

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

耗時 23.90s；verdict = PASS

==========================================================================
  Dataset Statistics (可直接作為論文 Table 的來源)
==========================================================================
dataset                N             E     F     temporal               split               verdict
dgraphfin      3,700,550     4,300,999    17       native                 oot                  PASS
dgraphfin      3,700,550     4,300,999    17       native              random                  PASS
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m data.run_ingestion --dataset elliptic  --split-protocol both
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

耗時 22.15s；verdict = PASS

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

耗時 21.78s；verdict = PASS

==========================================================================
  Dataset Statistics (可直接作為論文 Table 的來源)
==========================================================================
dataset                N             E     F     temporal               split               verdict
elliptic         203,769       234,355   182       native                 oot                  PASS
elliptic         203,769       234,355   182       native              random                  PASS
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m data.run_ingestion --dataset amazon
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

耗時 33.62s；verdict = PASS

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m data.run_ingestion --dataset yelpchi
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

耗時 27.49s；verdict = PASS

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m graph.run_graph_layer --dataset $ds --protocol $p --build-unsigned-control
  done
done
for ds in amazon yelpchi; do
  python -m graph.run_graph_layer --dataset $ds --protocol random --build-unsigned-control
done
==========================================================================
  DSGLRGBoost Graph Layer — dgraphfin  [oot]
==========================================================================
[1/5] Ingestion 產物：N=3,700,550  F=17  V_train=759,964  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[6, 8, 16]  metric=mean_diff  thresholds=quantile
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
  operator_unsigned data/graph/dgraphfin/oot/operator_unsigned.npz
  report       data/graph/dgraphfin/oot/graph_report.json

耗時 23.46s

==========================================================================
  DSGLRGBoost Graph Layer — dgraphfin  [random]
==========================================================================
[1/5] Ingestion 產物：N=3,700,550  F=17  V_train=857,920  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[10, 6, 8]  metric=mean_diff  thresholds=quantile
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
  operator_unsigned data/graph/dgraphfin/random/operator_unsigned.npz
  report       data/graph/dgraphfin/random/graph_report.json

耗時 30.34s

==========================================================================
  DSGLRGBoost Graph Layer — elliptic  [oot]
==========================================================================
[1/5] Ingestion 產物：N=203,769  F=182  V_train=31,294  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[52, 88, 54]  metric=mean_diff  thresholds=quantile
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
  operator_unsigned data/graph/elliptic/oot/operator_unsigned.npz
  report       data/graph/elliptic/oot/graph_report.json

耗時 2.60s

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
  operator_unsigned data/graph/elliptic/random/operator_unsigned.npz
  report       data/graph/elliptic/random/graph_report.json

耗時 2.84s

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
  operator_unsigned data/graph/amazon/random/operator_unsigned.npz
  report       data/graph/amazon/random/graph_report.json

耗時 13.41s

==========================================================================
  DSGLRGBoost Graph Layer — yelpchi  [random]
==========================================================================
[1/5] Ingestion 產物：N=45,954  F=32  V_train=18,382  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[5, 22, 21]  metric=mean_diff  thresholds=quantile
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
  operator_unsigned data/graph/yelpchi/random/operator_unsigned.npz
  report       data/graph/yelpchi/random/graph_report.json

耗時 9.46s

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m graph.run_descriptors --dataset $ds --protocol $p
  done
done
for ds in amazon yelpchi; do
  python -m graph.run_descriptors --dataset $ds --protocol random
done
==========================================================================
  DSGLRGBoost Descriptors — dgraphfin  [oot]
==========================================================================
[1/4] 載入：N=3,700,550  F=17  V_train=759,964  snapshot_policy=pit
      train  nnz= 1,915,831  φ7 分母為零 79.74%  非零比例 min=0.0018
      val    nnz= 2,857,966  φ7 分母為零 74.36%  非零比例 min=0.0019
      test   nnz= 4,300,999  φ7 分母為零 67.55%  非零比例 min=0.0020
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：False  （pit 協定下預期為 False）
      (c) φ7 分母為零：train=79.74%  val=74.36%  test=67.55%
[3/4] X_aug = [X ‖ Φ]：17 + 7 = 24 維
      關係型別稽核：各型別負邊比例 0.2783 ~ 0.2922（range=0.0139）
[4/4] 輸出：
      train    data/graph/dgraphfin/oot/descriptors/train.npz
      val      data/graph/dgraphfin/oot/descriptors/val.npz
      test     data/graph/dgraphfin/oot/descriptors/test.npz
      report   data/graph/dgraphfin/oot/descriptor_report.json

耗時 9.88s

==========================================================================
  DSGLRGBoost Descriptors — dgraphfin  [random]
==========================================================================
[1/4] 載入：N=3,700,550  F=17  V_train=857,920  snapshot_policy=full
      train  nnz= 4,300,999  φ7 分母為零 66.52%  非零比例 min=0.0022
      val    nnz= 4,300,999  φ7 分母為零 66.52%  非零比例 min=0.0022
      test   nnz= 4,300,999  φ7 分母為零 66.52%  非零比例 min=0.0022
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=66.52%  val=66.52%  test=66.52%
[3/4] X_aug = [X ‖ Φ]：17 + 7 = 24 維
      關係型別稽核：各型別負邊比例 0.2689 ~ 0.2755（range=0.0067）
[4/4] 輸出：
      train    data/graph/dgraphfin/random/descriptors/train.npz
      val      data/graph/dgraphfin/random/descriptors/val.npz
      test     data/graph/dgraphfin/random/descriptors/test.npz
      report   data/graph/dgraphfin/random/descriptor_report.json

耗時 11.68s

==========================================================================
  DSGLRGBoost Descriptors — elliptic  [oot]
==========================================================================
[1/4] 載入：N=203,769  F=182  V_train=31,294  snapshot_policy=pit
      train  nnz=   174,856  φ7 分母為零 88.90%  非零比例 min=0.0065
      val    nnz=   206,646  φ7 分母為零 88.90%  非零比例 min=0.0065
      test   nnz=   234,355  φ7 分母為零 88.90%  非零比例 min=0.0065
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：False  （pit 協定下預期為 False）
      (c) φ7 分母為零：train=88.90%  val=88.90%  test=88.90%
[3/4] X_aug = [X ‖ Φ]：182 + 7 = 189 維
      關係型別稽核：各型別負邊比例 0.1750 ~ 0.1750（range=0.0000）
[4/4] 輸出：
      train    data/graph/elliptic/oot/descriptors/train.npz
      val      data/graph/elliptic/oot/descriptors/val.npz
      test     data/graph/elliptic/oot/descriptors/test.npz
      report   data/graph/elliptic/oot/descriptor_report.json

耗時 1.61s

==========================================================================
  DSGLRGBoost Descriptors — elliptic  [random]
==========================================================================
[1/4] 載入：N=203,769  F=182  V_train=32,595  snapshot_policy=full
      train  nnz=   234,355  φ7 分母為零 87.66%  非零比例 min=0.0060
      val    nnz=   234,355  φ7 分母為零 87.66%  非零比例 min=0.0060
      test   nnz=   234,355  φ7 分母為零 87.66%  非零比例 min=0.0060
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=87.66%  val=87.66%  test=87.66%
[3/4] X_aug = [X ‖ Φ]：182 + 7 = 189 維
      關係型別稽核：各型別負邊比例 0.1804 ~ 0.1804（range=0.0000）
[4/4] 輸出：
      train    data/graph/elliptic/random/descriptors/train.npz
      val      data/graph/elliptic/random/descriptors/val.npz
      test     data/graph/elliptic/random/descriptors/test.npz
      report   data/graph/elliptic/random/descriptor_report.json

耗時 1.71s

==========================================================================
  DSGLRGBoost Descriptors — amazon  [random]
==========================================================================
[1/4] 載入：N=11,944  F=25  V_train=4,777  snapshot_policy=full
      train  nnz=10,845,414  φ7 分母為零 0.00%  非零比例 min=0.9252
      val    nnz=10,845,414  φ7 分母為零 0.00%  非零比例 min=0.9252
      test   nnz=10,845,414  φ7 分母為零 0.00%  非零比例 min=0.9252
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=0.00%  val=0.00%  test=0.00%
[3/4] X_aug = [X ‖ Φ]：25 + 7 = 32 維
[4/4] 輸出：
      train    data/graph/amazon/random/descriptors/train.npz
      val      data/graph/amazon/random/descriptors/val.npz
      test     data/graph/amazon/random/descriptors/test.npz
      report   data/graph/amazon/random/descriptor_report.json

耗時 14.49s

==========================================================================
  DSGLRGBoost Descriptors — yelpchi  [random]
==========================================================================
[1/4] 載入：N=45,954  F=32  V_train=18,382  snapshot_policy=full
      train  nnz= 7,693,958  φ7 分母為零 0.18%  非零比例 min=0.9505
      val    nnz= 7,693,958  φ7 分母為零 0.18%  非零比例 min=0.9505
      test   nnz= 7,693,958  φ7 分母為零 0.18%  非零比例 min=0.9505
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=0.18%  val=0.18%  test=0.18%
[3/4] X_aug = [X ‖ Φ]：32 + 7 = 39 維
[4/4] 輸出：
      train    data/graph/yelpchi/random/descriptors/train.npz
      val      data/graph/yelpchi/random/descriptors/val.npz
      test     data/graph/yelpchi/random/descriptors/test.npz
      report   data/graph/yelpchi/random/descriptor_report.json

耗時 10.61s

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m model.run_train --dataset $ds --protocol $p --arm all
  done
done
for ds in amazon yelpchi; do
  python -m model.run_train --dataset $ds --protocol random --arm all
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03129  AUC=0.7319
      round   75  λ=0.0500  ρ=0.85  val AP=0.03101  AUC=0.7198
      round  100  λ=0.0500  ρ=0.85  val AP=0.03128  AUC=0.7137
      round  125  λ=0.0500  ρ=0.85  val AP=0.03130  AUC=0.7139
      round  150  λ=0.0500  ρ=0.85  val AP=0.03172  AUC=0.7172
      round  175  λ=0.0500  ρ=0.85  val AP=0.03227  AUC=0.7227
      round  200  λ=0.0500  ρ=0.85  val AP=0.03299  AUC=0.7289
      round  225  λ=0.0500  ρ=0.85  val AP=0.03367  AUC=0.7346
      round  250  λ=0.0500  ρ=0.85  val AP=0.03407  AUC=0.7399
      round  275  λ=0.0500  ρ=0.85  val AP=0.03444  AUC=0.7442
      round  300  λ=0.0500  ρ=0.85  val AP=0.03474  AUC=0.7477
      round  325  λ=0.0500  ρ=0.85  val AP=0.03492  AUC=0.7503
      round  350  λ=0.0500  ρ=0.85  val AP=0.03497  AUC=0.7522
      round  375  λ=0.0500  ρ=0.85  val AP=0.03506  AUC=0.7535
      round  400  λ=0.0500  ρ=0.85  val AP=0.03505  AUC=0.7544
        bootstrap AP 95% CI = [0.0323, 0.0371]
        best_round=366  val AP=0.03505  test AP=0.03462  test AUC=0.7398  alerts=16,799
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.02884  AUC=0.7029
        bootstrap AP 95% CI = [0.0240, 0.0273]
        best_round=33  val AP=0.02508  test AP=0.02546  test AUC=0.6659  alerts=30,432
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla', 'wo_laplacian']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.02644  AUC=0.7168
      round   75  λ=0.0000  ρ=0.85  val AP=0.02708  AUC=0.7185
      round  100  λ=0.0000  ρ=0.85  val AP=0.02879  AUC=0.7205
      round  125  λ=0.0000  ρ=0.85  val AP=0.02905  AUC=0.7216
      round  150  λ=0.0000  ρ=0.85  val AP=0.02902  AUC=0.7224
      round  175  λ=0.0000  ρ=0.85  val AP=0.02908  AUC=0.7233
        bootstrap AP 95% CI = [0.0272, 0.0331]
        best_round=157  val AP=0.02899  test AP=0.02917  test AUC=0.7235  alerts=16,810
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.03469  AUC=0.7653
      round   75  λ=0.0000  ρ=0.85  val AP=0.03581  AUC=0.7706
      round  100  λ=0.0000  ρ=0.85  val AP=0.03658  AUC=0.7728
      round  125  λ=0.0000  ρ=0.85  val AP=0.03708  AUC=0.7740
      round  150  λ=0.0000  ρ=0.85  val AP=0.03762  AUC=0.7754
      round  175  λ=0.0000  ρ=0.85  val AP=0.03824  AUC=0.7766
      round  200  λ=0.0000  ρ=0.85  val AP=0.03903  AUC=0.7775
      round  225  λ=0.0000  ρ=0.85  val AP=0.03948  AUC=0.7781
      round  250  λ=0.0000  ρ=0.85  val AP=0.03975  AUC=0.7783
      round  275  λ=0.0000  ρ=0.85  val AP=0.04002  AUC=0.7787
      round  300  λ=0.0000  ρ=0.85  val AP=0.04017  AUC=0.7790
      round  325  λ=0.0000  ρ=0.85  val AP=0.04022  AUC=0.7791
      round  350  λ=0.0000  ρ=0.85  val AP=0.04032  AUC=0.7792
      round  375  λ=0.0000  ρ=0.85  val AP=0.04031  AUC=0.7794
        bootstrap AP 95% CI = [0.0367, 0.0432]
        best_round=345  val AP=0.04032  test AP=0.03954  test AUC=0.7769  alerts=12,325
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03354  AUC=0.7584
      round   75  λ=0.0500  ρ=0.85  val AP=0.03305  AUC=0.7527
        bootstrap AP 95% CI = [0.0306, 0.0352]
        best_round=49  val AP=0.03299  test AP=0.03263  test AUC=0.7473  alerts=16,780
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03266  AUC=0.7514
        bootstrap AP 95% CI = [0.0296, 0.0341]
        best_round=32  val AP=0.03135  test AP=0.03173  test AUC=0.7363  alerts=20,226
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03197  AUC=0.7496
        bootstrap AP 95% CI = [0.0291, 0.0335]
        best_round=32  val AP=0.03115  test AP=0.03066  test AUC=0.7165  alerts=26,693
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.70467  AUC=0.9337
      round   50  λ=0.0000  ρ=0.85  val AP=0.62546  AUC=0.9391
      round   75  λ=0.0000  ρ=0.85  val AP=0.78534  AUC=0.9576
      round  100  λ=0.0000  ρ=0.85  val AP=0.84152  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86589  AUC=0.9660
      round  150  λ=0.0000  ρ=0.85  val AP=0.87716  AUC=0.9670
      round  175  λ=0.0000  ρ=0.85  val AP=0.88109  AUC=0.9670
      round  200  λ=0.0000  ρ=0.85  val AP=0.88341  AUC=0.9672
      round  225  λ=0.0000  ρ=0.85  val AP=0.88415  AUC=0.9672
      round  250  λ=0.0000  ρ=0.85  val AP=0.88465  AUC=0.9671
        bootstrap AP 95% CI = [0.0925, 0.1546]
        best_round=241  val AP=0.88477  test AP=0.11935  test AUC=0.8669  alerts=68
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.69079  AUC=0.9324
      round   50  λ=0.0000  ρ=0.85  val AP=0.72937  AUC=0.9475
      round   75  λ=0.0000  ρ=0.85  val AP=0.81434  AUC=0.9591
      round  100  λ=0.0000  ρ=0.85  val AP=0.85379  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86838  AUC=0.9652
      round  150  λ=0.0000  ρ=0.85  val AP=0.87986  AUC=0.9665
      round  175  λ=0.0000  ρ=0.85  val AP=0.88264  AUC=0.9669
      round  200  λ=0.0000  ρ=0.85  val AP=0.88453  AUC=0.9669
      round  225  λ=0.0000  ρ=0.85  val AP=0.88505  AUC=0.9671
      round  250  λ=0.0000  ρ=0.85  val AP=0.88583  AUC=0.9671
      round  275  λ=0.0000  ρ=0.85  val AP=0.88671  AUC=0.9668
      round  300  λ=0.0000  ρ=0.85  val AP=0.88721  AUC=0.9665
        bootstrap AP 95% CI = [0.1384, 0.2352]
        best_round=295  val AP=0.88721  test AP=0.17885  test AUC=0.8924  alerts=36
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65944  AUC=0.9291
      round   50  λ=0.0500  ρ=0.85  val AP=0.80063  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85627  AUC=0.9628
      round  100  λ=0.0500  ρ=0.85  val AP=0.87045  AUC=0.9651
      round  125  λ=0.0500  ρ=0.85  val AP=0.87825  AUC=0.9662
      round  150  λ=0.0500  ρ=0.85  val AP=0.88117  AUC=0.9663
      round  175  λ=0.0500  ρ=0.85  val AP=0.88354  AUC=0.9667
      round  200  λ=0.0500  ρ=0.85  val AP=0.88507  AUC=0.9671
      round  225  λ=0.0500  ρ=0.85  val AP=0.88645  AUC=0.9675
      round  250  λ=0.0500  ρ=0.85  val AP=0.88770  AUC=0.9676
      round  275  λ=0.0500  ρ=0.85  val AP=0.88829  AUC=0.9675
      round  300  λ=0.0500  ρ=0.85  val AP=0.88854  AUC=0.9670
        bootstrap AP 95% CI = [0.1441, 0.2368]
        best_round=291  val AP=0.88854  test AP=0.18443  test AUC=0.9082  alerts=31
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.62684  AUC=0.9260
      round   50  λ=0.0500  ρ=0.85  val AP=0.81582  AUC=0.9560
      round   75  λ=0.0500  ρ=0.85  val AP=0.86577  AUC=0.9645
      round  100  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9666
      round  125  λ=0.0500  ρ=0.85  val AP=0.88361  AUC=0.9674
      round  150  λ=0.0500  ρ=0.85  val AP=0.88541  AUC=0.9676
      round  175  λ=0.0500  ρ=0.85  val AP=0.88755  AUC=0.9678
      round  200  λ=0.0500  ρ=0.85  val AP=0.88911  AUC=0.9682
      round  225  λ=0.0500  ρ=0.85  val AP=0.89000  AUC=0.9682
      round  250  λ=0.0500  ρ=0.85  val AP=0.89058  AUC=0.9680
      round  275  λ=0.0500  ρ=0.85  val AP=0.89104  AUC=0.9678
      round  300  λ=0.0500  ρ=0.85  val AP=0.89116  AUC=0.9671
        bootstrap AP 95% CI = [0.1410, 0.2281]
        best_round=299  val AP=0.89116  test AP=0.18053  test AUC=0.9034  alerts=19
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65488  AUC=0.9289
      round   50  λ=0.0500  ρ=0.85  val AP=0.79854  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85259  AUC=0.9623
      round  100  λ=0.0500  ρ=0.85  val AP=0.87026  AUC=0.9642
      round  125  λ=0.0500  ρ=0.85  val AP=0.87581  AUC=0.9648
      round  150  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9652
      round  175  λ=0.0500  ρ=0.85  val AP=0.88032  AUC=0.9652
      round  200  λ=0.0500  ρ=0.85  val AP=0.88125  AUC=0.9653
      round  225  λ=0.0500  ρ=0.85  val AP=0.88318  AUC=0.9656
      round  250  λ=0.0500  ρ=0.85  val AP=0.88451  AUC=0.9655
      round  275  λ=0.0500  ρ=0.85  val AP=0.88550  AUC=0.9653
      round  300  λ=0.0500  ρ=0.85  val AP=0.88551  AUC=0.9648
        bootstrap AP 95% CI = [0.1609, 0.2689]
        best_round=279  val AP=0.88551  test AP=0.20851  test AUC=0.9087  alerts=45
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95707  AUC=0.9918
      round   50  λ=0.0000  ρ=0.85  val AP=0.97116  AUC=0.9948
      round   75  λ=0.0000  ρ=0.85  val AP=0.97751  AUC=0.9961
      round  100  λ=0.0000  ρ=0.85  val AP=0.98038  AUC=0.9967
      round  125  λ=0.0000  ρ=0.85  val AP=0.98228  AUC=0.9970
      round  150  λ=0.0000  ρ=0.85  val AP=0.98375  AUC=0.9973
      round  175  λ=0.0000  ρ=0.85  val AP=0.98472  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98546  AUC=0.9977
      round  225  λ=0.0000  ρ=0.85  val AP=0.98605  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98674  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98719  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98781  AUC=0.9982
        bootstrap AP 95% CI = [0.9666, 0.9823]
        best_round=298  val AP=0.98781  test AP=0.97481  test AUC=0.9945  alerts=634
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95501  AUC=0.9921
      round   50  λ=0.0000  ρ=0.85  val AP=0.97210  AUC=0.9952
      round   75  λ=0.0000  ρ=0.85  val AP=0.97937  AUC=0.9965
      round  100  λ=0.0000  ρ=0.85  val AP=0.98261  AUC=0.9970
      round  125  λ=0.0000  ρ=0.85  val AP=0.98429  AUC=0.9973
      round  150  λ=0.0000  ρ=0.85  val AP=0.98539  AUC=0.9975
      round  175  λ=0.0000  ρ=0.85  val AP=0.98599  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98654  AUC=0.9978
      round  225  λ=0.0000  ρ=0.85  val AP=0.98699  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98746  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98803  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98857  AUC=0.9982
        bootstrap AP 95% CI = [0.9692, 0.9843]
        best_round=299  val AP=0.98857  test AP=0.97699  test AUC=0.9949  alerts=638
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95583  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97289  AUC=0.9952
      round   75  λ=0.0500  ρ=0.85  val AP=0.97880  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98089  AUC=0.9966
      round  125  λ=0.0500  ρ=0.85  val AP=0.98258  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98354  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98458  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98573  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98648  AUC=0.9978
      round  250  λ=0.0500  ρ=0.85  val AP=0.98738  AUC=0.9980
      round  275  λ=0.0500  ρ=0.85  val AP=0.98791  AUC=0.9981
      round  300  λ=0.0500  ρ=0.85  val AP=0.98832  AUC=0.9982
        bootstrap AP 95% CI = [0.9660, 0.9826]
        best_round=299  val AP=0.98832  test AP=0.97466  test AUC=0.9938  alerts=637
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95669  AUC=0.9920
      round   50  λ=0.0500  ρ=0.85  val AP=0.97326  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97834  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98093  AUC=0.9967
      round  125  λ=0.0500  ρ=0.85  val AP=0.98256  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98396  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98473  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98546  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98601  AUC=0.9976
      round  250  λ=0.0500  ρ=0.85  val AP=0.98669  AUC=0.9978
      round  275  λ=0.0500  ρ=0.85  val AP=0.98720  AUC=0.9979
      round  300  λ=0.0500  ρ=0.85  val AP=0.98758  AUC=0.9980
        bootstrap AP 95% CI = [0.9648, 0.9819]
        best_round=297  val AP=0.98758  test AP=0.97354  test AUC=0.9936  alerts=621
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95503  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97313  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97916  AUC=0.9962
      round  100  λ=0.0500  ρ=0.85  val AP=0.98086  AUC=0.9965
      round  125  λ=0.0500  ρ=0.85  val AP=0.98179  AUC=0.9966
      round  150  λ=0.0500  ρ=0.85  val AP=0.98246  AUC=0.9967
      round  175  λ=0.0500  ρ=0.85  val AP=0.98282  AUC=0.9967
      round  200  λ=0.0500  ρ=0.85  val AP=0.98355  AUC=0.9969
      round  225  λ=0.0500  ρ=0.85  val AP=0.98410  AUC=0.9970
      round  250  λ=0.0500  ρ=0.85  val AP=0.98478  AUC=0.9971
      round  275  λ=0.0500  ρ=0.85  val AP=0.98525  AUC=0.9972
      round  300  λ=0.0500  ρ=0.85  val AP=0.98559  AUC=0.9973
        bootstrap AP 95% CI = [0.9642, 0.9815]
        best_round=298  val AP=0.98559  test AP=0.97337  test AUC=0.9937  alerts=628
[3/3] 方向性驗收
      ✓ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(11944, 25)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.90938  AUC=0.9901
      round   50  λ=0.0000  ρ=0.85  val AP=0.91547  AUC=0.9913
        bootstrap AP 95% CI = [0.8775, 0.9363]
        best_round=35  val AP=0.91523  test AP=0.89266  test AUC=0.9873  alerts=270
  [wo_laplacian] X_aug=(11944, 32)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.91670  AUC=0.9910
      round   50  λ=0.0000  ρ=0.85  val AP=0.91650  AUC=0.9918
      round   75  λ=0.0000  ρ=0.85  val AP=0.94198  AUC=0.9921
        bootstrap AP 95% CI = [0.8865, 0.9407]
        best_round=54  val AP=0.94141  test AP=0.91806  test AUC=0.9867  alerts=264
  [wo_signs] X_aug=(11944, 32)  operator=unsigned  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91892  AUC=0.9919
      round   50  λ=0.0500  ρ=0.85  val AP=0.91558  AUC=0.9906
        bootstrap AP 95% CI = [0.8781, 0.9326]
        best_round=35  val AP=0.91271  test AP=0.90784  test AUC=0.9851  alerts=265
  [wo_mu] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91211  AUC=0.9909
      round   50  λ=0.0500  ρ=0.85  val AP=0.93869  AUC=0.9916
      round   75  λ=0.0500  ρ=0.85  val AP=0.93297  AUC=0.9911
        bootstrap AP 95% CI = [0.8667, 0.9309]
        best_round=47  val AP=0.93274  test AP=0.89074  test AUC=0.9795  alerts=275
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91773  AUC=0.9917
      round   50  λ=0.0500  ρ=0.85  val AP=0.93935  AUC=0.9922
      round   75  λ=0.0500  ρ=0.85  val AP=0.93866  AUC=0.9920
        bootstrap AP 95% CI = [0.8822, 0.9392]
        best_round=54  val AP=0.93930  test AP=0.91384  test AUC=0.9872  alerts=262
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(45954, 32)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.54349  AUC=0.8605
      round   50  λ=0.0000  ρ=0.85  val AP=0.60532  AUC=0.8744
      round   75  λ=0.0000  ρ=0.85  val AP=0.63002  AUC=0.8810
      round  100  λ=0.0000  ρ=0.85  val AP=0.65084  AUC=0.8863
      round  125  λ=0.0000  ρ=0.85  val AP=0.66339  AUC=0.8910
      round  150  λ=0.0000  ρ=0.85  val AP=0.67508  AUC=0.8943
      round  175  λ=0.0000  ρ=0.85  val AP=0.68845  AUC=0.8985
      round  200  λ=0.0000  ρ=0.85  val AP=0.69529  AUC=0.9010
      round  225  λ=0.0000  ρ=0.85  val AP=0.70179  AUC=0.9036
      round  250  λ=0.0000  ρ=0.85  val AP=0.70754  AUC=0.9053
      round  275  λ=0.0000  ρ=0.85  val AP=0.71611  AUC=0.9080
      round  300  λ=0.0000  ρ=0.85  val AP=0.72071  AUC=0.9097
        bootstrap AP 95% CI = [0.7131, 0.7462]
        best_round=299  val AP=0.72071  test AP=0.72994  test AUC=0.9145  alerts=2,963
  [wo_laplacian] X_aug=(45954, 39)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.59024  AUC=0.8725
      round   50  λ=0.0000  ρ=0.85  val AP=0.62752  AUC=0.8852
      round   75  λ=0.0000  ρ=0.85  val AP=0.64529  AUC=0.8905
      round  100  λ=0.0000  ρ=0.85  val AP=0.66547  AUC=0.8964
      round  125  λ=0.0000  ρ=0.85  val AP=0.67779  AUC=0.9006
      round  150  λ=0.0000  ρ=0.85  val AP=0.68573  AUC=0.9029
      round  175  λ=0.0000  ρ=0.85  val AP=0.69734  AUC=0.9064
      round  200  λ=0.0000  ρ=0.85  val AP=0.70729  AUC=0.9098
      round  225  λ=0.0000  ρ=0.85  val AP=0.71597  AUC=0.9123
      round  250  λ=0.0000  ρ=0.85  val AP=0.72420  AUC=0.9147
      round  275  λ=0.0000  ρ=0.85  val AP=0.73073  AUC=0.9169
      round  300  λ=0.0000  ρ=0.85  val AP=0.73762  AUC=0.9191
        bootstrap AP 95% CI = [0.7245, 0.7560]
        best_round=299  val AP=0.73762  test AP=0.74100  test AUC=0.9211  alerts=2,711
  [wo_signs] X_aug=(45954, 39)  operator=unsigned  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59229  AUC=0.8729
      round   50  λ=0.0500  ρ=0.85  val AP=0.63692  AUC=0.8878
      round   75  λ=0.0500  ρ=0.85  val AP=0.65563  AUC=0.8939
      round  100  λ=0.0500  ρ=0.85  val AP=0.66831  AUC=0.8974
      round  125  λ=0.0500  ρ=0.85  val AP=0.68161  AUC=0.9006
      round  150  λ=0.0500  ρ=0.85  val AP=0.69042  AUC=0.9032
      round  175  λ=0.0500  ρ=0.85  val AP=0.70130  AUC=0.9068
      round  200  λ=0.0500  ρ=0.85  val AP=0.71119  AUC=0.9103
      round  225  λ=0.0500  ρ=0.85  val AP=0.71870  AUC=0.9131
      round  250  λ=0.0500  ρ=0.85  val AP=0.72622  AUC=0.9158
      round  275  λ=0.0500  ρ=0.85  val AP=0.73457  AUC=0.9186
      round  300  λ=0.0500  ρ=0.85  val AP=0.74155  AUC=0.9209
        bootstrap AP 95% CI = [0.7274, 0.7594]
        best_round=299  val AP=0.74155  test AP=0.74396  test AUC=0.9233  alerts=2,629
  [wo_mu] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59143  AUC=0.8722
      round   50  λ=0.0500  ρ=0.85  val AP=0.62215  AUC=0.8844
      round   75  λ=0.0500  ρ=0.85  val AP=0.64358  AUC=0.8906
      round  100  λ=0.0500  ρ=0.85  val AP=0.66772  AUC=0.8967
      round  125  λ=0.0500  ρ=0.85  val AP=0.67928  AUC=0.9005
      round  150  λ=0.0500  ρ=0.85  val AP=0.69123  AUC=0.9041
      round  175  λ=0.0500  ρ=0.85  val AP=0.70141  AUC=0.9073
      round  200  λ=0.0500  ρ=0.85  val AP=0.71280  AUC=0.9112
      round  225  λ=0.0500  ρ=0.85  val AP=0.72053  AUC=0.9134
      round  250  λ=0.0500  ρ=0.85  val AP=0.72788  AUC=0.9160
      round  275  λ=0.0500  ρ=0.85  val AP=0.73565  AUC=0.9189
      round  300  λ=0.0500  ρ=0.85  val AP=0.74189  AUC=0.9211
        bootstrap AP 95% CI = [0.7335, 0.7649]
        best_round=299  val AP=0.74189  test AP=0.75016  test AUC=0.9237  alerts=2,644
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59295  AUC=0.8733
      round   50  λ=0.0500  ρ=0.85  val AP=0.64103  AUC=0.8861
      round   75  λ=0.0500  ρ=0.85  val AP=0.64946  AUC=0.8876
      round  100  λ=0.0500  ρ=0.85  val AP=0.66168  AUC=0.8897
      round  125  λ=0.0500  ρ=0.85  val AP=0.67379  AUC=0.8928
      round  150  λ=0.0500  ρ=0.85  val AP=0.68362  AUC=0.8951
      round  175  λ=0.0500  ρ=0.85  val AP=0.69762  AUC=0.8988
      round  200  λ=0.0500  ρ=0.85  val AP=0.70663  AUC=0.9013
      round  225  λ=0.0500  ρ=0.85  val AP=0.71184  AUC=0.9025
      round  250  λ=0.0500  ρ=0.85  val AP=0.71784  AUC=0.9044
      round  275  λ=0.0500  ρ=0.85  val AP=0.72278  AUC=0.9060
      round  300  λ=0.0500  ρ=0.85  val AP=0.72908  AUC=0.9079
        bootstrap AP 95% CI = [0.7176, 0.7482]
        best_round=299  val AP=0.72908  test AP=0.73408  test AUC=0.9135  alerts=2,661
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/yelpchi/random/training_report.json

-m graph.run_descriptors --dataset $ds --protocol random
done
==========================================================================
  DSGLRGBoost Descriptors — dgraphfin  [oot]
==========================================================================
[1/4] 載入：N=3,700,550  F=17  V_train=759,964  snapshot_policy=pit
      train  nnz= 1,915,831  φ7 分母為零 79.74%  非零比例 min=0.0018
      val    nnz= 2,857,966  φ7 分母為零 74.36%  非零比例 min=0.0019
      test   nnz= 4,300,999  φ7 分母為零 67.55%  非零比例 min=0.0020
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：False  （pit 協定下預期為 False）
      (c) φ7 分母為零：train=79.74%  val=74.36%  test=67.55%
[3/4] X_aug = [X ‖ Φ]：17 + 7 = 24 維
      關係型別稽核：各型別負邊比例 0.2783 ~ 0.2922（range=0.0139）
[4/4] 輸出：
      train    data/graph/dgraphfin/oot/descriptors/train.npz
      val      data/graph/dgraphfin/oot/descriptors/val.npz
      test     data/graph/dgraphfin/oot/descriptors/test.npz
      report   data/graph/dgraphfin/oot/descriptor_report.json

耗時 9.88s

==========================================================================
  DSGLRGBoost Descriptors — dgraphfin  [random]
==========================================================================
[1/4] 載入：N=3,700,550  F=17  V_train=857,920  snapshot_policy=full
      train  nnz= 4,300,999  φ7 分母為零 66.52%  非零比例 min=0.0022
      val    nnz= 4,300,999  φ7 分母為零 66.52%  非零比例 min=0.0022
      test   nnz= 4,300,999  φ7 分母為零 66.52%  非零比例 min=0.0022
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=66.52%  val=66.52%  test=66.52%
[3/4] X_aug = [X ‖ Φ]：17 + 7 = 24 維
      關係型別稽核：各型別負邊比例 0.2689 ~ 0.2755（range=0.0067）
[4/4] 輸出：
      train    data/graph/dgraphfin/random/descriptors/train.npz
      val      data/graph/dgraphfin/random/descriptors/val.npz
      test     data/graph/dgraphfin/random/descriptors/test.npz
      report   data/graph/dgraphfin/random/descriptor_report.json

耗時 11.68s

==========================================================================
  DSGLRGBoost Descriptors — elliptic  [oot]
==========================================================================
[1/4] 載入：N=203,769  F=182  V_train=31,294  snapshot_policy=pit
      train  nnz=   174,856  φ7 分母為零 88.90%  非零比例 min=0.0065
      val    nnz=   206,646  φ7 分母為零 88.90%  非零比例 min=0.0065
      test   nnz=   234,355  φ7 分母為零 88.90%  非零比例 min=0.0065
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：False  （pit 協定下預期為 False）
      (c) φ7 分母為零：train=88.90%  val=88.90%  test=88.90%
[3/4] X_aug = [X ‖ Φ]：182 + 7 = 189 維
      關係型別稽核：各型別負邊比例 0.1750 ~ 0.1750（range=0.0000）
[4/4] 輸出：
      train    data/graph/elliptic/oot/descriptors/train.npz
      val      data/graph/elliptic/oot/descriptors/val.npz
      test     data/graph/elliptic/oot/descriptors/test.npz
      report   data/graph/elliptic/oot/descriptor_report.json

耗時 1.61s

==========================================================================
  DSGLRGBoost Descriptors — elliptic  [random]
==========================================================================
[1/4] 載入：N=203,769  F=182  V_train=32,595  snapshot_policy=full
      train  nnz=   234,355  φ7 分母為零 87.66%  非零比例 min=0.0060
      val    nnz=   234,355  φ7 分母為零 87.66%  非零比例 min=0.0060
      test   nnz=   234,355  φ7 分母為零 87.66%  非零比例 min=0.0060
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=87.66%  val=87.66%  test=87.66%
[3/4] X_aug = [X ‖ Φ]：182 + 7 = 189 維
      關係型別稽核：各型別負邊比例 0.1804 ~ 0.1804（range=0.0000）
[4/4] 輸出：
      train    data/graph/elliptic/random/descriptors/train.npz
      val      data/graph/elliptic/random/descriptors/val.npz
      test     data/graph/elliptic/random/descriptors/test.npz
      report   data/graph/elliptic/random/descriptor_report.json

耗時 1.71s

==========================================================================
  DSGLRGBoost Descriptors — amazon  [random]
==========================================================================
[1/4] 載入：N=11,944  F=25  V_train=4,777  snapshot_policy=full
      train  nnz=10,845,414  φ7 分母為零 0.00%  非零比例 min=0.9252
      val    nnz=10,845,414  φ7 分母為零 0.00%  非零比例 min=0.9252
      test   nnz=10,845,414  φ7 分母為零 0.00%  非零比例 min=0.9252
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=0.00%  val=0.00%  test=0.00%
[3/4] X_aug = [X ‖ Φ]：25 + 7 = 32 維
[4/4] 輸出：
      train    data/graph/amazon/random/descriptors/train.npz
      val      data/graph/amazon/random/descriptors/val.npz
      test     data/graph/amazon/random/descriptors/test.npz
      report   data/graph/amazon/random/descriptor_report.json

耗時 14.49s

==========================================================================
  DSGLRGBoost Descriptors — yelpchi  [random]
==========================================================================
[1/4] 載入：N=45,954  F=32  V_train=18,382  snapshot_policy=full
      train  nnz= 7,693,958  φ7 分母為零 0.18%  非零比例 min=0.9505
      val    nnz= 7,693,958  φ7 分母為零 0.18%  非零比例 min=0.9505
      test   nnz= 7,693,958  φ7 分母為零 0.18%  非零比例 min=0.9505
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=0.18%  val=0.18%  test=0.18%
[3/4] X_aug = [X ‖ Φ]：32 + 7 = 39 維
[4/4] 輸出：
      train    data/graph/yelpchi/random/descriptors/train.npz
      val      data/graph/yelpchi/random/descriptors/val.npz
      test     data/graph/yelpchi/random/descriptors/test.npz
      report   data/graph/yelpchi/random/descriptor_report.json

耗時 10.61s

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m model.run_train --dataset $ds --protocol $p --arm all
  done
done
for ds in amazon yelpchi; do
  python -m model.run_train --dataset $ds --protocol random --arm all
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03129  AUC=0.7319
      round   75  λ=0.0500  ρ=0.85  val AP=0.03101  AUC=0.7198
      round  100  λ=0.0500  ρ=0.85  val AP=0.03128  AUC=0.7137
      round  125  λ=0.0500  ρ=0.85  val AP=0.03130  AUC=0.7139
      round  150  λ=0.0500  ρ=0.85  val AP=0.03172  AUC=0.7172
      round  175  λ=0.0500  ρ=0.85  val AP=0.03227  AUC=0.7227
      round  200  λ=0.0500  ρ=0.85  val AP=0.03299  AUC=0.7289
      round  225  λ=0.0500  ρ=0.85  val AP=0.03367  AUC=0.7346
      round  250  λ=0.0500  ρ=0.85  val AP=0.03407  AUC=0.7399
      round  275  λ=0.0500  ρ=0.85  val AP=0.03444  AUC=0.7442
      round  300  λ=0.0500  ρ=0.85  val AP=0.03474  AUC=0.7477
      round  325  λ=0.0500  ρ=0.85  val AP=0.03492  AUC=0.7503
      round  350  λ=0.0500  ρ=0.85  val AP=0.03497  AUC=0.7522
      round  375  λ=0.0500  ρ=0.85  val AP=0.03506  AUC=0.7535
      round  400  λ=0.0500  ρ=0.85  val AP=0.03505  AUC=0.7544
        bootstrap AP 95% CI = [0.0323, 0.0371]
        best_round=366  val AP=0.03505  test AP=0.03462  test AUC=0.7398  alerts=16,799
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.02884  AUC=0.7029
        bootstrap AP 95% CI = [0.0240, 0.0273]
        best_round=33  val AP=0.02508  test AP=0.02546  test AUC=0.6659  alerts=30,432
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla', 'wo_laplacian']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.02644  AUC=0.7168
      round   75  λ=0.0000  ρ=0.85  val AP=0.02708  AUC=0.7185
      round  100  λ=0.0000  ρ=0.85  val AP=0.02879  AUC=0.7205
      round  125  λ=0.0000  ρ=0.85  val AP=0.02905  AUC=0.7216
      round  150  λ=0.0000  ρ=0.85  val AP=0.02902  AUC=0.7224
      round  175  λ=0.0000  ρ=0.85  val AP=0.02908  AUC=0.7233
        bootstrap AP 95% CI = [0.0272, 0.0331]
        best_round=157  val AP=0.02899  test AP=0.02917  test AUC=0.7235  alerts=16,810
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.03469  AUC=0.7653
      round   75  λ=0.0000  ρ=0.85  val AP=0.03581  AUC=0.7706
      round  100  λ=0.0000  ρ=0.85  val AP=0.03658  AUC=0.7728
      round  125  λ=0.0000  ρ=0.85  val AP=0.03708  AUC=0.7740
      round  150  λ=0.0000  ρ=0.85  val AP=0.03762  AUC=0.7754
      round  175  λ=0.0000  ρ=0.85  val AP=0.03824  AUC=0.7766
      round  200  λ=0.0000  ρ=0.85  val AP=0.03903  AUC=0.7775
      round  225  λ=0.0000  ρ=0.85  val AP=0.03948  AUC=0.7781
      round  250  λ=0.0000  ρ=0.85  val AP=0.03975  AUC=0.7783
      round  275  λ=0.0000  ρ=0.85  val AP=0.04002  AUC=0.7787
      round  300  λ=0.0000  ρ=0.85  val AP=0.04017  AUC=0.7790
      round  325  λ=0.0000  ρ=0.85  val AP=0.04022  AUC=0.7791
      round  350  λ=0.0000  ρ=0.85  val AP=0.04032  AUC=0.7792
      round  375  λ=0.0000  ρ=0.85  val AP=0.04031  AUC=0.7794
        bootstrap AP 95% CI = [0.0367, 0.0432]
        best_round=345  val AP=0.04032  test AP=0.03954  test AUC=0.7769  alerts=12,325
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03354  AUC=0.7584
      round   75  λ=0.0500  ρ=0.85  val AP=0.03305  AUC=0.7527
        bootstrap AP 95% CI = [0.0306, 0.0352]
        best_round=49  val AP=0.03299  test AP=0.03263  test AUC=0.7473  alerts=16,780
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03266  AUC=0.7514
        bootstrap AP 95% CI = [0.0296, 0.0341]
        best_round=32  val AP=0.03135  test AP=0.03173  test AUC=0.7363  alerts=20,226
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03197  AUC=0.7496
        bootstrap AP 95% CI = [0.0291, 0.0335]
        best_round=32  val AP=0.03115  test AP=0.03066  test AUC=0.7165  alerts=26,693
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.70467  AUC=0.9337
      round   50  λ=0.0000  ρ=0.85  val AP=0.62546  AUC=0.9391
      round   75  λ=0.0000  ρ=0.85  val AP=0.78534  AUC=0.9576
      round  100  λ=0.0000  ρ=0.85  val AP=0.84152  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86589  AUC=0.9660
      round  150  λ=0.0000  ρ=0.85  val AP=0.87716  AUC=0.9670
      round  175  λ=0.0000  ρ=0.85  val AP=0.88109  AUC=0.9670
      round  200  λ=0.0000  ρ=0.85  val AP=0.88341  AUC=0.9672
      round  225  λ=0.0000  ρ=0.85  val AP=0.88415  AUC=0.9672
      round  250  λ=0.0000  ρ=0.85  val AP=0.88465  AUC=0.9671
        bootstrap AP 95% CI = [0.0925, 0.1546]
        best_round=241  val AP=0.88477  test AP=0.11935  test AUC=0.8669  alerts=68
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.69079  AUC=0.9324
      round   50  λ=0.0000  ρ=0.85  val AP=0.72937  AUC=0.9475
      round   75  λ=0.0000  ρ=0.85  val AP=0.81434  AUC=0.9591
      round  100  λ=0.0000  ρ=0.85  val AP=0.85379  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86838  AUC=0.9652
      round  150  λ=0.0000  ρ=0.85  val AP=0.87986  AUC=0.9665
      round  175  λ=0.0000  ρ=0.85  val AP=0.88264  AUC=0.9669
      round  200  λ=0.0000  ρ=0.85  val AP=0.88453  AUC=0.9669
      round  225  λ=0.0000  ρ=0.85  val AP=0.88505  AUC=0.9671
      round  250  λ=0.0000  ρ=0.85  val AP=0.88583  AUC=0.9671
      round  275  λ=0.0000  ρ=0.85  val AP=0.88671  AUC=0.9668
      round  300  λ=0.0000  ρ=0.85  val AP=0.88721  AUC=0.9665
        bootstrap AP 95% CI = [0.1384, 0.2352]
        best_round=295  val AP=0.88721  test AP=0.17885  test AUC=0.8924  alerts=36
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65944  AUC=0.9291
      round   50  λ=0.0500  ρ=0.85  val AP=0.80063  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85627  AUC=0.9628
      round  100  λ=0.0500  ρ=0.85  val AP=0.87045  AUC=0.9651
      round  125  λ=0.0500  ρ=0.85  val AP=0.87825  AUC=0.9662
      round  150  λ=0.0500  ρ=0.85  val AP=0.88117  AUC=0.9663
      round  175  λ=0.0500  ρ=0.85  val AP=0.88354  AUC=0.9667
      round  200  λ=0.0500  ρ=0.85  val AP=0.88507  AUC=0.9671
      round  225  λ=0.0500  ρ=0.85  val AP=0.88645  AUC=0.9675
      round  250  λ=0.0500  ρ=0.85  val AP=0.88770  AUC=0.9676
      round  275  λ=0.0500  ρ=0.85  val AP=0.88829  AUC=0.9675
      round  300  λ=0.0500  ρ=0.85  val AP=0.88854  AUC=0.9670
        bootstrap AP 95% CI = [0.1441, 0.2368]
        best_round=291  val AP=0.88854  test AP=0.18443  test AUC=0.9082  alerts=31
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.62684  AUC=0.9260
      round   50  λ=0.0500  ρ=0.85  val AP=0.81582  AUC=0.9560
      round   75  λ=0.0500  ρ=0.85  val AP=0.86577  AUC=0.9645
      round  100  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9666
      round  125  λ=0.0500  ρ=0.85  val AP=0.88361  AUC=0.9674
      round  150  λ=0.0500  ρ=0.85  val AP=0.88541  AUC=0.9676
      round  175  λ=0.0500  ρ=0.85  val AP=0.88755  AUC=0.9678
      round  200  λ=0.0500  ρ=0.85  val AP=0.88911  AUC=0.9682
      round  225  λ=0.0500  ρ=0.85  val AP=0.89000  AUC=0.9682
      round  250  λ=0.0500  ρ=0.85  val AP=0.89058  AUC=0.9680
      round  275  λ=0.0500  ρ=0.85  val AP=0.89104  AUC=0.9678
      round  300  λ=0.0500  ρ=0.85  val AP=0.89116  AUC=0.9671
        bootstrap AP 95% CI = [0.1410, 0.2281]
        best_round=299  val AP=0.89116  test AP=0.18053  test AUC=0.9034  alerts=19
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65488  AUC=0.9289
      round   50  λ=0.0500  ρ=0.85  val AP=0.79854  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85259  AUC=0.9623
      round  100  λ=0.0500  ρ=0.85  val AP=0.87026  AUC=0.9642
      round  125  λ=0.0500  ρ=0.85  val AP=0.87581  AUC=0.9648
      round  150  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9652
      round  175  λ=0.0500  ρ=0.85  val AP=0.88032  AUC=0.9652
      round  200  λ=0.0500  ρ=0.85  val AP=0.88125  AUC=0.9653
      round  225  λ=0.0500  ρ=0.85  val AP=0.88318  AUC=0.9656
      round  250  λ=0.0500  ρ=0.85  val AP=0.88451  AUC=0.9655
      round  275  λ=0.0500  ρ=0.85  val AP=0.88550  AUC=0.9653
      round  300  λ=0.0500  ρ=0.85  val AP=0.88551  AUC=0.9648
        bootstrap AP 95% CI = [0.1609, 0.2689]
        best_round=279  val AP=0.88551  test AP=0.20851  test AUC=0.9087  alerts=45
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95707  AUC=0.9918
      round   50  λ=0.0000  ρ=0.85  val AP=0.97116  AUC=0.9948
      round   75  λ=0.0000  ρ=0.85  val AP=0.97751  AUC=0.9961
      round  100  λ=0.0000  ρ=0.85  val AP=0.98038  AUC=0.9967
      round  125  λ=0.0000  ρ=0.85  val AP=0.98228  AUC=0.9970
      round  150  λ=0.0000  ρ=0.85  val AP=0.98375  AUC=0.9973
      round  175  λ=0.0000  ρ=0.85  val AP=0.98472  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98546  AUC=0.9977
      round  225  λ=0.0000  ρ=0.85  val AP=0.98605  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98674  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98719  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98781  AUC=0.9982
        bootstrap AP 95% CI = [0.9666, 0.9823]
        best_round=298  val AP=0.98781  test AP=0.97481  test AUC=0.9945  alerts=634
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95501  AUC=0.9921
      round   50  λ=0.0000  ρ=0.85  val AP=0.97210  AUC=0.9952
      round   75  λ=0.0000  ρ=0.85  val AP=0.97937  AUC=0.9965
      round  100  λ=0.0000  ρ=0.85  val AP=0.98261  AUC=0.9970
      round  125  λ=0.0000  ρ=0.85  val AP=0.98429  AUC=0.9973
      round  150  λ=0.0000  ρ=0.85  val AP=0.98539  AUC=0.9975
      round  175  λ=0.0000  ρ=0.85  val AP=0.98599  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98654  AUC=0.9978
      round  225  λ=0.0000  ρ=0.85  val AP=0.98699  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98746  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98803  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98857  AUC=0.9982
        bootstrap AP 95% CI = [0.9692, 0.9843]
        best_round=299  val AP=0.98857  test AP=0.97699  test AUC=0.9949  alerts=638
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95583  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97289  AUC=0.9952
      round   75  λ=0.0500  ρ=0.85  val AP=0.97880  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98089  AUC=0.9966
      round  125  λ=0.0500  ρ=0.85  val AP=0.98258  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98354  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98458  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98573  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98648  AUC=0.9978
      round  250  λ=0.0500  ρ=0.85  val AP=0.98738  AUC=0.9980
      round  275  λ=0.0500  ρ=0.85  val AP=0.98791  AUC=0.9981
      round  300  λ=0.0500  ρ=0.85  val AP=0.98832  AUC=0.9982
        bootstrap AP 95% CI = [0.9660, 0.9826]
        best_round=299  val AP=0.98832  test AP=0.97466  test AUC=0.9938  alerts=637
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95669  AUC=0.9920
      round   50  λ=0.0500  ρ=0.85  val AP=0.97326  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97834  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98093  AUC=0.9967
      round  125  λ=0.0500  ρ=0.85  val AP=0.98256  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98396  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98473  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98546  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98601  AUC=0.9976
      round  250  λ=0.0500  ρ=0.85  val AP=0.98669  AUC=0.9978
      round  275  λ=0.0500  ρ=0.85  val AP=0.98720  AUC=0.9979
      round  300  λ=0.0500  ρ=0.85  val AP=0.98758  AUC=0.9980
        bootstrap AP 95% CI = [0.9648, 0.9819]
        best_round=297  val AP=0.98758  test AP=0.97354  test AUC=0.9936  alerts=621
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95503  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97313  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97916  AUC=0.9962
      round  100  λ=0.0500  ρ=0.85  val AP=0.98086  AUC=0.9965
      round  125  λ=0.0500  ρ=0.85  val AP=0.98179  AUC=0.9966
      round  150  λ=0.0500  ρ=0.85  val AP=0.98246  AUC=0.9967
      round  175  λ=0.0500  ρ=0.85  val AP=0.98282  AUC=0.9967
      round  200  λ=0.0500  ρ=0.85  val AP=0.98355  AUC=0.9969
      round  225  λ=0.0500  ρ=0.85  val AP=0.98410  AUC=0.9970
      round  250  λ=0.0500  ρ=0.85  val AP=0.98478  AUC=0.9971
      round  275  λ=0.0500  ρ=0.85  val AP=0.98525  AUC=0.9972
      round  300  λ=0.0500  ρ=0.85  val AP=0.98559  AUC=0.9973
        bootstrap AP 95% CI = [0.9642, 0.9815]
        best_round=298  val AP=0.98559  test AP=0.97337  test AUC=0.9937  alerts=628
[3/3] 方向性驗收
      ✓ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(11944, 25)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.90938  AUC=0.9901
      round   50  λ=0.0000  ρ=0.85  val AP=0.91547  AUC=0.9913
        bootstrap AP 95% CI = [0.8775, 0.9363]
        best_round=35  val AP=0.91523  test AP=0.89266  test AUC=0.9873  alerts=270
  [wo_laplacian] X_aug=(11944, 32)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.91670  AUC=0.9910
      round   50  λ=0.0000  ρ=0.85  val AP=0.91650  AUC=0.9918
      round   75  λ=0.0000  ρ=0.85  val AP=0.94198  AUC=0.9921
        bootstrap AP 95% CI = [0.8865, 0.9407]
        best_round=54  val AP=0.94141  test AP=0.91806  test AUC=0.9867  alerts=264
  [wo_signs] X_aug=(11944, 32)  operator=unsigned  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91892  AUC=0.9919
      round   50  λ=0.0500  ρ=0.85  val AP=0.91558  AUC=0.9906
        bootstrap AP 95% CI = [0.8781, 0.9326]
        best_round=35  val AP=0.91271  test AP=0.90784  test AUC=0.9851  alerts=265
  [wo_mu] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91211  AUC=0.9909
      round   50  λ=0.0500  ρ=0.85  val AP=0.93869  AUC=0.9916
      round   75  λ=0.0500  ρ=0.85  val AP=0.93297  AUC=0.9911
        bootstrap AP 95% CI = [0.8667, 0.9309]
        best_round=47  val AP=0.93274  test AP=0.89074  test AUC=0.9795  alerts=275
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91773  AUC=0.9917
      round   50  λ=0.0500  ρ=0.85  val AP=0.93935  AUC=0.9922
      round   75  λ=0.0500  ρ=0.85  val AP=0.93866  AUC=0.9920
        bootstrap AP 95% CI = [0.8822, 0.9392]
        best_round=54  val AP=0.93930  test AP=0.91384  test AUC=0.9872  alerts=262
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(45954, 32)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.54349  AUC=0.8605
      round   50  λ=0.0000  ρ=0.85  val AP=0.60532  AUC=0.8744
      round   75  λ=0.0000  ρ=0.85  val AP=0.63002  AUC=0.8810
      round  100  λ=0.0000  ρ=0.85  val AP=0.65084  AUC=0.8863
      round  125  λ=0.0000  ρ=0.85  val AP=0.66339  AUC=0.8910
      round  150  λ=0.0000  ρ=0.85  val AP=0.67508  AUC=0.8943
      round  175  λ=0.0000  ρ=0.85  val AP=0.68845  AUC=0.8985
      round  200  λ=0.0000  ρ=0.85  val AP=0.69529  AUC=0.9010
      round  225  λ=0.0000  ρ=0.85  val AP=0.70179  AUC=0.9036
      round  250  λ=0.0000  ρ=0.85  val AP=0.70754  AUC=0.9053
      round  275  λ=0.0000  ρ=0.85  val AP=0.71611  AUC=0.9080
      round  300  λ=0.0000  ρ=0.85  val AP=0.72071  AUC=0.9097
        bootstrap AP 95% CI = [0.7131, 0.7462]
        best_round=299  val AP=0.72071  test AP=0.72994  test AUC=0.9145  alerts=2,963
  [wo_laplacian] X_aug=(45954, 39)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.59024  AUC=0.8725
      round   50  λ=0.0000  ρ=0.85  val AP=0.62752  AUC=0.8852
      round   75  λ=0.0000  ρ=0.85  val AP=0.64529  AUC=0.8905
      round  100  λ=0.0000  ρ=0.85  val AP=0.66547  AUC=0.8964
      round  125  λ=0.0000  ρ=0.85  val AP=0.67779  AUC=0.9006
      round  150  λ=0.0000  ρ=0.85  val AP=0.68573  AUC=0.9029
      round  175  λ=0.0000  ρ=0.85  val AP=0.69734  AUC=0.9064
      round  200  λ=0.0000  ρ=0.85  val AP=0.70729  AUC=0.9098
      round  225  λ=0.0000  ρ=0.85  val AP=0.71597  AUC=0.9123
      round  250  λ=0.0000  ρ=0.85  val AP=0.72420  AUC=0.9147
      round  275  λ=0.0000  ρ=0.85  val AP=0.73073  AUC=0.9169
      round  300  λ=0.0000  ρ=0.85  val AP=0.73762  AUC=0.9191
        bootstrap AP 95% CI = [0.7245, 0.7560]
        best_round=299  val AP=0.73762  test AP=0.74100  test AUC=0.9211  alerts=2,711
  [wo_signs] X_aug=(45954, 39)  operator=unsigned  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59229  AUC=0.8729
      round   50  λ=0.0500  ρ=0.85  val AP=0.63692  AUC=0.8878
      round   75  λ=0.0500  ρ=0.85  val AP=0.65563  AUC=0.8939
      round  100  λ=0.0500  ρ=0.85  val AP=0.66831  AUC=0.8974
      round  125  λ=0.0500  ρ=0.85  val AP=0.68161  AUC=0.9006
      round  150  λ=0.0500  ρ=0.85  val AP=0.69042  AUC=0.9032
      round  175  λ=0.0500  ρ=0.85  val AP=0.70130  AUC=0.9068
      round  200  λ=0.0500  ρ=0.85  val AP=0.71119  AUC=0.9103
      round  225  λ=0.0500  ρ=0.85  val AP=0.71870  AUC=0.9131
      round  250  λ=0.0500  ρ=0.85  val AP=0.72622  AUC=0.9158
      round  275  λ=0.0500  ρ=0.85  val AP=0.73457  AUC=0.9186
      round  300  λ=0.0500  ρ=0.85  val AP=0.74155  AUC=0.9209
        bootstrap AP 95% CI = [0.7274, 0.7594]
        best_round=299  val AP=0.74155  test AP=0.74396  test AUC=0.9233  alerts=2,629
  [wo_mu] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59143  AUC=0.8722
      round   50  λ=0.0500  ρ=0.85  val AP=0.62215  AUC=0.8844
      round   75  λ=0.0500  ρ=0.85  val AP=0.64358  AUC=0.8906
      round  100  λ=0.0500  ρ=0.85  val AP=0.66772  AUC=0.8967
      round  125  λ=0.0500  ρ=0.85  val AP=0.67928  AUC=0.9005
      round  150  λ=0.0500  ρ=0.85  val AP=0.69123  AUC=0.9041
      round  175  λ=0.0500  ρ=0.85  val AP=0.70141  AUC=0.9073
      round  200  λ=0.0500  ρ=0.85  val AP=0.71280  AUC=0.9112
      round  225  λ=0.0500  ρ=0.85  val AP=0.72053  AUC=0.9134
      round  250  λ=0.0500  ρ=0.85  val AP=0.72788  AUC=0.9160
      round  275  λ=0.0500  ρ=0.85  val AP=0.73565  AUC=0.9189
      round  300  λ=0.0500  ρ=0.85  val AP=0.74189  AUC=0.9211
        bootstrap AP 95% CI = [0.7335, 0.7649]
        best_round=299  val AP=0.74189  test AP=0.75016  test AUC=0.9237  alerts=2,644
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59295  AUC=0.8733
      round   50  λ=0.0500  ρ=0.85  val AP=0.64103  AUC=0.8861
      round   75  λ=0.0500  ρ=0.85  val AP=0.64946  AUC=0.8876
      round  100  λ=0.0500  ρ=0.85  val AP=0.66168  AUC=0.8897
      round  125  λ=0.0500  ρ=0.85  val AP=0.67379  AUC=0.8928
      round  150  λ=0.0500  ρ=0.85  val AP=0.68362  AUC=0.8951
      round  175  λ=0.0500  ρ=0.85  val AP=0.69762  AUC=0.8988
      round  200  λ=0.0500  ρ=0.85  val AP=0.70663  AUC=0.9013
      round  225  λ=0.0500  ρ=0.85  val AP=0.71184  AUC=0.9025
      round  250  λ=0.0500  ρ=0.85  val AP=0.71784  AUC=0.9044
      round  275  λ=0.0500  ρ=0.85  val AP=0.72278  AUC=0.9060
      round  300  λ=0.0500  ρ=0.85  val AP=0.72908  AUC=0.9079
        bootstrap AP 95% CI = [0.7176, 0.7482]
        best_round=299  val AP=0.72908  test AP=0.73408  test AUC=0.9135  alerts=2,661
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/yelpchi/random/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m model.run_train --dataset $ds --protocol $p --arm all
  done
done
for ds in amazon yelpchi; do
  python -m model.run_train --dataset $ds --protocol random --arm all
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03129  AUC=0.7319
      round   75  λ=0.0500  ρ=0.85  val AP=0.03101  AUC=0.7198
      round  100  λ=0.0500  ρ=0.85  val AP=0.03128  AUC=0.7137
      round  125  λ=0.0500  ρ=0.85  val AP=0.03130  AUC=0.7139
      round  150  λ=0.0500  ρ=0.85  val AP=0.03172  AUC=0.7172
      round  175  λ=0.0500  ρ=0.85  val AP=0.03227  AUC=0.7227
      round  200  λ=0.0500  ρ=0.85  val AP=0.03299  AUC=0.7289
      round  225  λ=0.0500  ρ=0.85  val AP=0.03367  AUC=0.7346
      round  250  λ=0.0500  ρ=0.85  val AP=0.03407  AUC=0.7399
      round  275  λ=0.0500  ρ=0.85  val AP=0.03444  AUC=0.7442
      round  300  λ=0.0500  ρ=0.85  val AP=0.03474  AUC=0.7477
      round  325  λ=0.0500  ρ=0.85  val AP=0.03492  AUC=0.7503
      round  350  λ=0.0500  ρ=0.85  val AP=0.03497  AUC=0.7522
      round  375  λ=0.0500  ρ=0.85  val AP=0.03506  AUC=0.7535
      round  400  λ=0.0500  ρ=0.85  val AP=0.03505  AUC=0.7544
        bootstrap AP 95% CI = [0.0323, 0.0371]
        best_round=366  val AP=0.03505  test AP=0.03462  test AUC=0.7398  alerts=16,799
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.02884  AUC=0.7029
        bootstrap AP 95% CI = [0.0240, 0.0273]
        best_round=33  val AP=0.02508  test AP=0.02546  test AUC=0.6659  alerts=30,432
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla', 'wo_laplacian']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.02644  AUC=0.7168
      round   75  λ=0.0000  ρ=0.85  val AP=0.02708  AUC=0.7185
      round  100  λ=0.0000  ρ=0.85  val AP=0.02879  AUC=0.7205
      round  125  λ=0.0000  ρ=0.85  val AP=0.02905  AUC=0.7216
      round  150  λ=0.0000  ρ=0.85  val AP=0.02902  AUC=0.7224
      round  175  λ=0.0000  ρ=0.85  val AP=0.02908  AUC=0.7233
        bootstrap AP 95% CI = [0.0272, 0.0331]
        best_round=157  val AP=0.02899  test AP=0.02917  test AUC=0.7235  alerts=16,810
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.03469  AUC=0.7653
      round   75  λ=0.0000  ρ=0.85  val AP=0.03581  AUC=0.7706
      round  100  λ=0.0000  ρ=0.85  val AP=0.03658  AUC=0.7728
      round  125  λ=0.0000  ρ=0.85  val AP=0.03708  AUC=0.7740
      round  150  λ=0.0000  ρ=0.85  val AP=0.03762  AUC=0.7754
      round  175  λ=0.0000  ρ=0.85  val AP=0.03824  AUC=0.7766
      round  200  λ=0.0000  ρ=0.85  val AP=0.03903  AUC=0.7775
      round  225  λ=0.0000  ρ=0.85  val AP=0.03948  AUC=0.7781
      round  250  λ=0.0000  ρ=0.85  val AP=0.03975  AUC=0.7783
      round  275  λ=0.0000  ρ=0.85  val AP=0.04002  AUC=0.7787
      round  300  λ=0.0000  ρ=0.85  val AP=0.04017  AUC=0.7790
      round  325  λ=0.0000  ρ=0.85  val AP=0.04022  AUC=0.7791
      round  350  λ=0.0000  ρ=0.85  val AP=0.04032  AUC=0.7792
      round  375  λ=0.0000  ρ=0.85  val AP=0.04031  AUC=0.7794
        bootstrap AP 95% CI = [0.0367, 0.0432]
        best_round=345  val AP=0.04032  test AP=0.03954  test AUC=0.7769  alerts=12,325
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03354  AUC=0.7584
      round   75  λ=0.0500  ρ=0.85  val AP=0.03305  AUC=0.7527
        bootstrap AP 95% CI = [0.0306, 0.0352]
        best_round=49  val AP=0.03299  test AP=0.03263  test AUC=0.7473  alerts=16,780
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03266  AUC=0.7514
        bootstrap AP 95% CI = [0.0296, 0.0341]
        best_round=32  val AP=0.03135  test AP=0.03173  test AUC=0.7363  alerts=20,226
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03197  AUC=0.7496
        bootstrap AP 95% CI = [0.0291, 0.0335]
        best_round=32  val AP=0.03115  test AP=0.03066  test AUC=0.7165  alerts=26,693
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.70467  AUC=0.9337
      round   50  λ=0.0000  ρ=0.85  val AP=0.62546  AUC=0.9391
      round   75  λ=0.0000  ρ=0.85  val AP=0.78534  AUC=0.9576
      round  100  λ=0.0000  ρ=0.85  val AP=0.84152  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86589  AUC=0.9660
      round  150  λ=0.0000  ρ=0.85  val AP=0.87716  AUC=0.9670
      round  175  λ=0.0000  ρ=0.85  val AP=0.88109  AUC=0.9670
      round  200  λ=0.0000  ρ=0.85  val AP=0.88341  AUC=0.9672
      round  225  λ=0.0000  ρ=0.85  val AP=0.88415  AUC=0.9672
      round  250  λ=0.0000  ρ=0.85  val AP=0.88465  AUC=0.9671
        bootstrap AP 95% CI = [0.0925, 0.1546]
        best_round=241  val AP=0.88477  test AP=0.11935  test AUC=0.8669  alerts=68
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.69079  AUC=0.9324
      round   50  λ=0.0000  ρ=0.85  val AP=0.72937  AUC=0.9475
      round   75  λ=0.0000  ρ=0.85  val AP=0.81434  AUC=0.9591
      round  100  λ=0.0000  ρ=0.85  val AP=0.85379  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86838  AUC=0.9652
      round  150  λ=0.0000  ρ=0.85  val AP=0.87986  AUC=0.9665
      round  175  λ=0.0000  ρ=0.85  val AP=0.88264  AUC=0.9669
      round  200  λ=0.0000  ρ=0.85  val AP=0.88453  AUC=0.9669
      round  225  λ=0.0000  ρ=0.85  val AP=0.88505  AUC=0.9671
      round  250  λ=0.0000  ρ=0.85  val AP=0.88583  AUC=0.9671
      round  275  λ=0.0000  ρ=0.85  val AP=0.88671  AUC=0.9668
      round  300  λ=0.0000  ρ=0.85  val AP=0.88721  AUC=0.9665
        bootstrap AP 95% CI = [0.1384, 0.2352]
        best_round=295  val AP=0.88721  test AP=0.17885  test AUC=0.8924  alerts=36
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65944  AUC=0.9291
      round   50  λ=0.0500  ρ=0.85  val AP=0.80063  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85627  AUC=0.9628
      round  100  λ=0.0500  ρ=0.85  val AP=0.87045  AUC=0.9651
      round  125  λ=0.0500  ρ=0.85  val AP=0.87825  AUC=0.9662
      round  150  λ=0.0500  ρ=0.85  val AP=0.88117  AUC=0.9663
      round  175  λ=0.0500  ρ=0.85  val AP=0.88354  AUC=0.9667
      round  200  λ=0.0500  ρ=0.85  val AP=0.88507  AUC=0.9671
      round  225  λ=0.0500  ρ=0.85  val AP=0.88645  AUC=0.9675
      round  250  λ=0.0500  ρ=0.85  val AP=0.88770  AUC=0.9676
      round  275  λ=0.0500  ρ=0.85  val AP=0.88829  AUC=0.9675
      round  300  λ=0.0500  ρ=0.85  val AP=0.88854  AUC=0.9670
        bootstrap AP 95% CI = [0.1441, 0.2368]
        best_round=291  val AP=0.88854  test AP=0.18443  test AUC=0.9082  alerts=31
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.62684  AUC=0.9260
      round   50  λ=0.0500  ρ=0.85  val AP=0.81582  AUC=0.9560
      round   75  λ=0.0500  ρ=0.85  val AP=0.86577  AUC=0.9645
      round  100  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9666
      round  125  λ=0.0500  ρ=0.85  val AP=0.88361  AUC=0.9674
      round  150  λ=0.0500  ρ=0.85  val AP=0.88541  AUC=0.9676
      round  175  λ=0.0500  ρ=0.85  val AP=0.88755  AUC=0.9678
      round  200  λ=0.0500  ρ=0.85  val AP=0.88911  AUC=0.9682
      round  225  λ=0.0500  ρ=0.85  val AP=0.89000  AUC=0.9682
      round  250  λ=0.0500  ρ=0.85  val AP=0.89058  AUC=0.9680
      round  275  λ=0.0500  ρ=0.85  val AP=0.89104  AUC=0.9678
      round  300  λ=0.0500  ρ=0.85  val AP=0.89116  AUC=0.9671
        bootstrap AP 95% CI = [0.1410, 0.2281]
        best_round=299  val AP=0.89116  test AP=0.18053  test AUC=0.9034  alerts=19
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65488  AUC=0.9289
      round   50  λ=0.0500  ρ=0.85  val AP=0.79854  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85259  AUC=0.9623
      round  100  λ=0.0500  ρ=0.85  val AP=0.87026  AUC=0.9642
      round  125  λ=0.0500  ρ=0.85  val AP=0.87581  AUC=0.9648
      round  150  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9652
      round  175  λ=0.0500  ρ=0.85  val AP=0.88032  AUC=0.9652
      round  200  λ=0.0500  ρ=0.85  val AP=0.88125  AUC=0.9653
      round  225  λ=0.0500  ρ=0.85  val AP=0.88318  AUC=0.9656
      round  250  λ=0.0500  ρ=0.85  val AP=0.88451  AUC=0.9655
      round  275  λ=0.0500  ρ=0.85  val AP=0.88550  AUC=0.9653
      round  300  λ=0.0500  ρ=0.85  val AP=0.88551  AUC=0.9648
        bootstrap AP 95% CI = [0.1609, 0.2689]
        best_round=279  val AP=0.88551  test AP=0.20851  test AUC=0.9087  alerts=45
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95707  AUC=0.9918
      round   50  λ=0.0000  ρ=0.85  val AP=0.97116  AUC=0.9948
      round   75  λ=0.0000  ρ=0.85  val AP=0.97751  AUC=0.9961
      round  100  λ=0.0000  ρ=0.85  val AP=0.98038  AUC=0.9967
      round  125  λ=0.0000  ρ=0.85  val AP=0.98228  AUC=0.9970
      round  150  λ=0.0000  ρ=0.85  val AP=0.98375  AUC=0.9973
      round  175  λ=0.0000  ρ=0.85  val AP=0.98472  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98546  AUC=0.9977
      round  225  λ=0.0000  ρ=0.85  val AP=0.98605  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98674  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98719  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98781  AUC=0.9982
        bootstrap AP 95% CI = [0.9666, 0.9823]
        best_round=298  val AP=0.98781  test AP=0.97481  test AUC=0.9945  alerts=634
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95501  AUC=0.9921
      round   50  λ=0.0000  ρ=0.85  val AP=0.97210  AUC=0.9952
      round   75  λ=0.0000  ρ=0.85  val AP=0.97937  AUC=0.9965
      round  100  λ=0.0000  ρ=0.85  val AP=0.98261  AUC=0.9970
      round  125  λ=0.0000  ρ=0.85  val AP=0.98429  AUC=0.9973
      round  150  λ=0.0000  ρ=0.85  val AP=0.98539  AUC=0.9975
      round  175  λ=0.0000  ρ=0.85  val AP=0.98599  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98654  AUC=0.9978
      round  225  λ=0.0000  ρ=0.85  val AP=0.98699  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98746  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98803  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98857  AUC=0.9982
        bootstrap AP 95% CI = [0.9692, 0.9843]
        best_round=299  val AP=0.98857  test AP=0.97699  test AUC=0.9949  alerts=638
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95583  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97289  AUC=0.9952
      round   75  λ=0.0500  ρ=0.85  val AP=0.97880  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98089  AUC=0.9966
      round  125  λ=0.0500  ρ=0.85  val AP=0.98258  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98354  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98458  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98573  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98648  AUC=0.9978
      round  250  λ=0.0500  ρ=0.85  val AP=0.98738  AUC=0.9980
      round  275  λ=0.0500  ρ=0.85  val AP=0.98791  AUC=0.9981
      round  300  λ=0.0500  ρ=0.85  val AP=0.98832  AUC=0.9982
        bootstrap AP 95% CI = [0.9660, 0.9826]
        best_round=299  val AP=0.98832  test AP=0.97466  test AUC=0.9938  alerts=637
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95669  AUC=0.9920
      round   50  λ=0.0500  ρ=0.85  val AP=0.97326  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97834  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98093  AUC=0.9967
      round  125  λ=0.0500  ρ=0.85  val AP=0.98256  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98396  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98473  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98546  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98601  AUC=0.9976
      round  250  λ=0.0500  ρ=0.85  val AP=0.98669  AUC=0.9978
      round  275  λ=0.0500  ρ=0.85  val AP=0.98720  AUC=0.9979
      round  300  λ=0.0500  ρ=0.85  val AP=0.98758  AUC=0.9980
        bootstrap AP 95% CI = [0.9648, 0.9819]
        best_round=297  val AP=0.98758  test AP=0.97354  test AUC=0.9936  alerts=621
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95503  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97313  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97916  AUC=0.9962
      round  100  λ=0.0500  ρ=0.85  val AP=0.98086  AUC=0.9965
      round  125  λ=0.0500  ρ=0.85  val AP=0.98179  AUC=0.9966
      round  150  λ=0.0500  ρ=0.85  val AP=0.98246  AUC=0.9967
      round  175  λ=0.0500  ρ=0.85  val AP=0.98282  AUC=0.9967
      round  200  λ=0.0500  ρ=0.85  val AP=0.98355  AUC=0.9969
      round  225  λ=0.0500  ρ=0.85  val AP=0.98410  AUC=0.9970
      round  250  λ=0.0500  ρ=0.85  val AP=0.98478  AUC=0.9971
      round  275  λ=0.0500  ρ=0.85  val AP=0.98525  AUC=0.9972
      round  300  λ=0.0500  ρ=0.85  val AP=0.98559  AUC=0.9973
        bootstrap AP 95% CI = [0.9642, 0.9815]
        best_round=298  val AP=0.98559  test AP=0.97337  test AUC=0.9937  alerts=628
[3/3] 方向性驗收
      ✓ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(11944, 25)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.90938  AUC=0.9901
      round   50  λ=0.0000  ρ=0.85  val AP=0.91547  AUC=0.9913
        bootstrap AP 95% CI = [0.8775, 0.9363]
        best_round=35  val AP=0.91523  test AP=0.89266  test AUC=0.9873  alerts=270
  [wo_laplacian] X_aug=(11944, 32)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.91670  AUC=0.9910
      round   50  λ=0.0000  ρ=0.85  val AP=0.91650  AUC=0.9918
      round   75  λ=0.0000  ρ=0.85  val AP=0.94198  AUC=0.9921
        bootstrap AP 95% CI = [0.8865, 0.9407]
        best_round=54  val AP=0.94141  test AP=0.91806  test AUC=0.9867  alerts=264
  [wo_signs] X_aug=(11944, 32)  operator=unsigned  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91892  AUC=0.9919
      round   50  λ=0.0500  ρ=0.85  val AP=0.91558  AUC=0.9906
        bootstrap AP 95% CI = [0.8781, 0.9326]
        best_round=35  val AP=0.91271  test AP=0.90784  test AUC=0.9851  alerts=265
  [wo_mu] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91211  AUC=0.9909
      round   50  λ=0.0500  ρ=0.85  val AP=0.93869  AUC=0.9916
      round   75  λ=0.0500  ρ=0.85  val AP=0.93297  AUC=0.9911
        bootstrap AP 95% CI = [0.8667, 0.9309]
        best_round=47  val AP=0.93274  test AP=0.89074  test AUC=0.9795  alerts=275
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91773  AUC=0.9917
      round   50  λ=0.0500  ρ=0.85  val AP=0.93935  AUC=0.9922
      round   75  λ=0.0500  ρ=0.85  val AP=0.93866  AUC=0.9920
        bootstrap AP 95% CI = [0.8822, 0.9392]
        best_round=54  val AP=0.93930  test AP=0.91384  test AUC=0.9872  alerts=262
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(45954, 32)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.54349  AUC=0.8605
      round   50  λ=0.0000  ρ=0.85  val AP=0.60532  AUC=0.8744
      round   75  λ=0.0000  ρ=0.85  val AP=0.63002  AUC=0.8810
      round  100  λ=0.0000  ρ=0.85  val AP=0.65084  AUC=0.8863
      round  125  λ=0.0000  ρ=0.85  val AP=0.66339  AUC=0.8910
      round  150  λ=0.0000  ρ=0.85  val AP=0.67508  AUC=0.8943
      round  175  λ=0.0000  ρ=0.85  val AP=0.68845  AUC=0.8985
      round  200  λ=0.0000  ρ=0.85  val AP=0.69529  AUC=0.9010
      round  225  λ=0.0000  ρ=0.85  val AP=0.70179  AUC=0.9036
      round  250  λ=0.0000  ρ=0.85  val AP=0.70754  AUC=0.9053
      round  275  λ=0.0000  ρ=0.85  val AP=0.71611  AUC=0.9080
      round  300  λ=0.0000  ρ=0.85  val AP=0.72071  AUC=0.9097
        bootstrap AP 95% CI = [0.7131, 0.7462]
        best_round=299  val AP=0.72071  test AP=0.72994  test AUC=0.9145  alerts=2,963
  [wo_laplacian] X_aug=(45954, 39)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.59024  AUC=0.8725
      round   50  λ=0.0000  ρ=0.85  val AP=0.62752  AUC=0.8852
      round   75  λ=0.0000  ρ=0.85  val AP=0.64529  AUC=0.8905
      round  100  λ=0.0000  ρ=0.85  val AP=0.66547  AUC=0.8964
      round  125  λ=0.0000  ρ=0.85  val AP=0.67779  AUC=0.9006
      round  150  λ=0.0000  ρ=0.85  val AP=0.68573  AUC=0.9029
      round  175  λ=0.0000  ρ=0.85  val AP=0.69734  AUC=0.9064
      round  200  λ=0.0000  ρ=0.85  val AP=0.70729  AUC=0.9098
      round  225  λ=0.0000  ρ=0.85  val AP=0.71597  AUC=0.9123
      round  250  λ=0.0000  ρ=0.85  val AP=0.72420  AUC=0.9147
      round  275  λ=0.0000  ρ=0.85  val AP=0.73073  AUC=0.9169
      round  300  λ=0.0000  ρ=0.85  val AP=0.73762  AUC=0.9191
        bootstrap AP 95% CI = [0.7245, 0.7560]
        best_round=299  val AP=0.73762  test AP=0.74100  test AUC=0.9211  alerts=2,711
  [wo_signs] X_aug=(45954, 39)  operator=unsigned  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59229  AUC=0.8729
      round   50  λ=0.0500  ρ=0.85  val AP=0.63692  AUC=0.8878
      round   75  λ=0.0500  ρ=0.85  val AP=0.65563  AUC=0.8939
      round  100  λ=0.0500  ρ=0.85  val AP=0.66831  AUC=0.8974
      round  125  λ=0.0500  ρ=0.85  val AP=0.68161  AUC=0.9006
      round  150  λ=0.0500  ρ=0.85  val AP=0.69042  AUC=0.9032
      round  175  λ=0.0500  ρ=0.85  val AP=0.70130  AUC=0.9068
      round  200  λ=0.0500  ρ=0.85  val AP=0.71119  AUC=0.9103
      round  225  λ=0.0500  ρ=0.85  val AP=0.71870  AUC=0.9131
      round  250  λ=0.0500  ρ=0.85  val AP=0.72622  AUC=0.9158
      round  275  λ=0.0500  ρ=0.85  val AP=0.73457  AUC=0.9186
      round  300  λ=0.0500  ρ=0.85  val AP=0.74155  AUC=0.9209
        bootstrap AP 95% CI = [0.7274, 0.7594]
        best_round=299  val AP=0.74155  test AP=0.74396  test AUC=0.9233  alerts=2,629
  [wo_mu] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59143  AUC=0.8722
      round   50  λ=0.0500  ρ=0.85  val AP=0.62215  AUC=0.8844
      round   75  λ=0.0500  ρ=0.85  val AP=0.64358  AUC=0.8906
      round  100  λ=0.0500  ρ=0.85  val AP=0.66772  AUC=0.8967
      round  125  λ=0.0500  ρ=0.85  val AP=0.67928  AUC=0.9005
      round  150  λ=0.0500  ρ=0.85  val AP=0.69123  AUC=0.9041
      round  175  λ=0.0500  ρ=0.85  val AP=0.70141  AUC=0.9073
      round  200  λ=0.0500  ρ=0.85  val AP=0.71280  AUC=0.9112
      round  225  λ=0.0500  ρ=0.85  val AP=0.72053  AUC=0.9134
      round  250  λ=0.0500  ρ=0.85  val AP=0.72788  AUC=0.9160
      round  275  λ=0.0500  ρ=0.85  val AP=0.73565  AUC=0.9189
      round  300  λ=0.0500  ρ=0.85  val AP=0.74189  AUC=0.9211
        bootstrap AP 95% CI = [0.7335, 0.7649]
        best_round=299  val AP=0.74189  test AP=0.75016  test AUC=0.9237  alerts=2,644
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59295  AUC=0.8733
      round   50  λ=0.0500  ρ=0.85  val AP=0.64103  AUC=0.8861
      round   75  λ=0.0500  ρ=0.85  val AP=0.64946  AUC=0.8876
      round  100  λ=0.0500  ρ=0.85  val AP=0.66168  AUC=0.8897
      round  125  λ=0.0500  ρ=0.85  val AP=0.67379  AUC=0.8928
      round  150  λ=0.0500  ρ=0.85  val AP=0.68362  AUC=0.8951
      round  175  λ=0.0500  ρ=0.85  val AP=0.69762  AUC=0.8988
      round  200  λ=0.0500  ρ=0.85  val AP=0.70663  AUC=0.9013
      round  225  λ=0.0500  ρ=0.85  val AP=0.71184  AUC=0.9025
      round  250  λ=0.0500  ρ=0.85  val AP=0.71784  AUC=0.9044
      round  275  λ=0.0500  ρ=0.85  val AP=0.72278  AUC=0.9060
      round  300  λ=0.0500  ρ=0.85  val AP=0.72908  AUC=0.9079
        bootstrap AP 95% CI = [0.7176, 0.7482]
        best_round=299  val AP=0.72908  test AP=0.73408  test AUC=0.9135  alerts=2,661
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/yelpchi/random/training_report.json

-m graph.run_descriptors --dataset $ds --protocol random
done
==========================================================================
  DSGLRGBoost Descriptors — dgraphfin  [oot]
==========================================================================
[1/4] 載入：N=3,700,550  F=17  V_train=759,964  snapshot_policy=pit
      train  nnz= 1,915,831  φ7 分母為零 79.74%  非零比例 min=0.0018
      val    nnz= 2,857,966  φ7 分母為零 74.36%  非零比例 min=0.0019
      test   nnz= 4,300,999  φ7 分母為零 67.55%  非零比例 min=0.0020
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：False  （pit 協定下預期為 False）
      (c) φ7 分母為零：train=79.74%  val=74.36%  test=67.55%
[3/4] X_aug = [X ‖ Φ]：17 + 7 = 24 維
      關係型別稽核：各型別負邊比例 0.2783 ~ 0.2922（range=0.0139）
[4/4] 輸出：
      train    data/graph/dgraphfin/oot/descriptors/train.npz
      val      data/graph/dgraphfin/oot/descriptors/val.npz
      test     data/graph/dgraphfin/oot/descriptors/test.npz
      report   data/graph/dgraphfin/oot/descriptor_report.json

耗時 9.88s

==========================================================================
  DSGLRGBoost Descriptors — dgraphfin  [random]
==========================================================================
[1/4] 載入：N=3,700,550  F=17  V_train=857,920  snapshot_policy=full
      train  nnz= 4,300,999  φ7 分母為零 66.52%  非零比例 min=0.0022
      val    nnz= 4,300,999  φ7 分母為零 66.52%  非零比例 min=0.0022
      test   nnz= 4,300,999  φ7 分母為零 66.52%  非零比例 min=0.0022
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=66.52%  val=66.52%  test=66.52%
[3/4] X_aug = [X ‖ Φ]：17 + 7 = 24 維
      關係型別稽核：各型別負邊比例 0.2689 ~ 0.2755（range=0.0067）
[4/4] 輸出：
      train    data/graph/dgraphfin/random/descriptors/train.npz
      val      data/graph/dgraphfin/random/descriptors/val.npz
      test     data/graph/dgraphfin/random/descriptors/test.npz
      report   data/graph/dgraphfin/random/descriptor_report.json

耗時 11.68s

==========================================================================
  DSGLRGBoost Descriptors — elliptic  [oot]
==========================================================================
[1/4] 載入：N=203,769  F=182  V_train=31,294  snapshot_policy=pit
      train  nnz=   174,856  φ7 分母為零 88.90%  非零比例 min=0.0065
      val    nnz=   206,646  φ7 分母為零 88.90%  非零比例 min=0.0065
      test   nnz=   234,355  φ7 分母為零 88.90%  非零比例 min=0.0065
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：False  （pit 協定下預期為 False）
      (c) φ7 分母為零：train=88.90%  val=88.90%  test=88.90%
[3/4] X_aug = [X ‖ Φ]：182 + 7 = 189 維
      關係型別稽核：各型別負邊比例 0.1750 ~ 0.1750（range=0.0000）
[4/4] 輸出：
      train    data/graph/elliptic/oot/descriptors/train.npz
      val      data/graph/elliptic/oot/descriptors/val.npz
      test     data/graph/elliptic/oot/descriptors/test.npz
      report   data/graph/elliptic/oot/descriptor_report.json

耗時 1.61s

==========================================================================
  DSGLRGBoost Descriptors — elliptic  [random]
==========================================================================
[1/4] 載入：N=203,769  F=182  V_train=32,595  snapshot_policy=full
      train  nnz=   234,355  φ7 分母為零 87.66%  非零比例 min=0.0060
      val    nnz=   234,355  φ7 分母為零 87.66%  非零比例 min=0.0060
      test   nnz=   234,355  φ7 分母為零 87.66%  非零比例 min=0.0060
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=87.66%  val=87.66%  test=87.66%
[3/4] X_aug = [X ‖ Φ]：182 + 7 = 189 維
      關係型別稽核：各型別負邊比例 0.1804 ~ 0.1804（range=0.0000）
[4/4] 輸出：
      train    data/graph/elliptic/random/descriptors/train.npz
      val      data/graph/elliptic/random/descriptors/val.npz
      test     data/graph/elliptic/random/descriptors/test.npz
      report   data/graph/elliptic/random/descriptor_report.json

耗時 1.71s

==========================================================================
  DSGLRGBoost Descriptors — amazon  [random]
==========================================================================
[1/4] 載入：N=11,944  F=25  V_train=4,777  snapshot_policy=full
      train  nnz=10,845,414  φ7 分母為零 0.00%  非零比例 min=0.9252
      val    nnz=10,845,414  φ7 分母為零 0.00%  非零比例 min=0.9252
      test   nnz=10,845,414  φ7 分母為零 0.00%  非零比例 min=0.9252
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=0.00%  val=0.00%  test=0.00%
[3/4] X_aug = [X ‖ Φ]：25 + 7 = 32 維
[4/4] 輸出：
      train    data/graph/amazon/random/descriptors/train.npz
      val      data/graph/amazon/random/descriptors/val.npz
      test     data/graph/amazon/random/descriptors/test.npz
      report   data/graph/amazon/random/descriptor_report.json

耗時 14.49s

==========================================================================
  DSGLRGBoost Descriptors — yelpchi  [random]
==========================================================================
[1/4] 載入：N=45,954  F=32  V_train=18,382  snapshot_policy=full
      train  nnz= 7,693,958  φ7 分母為零 0.18%  非零比例 min=0.9505
      val    nnz= 7,693,958  φ7 分母為零 0.18%  非零比例 min=0.9505
      test   nnz= 7,693,958  φ7 分母為零 0.18%  非零比例 min=0.9505
[2/4] 檢查
      (a) 描述子非退化：PASS
      (b) phase 不變性：True  （full 協定下預期為 True）
          [注意] 本協定為 transductive，描述子不具時間資訊；論文中凡涉及『拓撲隨時間演化』的敘述皆不適用於此欄。
      (c) φ7 分母為零：train=0.18%  val=0.18%  test=0.18%
[3/4] X_aug = [X ‖ Φ]：32 + 7 = 39 維
[4/4] 輸出：
      train    data/graph/yelpchi/random/descriptors/train.npz
      val      data/graph/yelpchi/random/descriptors/val.npz
      test     data/graph/yelpchi/random/descriptors/test.npz
      report   data/graph/yelpchi/random/descriptor_report.json

耗時 10.61s

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m model.run_train --dataset $ds --protocol $p --arm all
  done
done
for ds in amazon yelpchi; do
  python -m model.run_train --dataset $ds --protocol random --arm all
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03129  AUC=0.7319
      round   75  λ=0.0500  ρ=0.85  val AP=0.03101  AUC=0.7198
      round  100  λ=0.0500  ρ=0.85  val AP=0.03128  AUC=0.7137
      round  125  λ=0.0500  ρ=0.85  val AP=0.03130  AUC=0.7139
      round  150  λ=0.0500  ρ=0.85  val AP=0.03172  AUC=0.7172
      round  175  λ=0.0500  ρ=0.85  val AP=0.03227  AUC=0.7227
      round  200  λ=0.0500  ρ=0.85  val AP=0.03299  AUC=0.7289
      round  225  λ=0.0500  ρ=0.85  val AP=0.03367  AUC=0.7346
      round  250  λ=0.0500  ρ=0.85  val AP=0.03407  AUC=0.7399
      round  275  λ=0.0500  ρ=0.85  val AP=0.03444  AUC=0.7442
      round  300  λ=0.0500  ρ=0.85  val AP=0.03474  AUC=0.7477
      round  325  λ=0.0500  ρ=0.85  val AP=0.03492  AUC=0.7503
      round  350  λ=0.0500  ρ=0.85  val AP=0.03497  AUC=0.7522
      round  375  λ=0.0500  ρ=0.85  val AP=0.03506  AUC=0.7535
      round  400  λ=0.0500  ρ=0.85  val AP=0.03505  AUC=0.7544
        bootstrap AP 95% CI = [0.0323, 0.0371]
        best_round=366  val AP=0.03505  test AP=0.03462  test AUC=0.7398  alerts=16,799
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.02884  AUC=0.7029
        bootstrap AP 95% CI = [0.0240, 0.0273]
        best_round=33  val AP=0.02508  test AP=0.02546  test AUC=0.6659  alerts=30,432
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla', 'wo_laplacian']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.02644  AUC=0.7168
      round   75  λ=0.0000  ρ=0.85  val AP=0.02708  AUC=0.7185
      round  100  λ=0.0000  ρ=0.85  val AP=0.02879  AUC=0.7205
      round  125  λ=0.0000  ρ=0.85  val AP=0.02905  AUC=0.7216
      round  150  λ=0.0000  ρ=0.85  val AP=0.02902  AUC=0.7224
      round  175  λ=0.0000  ρ=0.85  val AP=0.02908  AUC=0.7233
        bootstrap AP 95% CI = [0.0272, 0.0331]
        best_round=157  val AP=0.02899  test AP=0.02917  test AUC=0.7235  alerts=16,810
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.03469  AUC=0.7653
      round   75  λ=0.0000  ρ=0.85  val AP=0.03581  AUC=0.7706
      round  100  λ=0.0000  ρ=0.85  val AP=0.03658  AUC=0.7728
      round  125  λ=0.0000  ρ=0.85  val AP=0.03708  AUC=0.7740
      round  150  λ=0.0000  ρ=0.85  val AP=0.03762  AUC=0.7754
      round  175  λ=0.0000  ρ=0.85  val AP=0.03824  AUC=0.7766
      round  200  λ=0.0000  ρ=0.85  val AP=0.03903  AUC=0.7775
      round  225  λ=0.0000  ρ=0.85  val AP=0.03948  AUC=0.7781
      round  250  λ=0.0000  ρ=0.85  val AP=0.03975  AUC=0.7783
      round  275  λ=0.0000  ρ=0.85  val AP=0.04002  AUC=0.7787
      round  300  λ=0.0000  ρ=0.85  val AP=0.04017  AUC=0.7790
      round  325  λ=0.0000  ρ=0.85  val AP=0.04022  AUC=0.7791
      round  350  λ=0.0000  ρ=0.85  val AP=0.04032  AUC=0.7792
      round  375  λ=0.0000  ρ=0.85  val AP=0.04031  AUC=0.7794
        bootstrap AP 95% CI = [0.0367, 0.0432]
        best_round=345  val AP=0.04032  test AP=0.03954  test AUC=0.7769  alerts=12,325
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03354  AUC=0.7584
      round   75  λ=0.0500  ρ=0.85  val AP=0.03305  AUC=0.7527
        bootstrap AP 95% CI = [0.0306, 0.0352]
        best_round=49  val AP=0.03299  test AP=0.03263  test AUC=0.7473  alerts=16,780
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03266  AUC=0.7514
        bootstrap AP 95% CI = [0.0296, 0.0341]
        best_round=32  val AP=0.03135  test AP=0.03173  test AUC=0.7363  alerts=20,226
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03197  AUC=0.7496
        bootstrap AP 95% CI = [0.0291, 0.0335]
        best_round=32  val AP=0.03115  test AP=0.03066  test AUC=0.7165  alerts=26,693
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.70467  AUC=0.9337
      round   50  λ=0.0000  ρ=0.85  val AP=0.62546  AUC=0.9391
      round   75  λ=0.0000  ρ=0.85  val AP=0.78534  AUC=0.9576
      round  100  λ=0.0000  ρ=0.85  val AP=0.84152  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86589  AUC=0.9660
      round  150  λ=0.0000  ρ=0.85  val AP=0.87716  AUC=0.9670
      round  175  λ=0.0000  ρ=0.85  val AP=0.88109  AUC=0.9670
      round  200  λ=0.0000  ρ=0.85  val AP=0.88341  AUC=0.9672
      round  225  λ=0.0000  ρ=0.85  val AP=0.88415  AUC=0.9672
      round  250  λ=0.0000  ρ=0.85  val AP=0.88465  AUC=0.9671
        bootstrap AP 95% CI = [0.0925, 0.1546]
        best_round=241  val AP=0.88477  test AP=0.11935  test AUC=0.8669  alerts=68
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.69079  AUC=0.9324
      round   50  λ=0.0000  ρ=0.85  val AP=0.72937  AUC=0.9475
      round   75  λ=0.0000  ρ=0.85  val AP=0.81434  AUC=0.9591
      round  100  λ=0.0000  ρ=0.85  val AP=0.85379  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86838  AUC=0.9652
      round  150  λ=0.0000  ρ=0.85  val AP=0.87986  AUC=0.9665
      round  175  λ=0.0000  ρ=0.85  val AP=0.88264  AUC=0.9669
      round  200  λ=0.0000  ρ=0.85  val AP=0.88453  AUC=0.9669
      round  225  λ=0.0000  ρ=0.85  val AP=0.88505  AUC=0.9671
      round  250  λ=0.0000  ρ=0.85  val AP=0.88583  AUC=0.9671
      round  275  λ=0.0000  ρ=0.85  val AP=0.88671  AUC=0.9668
      round  300  λ=0.0000  ρ=0.85  val AP=0.88721  AUC=0.9665
        bootstrap AP 95% CI = [0.1384, 0.2352]
        best_round=295  val AP=0.88721  test AP=0.17885  test AUC=0.8924  alerts=36
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65944  AUC=0.9291
      round   50  λ=0.0500  ρ=0.85  val AP=0.80063  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85627  AUC=0.9628
      round  100  λ=0.0500  ρ=0.85  val AP=0.87045  AUC=0.9651
      round  125  λ=0.0500  ρ=0.85  val AP=0.87825  AUC=0.9662
      round  150  λ=0.0500  ρ=0.85  val AP=0.88117  AUC=0.9663
      round  175  λ=0.0500  ρ=0.85  val AP=0.88354  AUC=0.9667
      round  200  λ=0.0500  ρ=0.85  val AP=0.88507  AUC=0.9671
      round  225  λ=0.0500  ρ=0.85  val AP=0.88645  AUC=0.9675
      round  250  λ=0.0500  ρ=0.85  val AP=0.88770  AUC=0.9676
      round  275  λ=0.0500  ρ=0.85  val AP=0.88829  AUC=0.9675
      round  300  λ=0.0500  ρ=0.85  val AP=0.88854  AUC=0.9670
        bootstrap AP 95% CI = [0.1441, 0.2368]
        best_round=291  val AP=0.88854  test AP=0.18443  test AUC=0.9082  alerts=31
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.62684  AUC=0.9260
      round   50  λ=0.0500  ρ=0.85  val AP=0.81582  AUC=0.9560
      round   75  λ=0.0500  ρ=0.85  val AP=0.86577  AUC=0.9645
      round  100  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9666
      round  125  λ=0.0500  ρ=0.85  val AP=0.88361  AUC=0.9674
      round  150  λ=0.0500  ρ=0.85  val AP=0.88541  AUC=0.9676
      round  175  λ=0.0500  ρ=0.85  val AP=0.88755  AUC=0.9678
      round  200  λ=0.0500  ρ=0.85  val AP=0.88911  AUC=0.9682
      round  225  λ=0.0500  ρ=0.85  val AP=0.89000  AUC=0.9682
      round  250  λ=0.0500  ρ=0.85  val AP=0.89058  AUC=0.9680
      round  275  λ=0.0500  ρ=0.85  val AP=0.89104  AUC=0.9678
      round  300  λ=0.0500  ρ=0.85  val AP=0.89116  AUC=0.9671
        bootstrap AP 95% CI = [0.1410, 0.2281]
        best_round=299  val AP=0.89116  test AP=0.18053  test AUC=0.9034  alerts=19
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65488  AUC=0.9289
      round   50  λ=0.0500  ρ=0.85  val AP=0.79854  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85259  AUC=0.9623
      round  100  λ=0.0500  ρ=0.85  val AP=0.87026  AUC=0.9642
      round  125  λ=0.0500  ρ=0.85  val AP=0.87581  AUC=0.9648
      round  150  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9652
      round  175  λ=0.0500  ρ=0.85  val AP=0.88032  AUC=0.9652
      round  200  λ=0.0500  ρ=0.85  val AP=0.88125  AUC=0.9653
      round  225  λ=0.0500  ρ=0.85  val AP=0.88318  AUC=0.9656
      round  250  λ=0.0500  ρ=0.85  val AP=0.88451  AUC=0.9655
      round  275  λ=0.0500  ρ=0.85  val AP=0.88550  AUC=0.9653
      round  300  λ=0.0500  ρ=0.85  val AP=0.88551  AUC=0.9648
        bootstrap AP 95% CI = [0.1609, 0.2689]
        best_round=279  val AP=0.88551  test AP=0.20851  test AUC=0.9087  alerts=45
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95707  AUC=0.9918
      round   50  λ=0.0000  ρ=0.85  val AP=0.97116  AUC=0.9948
      round   75  λ=0.0000  ρ=0.85  val AP=0.97751  AUC=0.9961
      round  100  λ=0.0000  ρ=0.85  val AP=0.98038  AUC=0.9967
      round  125  λ=0.0000  ρ=0.85  val AP=0.98228  AUC=0.9970
      round  150  λ=0.0000  ρ=0.85  val AP=0.98375  AUC=0.9973
      round  175  λ=0.0000  ρ=0.85  val AP=0.98472  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98546  AUC=0.9977
      round  225  λ=0.0000  ρ=0.85  val AP=0.98605  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98674  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98719  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98781  AUC=0.9982
        bootstrap AP 95% CI = [0.9666, 0.9823]
        best_round=298  val AP=0.98781  test AP=0.97481  test AUC=0.9945  alerts=634
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95501  AUC=0.9921
      round   50  λ=0.0000  ρ=0.85  val AP=0.97210  AUC=0.9952
      round   75  λ=0.0000  ρ=0.85  val AP=0.97937  AUC=0.9965
      round  100  λ=0.0000  ρ=0.85  val AP=0.98261  AUC=0.9970
      round  125  λ=0.0000  ρ=0.85  val AP=0.98429  AUC=0.9973
      round  150  λ=0.0000  ρ=0.85  val AP=0.98539  AUC=0.9975
      round  175  λ=0.0000  ρ=0.85  val AP=0.98599  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98654  AUC=0.9978
      round  225  λ=0.0000  ρ=0.85  val AP=0.98699  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98746  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98803  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98857  AUC=0.9982
        bootstrap AP 95% CI = [0.9692, 0.9843]
        best_round=299  val AP=0.98857  test AP=0.97699  test AUC=0.9949  alerts=638
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95583  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97289  AUC=0.9952
      round   75  λ=0.0500  ρ=0.85  val AP=0.97880  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98089  AUC=0.9966
      round  125  λ=0.0500  ρ=0.85  val AP=0.98258  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98354  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98458  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98573  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98648  AUC=0.9978
      round  250  λ=0.0500  ρ=0.85  val AP=0.98738  AUC=0.9980
      round  275  λ=0.0500  ρ=0.85  val AP=0.98791  AUC=0.9981
      round  300  λ=0.0500  ρ=0.85  val AP=0.98832  AUC=0.9982
        bootstrap AP 95% CI = [0.9660, 0.9826]
        best_round=299  val AP=0.98832  test AP=0.97466  test AUC=0.9938  alerts=637
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95669  AUC=0.9920
      round   50  λ=0.0500  ρ=0.85  val AP=0.97326  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97834  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98093  AUC=0.9967
      round  125  λ=0.0500  ρ=0.85  val AP=0.98256  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98396  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98473  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98546  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98601  AUC=0.9976
      round  250  λ=0.0500  ρ=0.85  val AP=0.98669  AUC=0.9978
      round  275  λ=0.0500  ρ=0.85  val AP=0.98720  AUC=0.9979
      round  300  λ=0.0500  ρ=0.85  val AP=0.98758  AUC=0.9980
        bootstrap AP 95% CI = [0.9648, 0.9819]
        best_round=297  val AP=0.98758  test AP=0.97354  test AUC=0.9936  alerts=621
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95503  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97313  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97916  AUC=0.9962
      round  100  λ=0.0500  ρ=0.85  val AP=0.98086  AUC=0.9965
      round  125  λ=0.0500  ρ=0.85  val AP=0.98179  AUC=0.9966
      round  150  λ=0.0500  ρ=0.85  val AP=0.98246  AUC=0.9967
      round  175  λ=0.0500  ρ=0.85  val AP=0.98282  AUC=0.9967
      round  200  λ=0.0500  ρ=0.85  val AP=0.98355  AUC=0.9969
      round  225  λ=0.0500  ρ=0.85  val AP=0.98410  AUC=0.9970
      round  250  λ=0.0500  ρ=0.85  val AP=0.98478  AUC=0.9971
      round  275  λ=0.0500  ρ=0.85  val AP=0.98525  AUC=0.9972
      round  300  λ=0.0500  ρ=0.85  val AP=0.98559  AUC=0.9973
        bootstrap AP 95% CI = [0.9642, 0.9815]
        best_round=298  val AP=0.98559  test AP=0.97337  test AUC=0.9937  alerts=628
[3/3] 方向性驗收
      ✓ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(11944, 25)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.90938  AUC=0.9901
      round   50  λ=0.0000  ρ=0.85  val AP=0.91547  AUC=0.9913
        bootstrap AP 95% CI = [0.8775, 0.9363]
        best_round=35  val AP=0.91523  test AP=0.89266  test AUC=0.9873  alerts=270
  [wo_laplacian] X_aug=(11944, 32)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.91670  AUC=0.9910
      round   50  λ=0.0000  ρ=0.85  val AP=0.91650  AUC=0.9918
      round   75  λ=0.0000  ρ=0.85  val AP=0.94198  AUC=0.9921
        bootstrap AP 95% CI = [0.8865, 0.9407]
        best_round=54  val AP=0.94141  test AP=0.91806  test AUC=0.9867  alerts=264
  [wo_signs] X_aug=(11944, 32)  operator=unsigned  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91892  AUC=0.9919
      round   50  λ=0.0500  ρ=0.85  val AP=0.91558  AUC=0.9906
        bootstrap AP 95% CI = [0.8781, 0.9326]
        best_round=35  val AP=0.91271  test AP=0.90784  test AUC=0.9851  alerts=265
  [wo_mu] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91211  AUC=0.9909
      round   50  λ=0.0500  ρ=0.85  val AP=0.93869  AUC=0.9916
      round   75  λ=0.0500  ρ=0.85  val AP=0.93297  AUC=0.9911
        bootstrap AP 95% CI = [0.8667, 0.9309]
        best_round=47  val AP=0.93274  test AP=0.89074  test AUC=0.9795  alerts=275
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91773  AUC=0.9917
      round   50  λ=0.0500  ρ=0.85  val AP=0.93935  AUC=0.9922
      round   75  λ=0.0500  ρ=0.85  val AP=0.93866  AUC=0.9920
        bootstrap AP 95% CI = [0.8822, 0.9392]
        best_round=54  val AP=0.93930  test AP=0.91384  test AUC=0.9872  alerts=262
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(45954, 32)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.54349  AUC=0.8605
      round   50  λ=0.0000  ρ=0.85  val AP=0.60532  AUC=0.8744
      round   75  λ=0.0000  ρ=0.85  val AP=0.63002  AUC=0.8810
      round  100  λ=0.0000  ρ=0.85  val AP=0.65084  AUC=0.8863
      round  125  λ=0.0000  ρ=0.85  val AP=0.66339  AUC=0.8910
      round  150  λ=0.0000  ρ=0.85  val AP=0.67508  AUC=0.8943
      round  175  λ=0.0000  ρ=0.85  val AP=0.68845  AUC=0.8985
      round  200  λ=0.0000  ρ=0.85  val AP=0.69529  AUC=0.9010
      round  225  λ=0.0000  ρ=0.85  val AP=0.70179  AUC=0.9036
      round  250  λ=0.0000  ρ=0.85  val AP=0.70754  AUC=0.9053
      round  275  λ=0.0000  ρ=0.85  val AP=0.71611  AUC=0.9080
      round  300  λ=0.0000  ρ=0.85  val AP=0.72071  AUC=0.9097
        bootstrap AP 95% CI = [0.7131, 0.7462]
        best_round=299  val AP=0.72071  test AP=0.72994  test AUC=0.9145  alerts=2,963
  [wo_laplacian] X_aug=(45954, 39)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.59024  AUC=0.8725
      round   50  λ=0.0000  ρ=0.85  val AP=0.62752  AUC=0.8852
      round   75  λ=0.0000  ρ=0.85  val AP=0.64529  AUC=0.8905
      round  100  λ=0.0000  ρ=0.85  val AP=0.66547  AUC=0.8964
      round  125  λ=0.0000  ρ=0.85  val AP=0.67779  AUC=0.9006
      round  150  λ=0.0000  ρ=0.85  val AP=0.68573  AUC=0.9029
      round  175  λ=0.0000  ρ=0.85  val AP=0.69734  AUC=0.9064
      round  200  λ=0.0000  ρ=0.85  val AP=0.70729  AUC=0.9098
      round  225  λ=0.0000  ρ=0.85  val AP=0.71597  AUC=0.9123
      round  250  λ=0.0000  ρ=0.85  val AP=0.72420  AUC=0.9147
      round  275  λ=0.0000  ρ=0.85  val AP=0.73073  AUC=0.9169
      round  300  λ=0.0000  ρ=0.85  val AP=0.73762  AUC=0.9191
        bootstrap AP 95% CI = [0.7245, 0.7560]
        best_round=299  val AP=0.73762  test AP=0.74100  test AUC=0.9211  alerts=2,711
  [wo_signs] X_aug=(45954, 39)  operator=unsigned  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59229  AUC=0.8729
      round   50  λ=0.0500  ρ=0.85  val AP=0.63692  AUC=0.8878
      round   75  λ=0.0500  ρ=0.85  val AP=0.65563  AUC=0.8939
      round  100  λ=0.0500  ρ=0.85  val AP=0.66831  AUC=0.8974
      round  125  λ=0.0500  ρ=0.85  val AP=0.68161  AUC=0.9006
      round  150  λ=0.0500  ρ=0.85  val AP=0.69042  AUC=0.9032
      round  175  λ=0.0500  ρ=0.85  val AP=0.70130  AUC=0.9068
      round  200  λ=0.0500  ρ=0.85  val AP=0.71119  AUC=0.9103
      round  225  λ=0.0500  ρ=0.85  val AP=0.71870  AUC=0.9131
      round  250  λ=0.0500  ρ=0.85  val AP=0.72622  AUC=0.9158
      round  275  λ=0.0500  ρ=0.85  val AP=0.73457  AUC=0.9186
      round  300  λ=0.0500  ρ=0.85  val AP=0.74155  AUC=0.9209
        bootstrap AP 95% CI = [0.7274, 0.7594]
        best_round=299  val AP=0.74155  test AP=0.74396  test AUC=0.9233  alerts=2,629
  [wo_mu] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59143  AUC=0.8722
      round   50  λ=0.0500  ρ=0.85  val AP=0.62215  AUC=0.8844
      round   75  λ=0.0500  ρ=0.85  val AP=0.64358  AUC=0.8906
      round  100  λ=0.0500  ρ=0.85  val AP=0.66772  AUC=0.8967
      round  125  λ=0.0500  ρ=0.85  val AP=0.67928  AUC=0.9005
      round  150  λ=0.0500  ρ=0.85  val AP=0.69123  AUC=0.9041
      round  175  λ=0.0500  ρ=0.85  val AP=0.70141  AUC=0.9073
      round  200  λ=0.0500  ρ=0.85  val AP=0.71280  AUC=0.9112
      round  225  λ=0.0500  ρ=0.85  val AP=0.72053  AUC=0.9134
      round  250  λ=0.0500  ρ=0.85  val AP=0.72788  AUC=0.9160
      round  275  λ=0.0500  ρ=0.85  val AP=0.73565  AUC=0.9189
      round  300  λ=0.0500  ρ=0.85  val AP=0.74189  AUC=0.9211
        bootstrap AP 95% CI = [0.7335, 0.7649]
        best_round=299  val AP=0.74189  test AP=0.75016  test AUC=0.9237  alerts=2,644
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59295  AUC=0.8733
      round   50  λ=0.0500  ρ=0.85  val AP=0.64103  AUC=0.8861
      round   75  λ=0.0500  ρ=0.85  val AP=0.64946  AUC=0.8876
      round  100  λ=0.0500  ρ=0.85  val AP=0.66168  AUC=0.8897
      round  125  λ=0.0500  ρ=0.85  val AP=0.67379  AUC=0.8928
      round  150  λ=0.0500  ρ=0.85  val AP=0.68362  AUC=0.8951
      round  175  λ=0.0500  ρ=0.85  val AP=0.69762  AUC=0.8988
      round  200  λ=0.0500  ρ=0.85  val AP=0.70663  AUC=0.9013
      round  225  λ=0.0500  ρ=0.85  val AP=0.71184  AUC=0.9025
      round  250  λ=0.0500  ρ=0.85  val AP=0.71784  AUC=0.9044
      round  275  λ=0.0500  ρ=0.85  val AP=0.72278  AUC=0.9060
      round  300  λ=0.0500  ρ=0.85  val AP=0.72908  AUC=0.9079
        bootstrap AP 95% CI = [0.7176, 0.7482]
        best_round=299  val AP=0.72908  test AP=0.73408  test AUC=0.9135  alerts=2,661
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/yelpchi/random/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for ds in dgraphfin elliptic; do
  for p in oot random; do
    python -m model.run_train --dataset $ds --protocol $p --arm all
  done
done
for ds in amazon yelpchi; do
  python -m model.run_train --dataset $ds --protocol random --arm all
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      [警告] 此 arm 退化：驗證 ROC-AUC 恰為 0.5、警示數等於全部測試節點（分數為常數）。模型未學到任何鑑別力，其數字不得進入比較表。最常見成因是早停在 focal loss 的校準高原上觸發 —— 請確認 min_rounds_before_early_stop 已涵蓋該高原。
        bootstrap AP 95% CI = [0.0139, 0.0155]
        best_round=0  val AP=0.01505  test AP=0.01812  test AUC=0.5000  alerts=161,891
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03129  AUC=0.7319
      round   75  λ=0.0500  ρ=0.85  val AP=0.03101  AUC=0.7198
      round  100  λ=0.0500  ρ=0.85  val AP=0.03128  AUC=0.7137
      round  125  λ=0.0500  ρ=0.85  val AP=0.03130  AUC=0.7139
      round  150  λ=0.0500  ρ=0.85  val AP=0.03172  AUC=0.7172
      round  175  λ=0.0500  ρ=0.85  val AP=0.03227  AUC=0.7227
      round  200  λ=0.0500  ρ=0.85  val AP=0.03299  AUC=0.7289
      round  225  λ=0.0500  ρ=0.85  val AP=0.03367  AUC=0.7346
      round  250  λ=0.0500  ρ=0.85  val AP=0.03407  AUC=0.7399
      round  275  λ=0.0500  ρ=0.85  val AP=0.03444  AUC=0.7442
      round  300  λ=0.0500  ρ=0.85  val AP=0.03474  AUC=0.7477
      round  325  λ=0.0500  ρ=0.85  val AP=0.03492  AUC=0.7503
      round  350  λ=0.0500  ρ=0.85  val AP=0.03497  AUC=0.7522
      round  375  λ=0.0500  ρ=0.85  val AP=0.03506  AUC=0.7535
      round  400  λ=0.0500  ρ=0.85  val AP=0.03505  AUC=0.7544
        bootstrap AP 95% CI = [0.0323, 0.0371]
        best_round=366  val AP=0.03505  test AP=0.03462  test AUC=0.7398  alerts=16,799
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.02884  AUC=0.7029
        bootstrap AP 95% CI = [0.0240, 0.0273]
        best_round=33  val AP=0.02508  test AP=0.02546  test AUC=0.6659  alerts=30,432
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      ! _degenerate_arms: 以下 arm 未學到任何鑑別力，其數字不得進入比較表
        → ['vanilla', 'wo_laplacian']
      ! signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ! laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [random]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.3571  L̃ nnz=11,695,070  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(3700550, 17)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.02644  AUC=0.7168
      round   75  λ=0.0000  ρ=0.85  val AP=0.02708  AUC=0.7185
      round  100  λ=0.0000  ρ=0.85  val AP=0.02879  AUC=0.7205
      round  125  λ=0.0000  ρ=0.85  val AP=0.02905  AUC=0.7216
      round  150  λ=0.0000  ρ=0.85  val AP=0.02902  AUC=0.7224
      round  175  λ=0.0000  ρ=0.85  val AP=0.02908  AUC=0.7233
        bootstrap AP 95% CI = [0.0272, 0.0331]
        best_round=157  val AP=0.02899  test AP=0.02917  test AUC=0.7235  alerts=16,810
  [wo_laplacian] X_aug=(3700550, 24)  operator=none  λ_base=0.0  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0000  ρ=0.85  val AP=0.03469  AUC=0.7653
      round   75  λ=0.0000  ρ=0.85  val AP=0.03581  AUC=0.7706
      round  100  λ=0.0000  ρ=0.85  val AP=0.03658  AUC=0.7728
      round  125  λ=0.0000  ρ=0.85  val AP=0.03708  AUC=0.7740
      round  150  λ=0.0000  ρ=0.85  val AP=0.03762  AUC=0.7754
      round  175  λ=0.0000  ρ=0.85  val AP=0.03824  AUC=0.7766
      round  200  λ=0.0000  ρ=0.85  val AP=0.03903  AUC=0.7775
      round  225  λ=0.0000  ρ=0.85  val AP=0.03948  AUC=0.7781
      round  250  λ=0.0000  ρ=0.85  val AP=0.03975  AUC=0.7783
      round  275  λ=0.0000  ρ=0.85  val AP=0.04002  AUC=0.7787
      round  300  λ=0.0000  ρ=0.85  val AP=0.04017  AUC=0.7790
      round  325  λ=0.0000  ρ=0.85  val AP=0.04022  AUC=0.7791
      round  350  λ=0.0000  ρ=0.85  val AP=0.04032  AUC=0.7792
      round  375  λ=0.0000  ρ=0.85  val AP=0.04031  AUC=0.7794
        bootstrap AP 95% CI = [0.0367, 0.0432]
        best_round=345  val AP=0.04032  test AP=0.03954  test AUC=0.7769  alerts=12,325
  [wo_signs] X_aug=(3700550, 24)  operator=unsigned  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03354  AUC=0.7584
      round   75  λ=0.0500  ρ=0.85  val AP=0.03305  AUC=0.7527
        bootstrap AP 95% CI = [0.0306, 0.0352]
        best_round=49  val AP=0.03299  test AP=0.03263  test AUC=0.7473  alerts=16,780
  [wo_mu] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03266  AUC=0.7514
        bootstrap AP 95% CI = [0.0296, 0.0341]
        best_round=32  val AP=0.03135  test AP=0.03173  test AUC=0.7363  alerts=20,226
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.3571  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01147  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03197  AUC=0.7496
        bootstrap AP 95% CI = [0.0291, 0.0335]
        best_round=32  val AP=0.03115  test AP=0.03066  test AUC=0.7165  alerts=26,693
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/random/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [oot]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.0093  L̃ nnz=501,183  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.70467  AUC=0.9337
      round   50  λ=0.0000  ρ=0.85  val AP=0.62546  AUC=0.9391
      round   75  λ=0.0000  ρ=0.85  val AP=0.78534  AUC=0.9576
      round  100  λ=0.0000  ρ=0.85  val AP=0.84152  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86589  AUC=0.9660
      round  150  λ=0.0000  ρ=0.85  val AP=0.87716  AUC=0.9670
      round  175  λ=0.0000  ρ=0.85  val AP=0.88109  AUC=0.9670
      round  200  λ=0.0000  ρ=0.85  val AP=0.88341  AUC=0.9672
      round  225  λ=0.0000  ρ=0.85  val AP=0.88415  AUC=0.9672
      round  250  λ=0.0000  ρ=0.85  val AP=0.88465  AUC=0.9671
        bootstrap AP 95% CI = [0.0925, 0.1546]
        best_round=241  val AP=0.88477  test AP=0.11935  test AUC=0.8669  alerts=68
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.69079  AUC=0.9324
      round   50  λ=0.0000  ρ=0.85  val AP=0.72937  AUC=0.9475
      round   75  λ=0.0000  ρ=0.85  val AP=0.81434  AUC=0.9591
      round  100  λ=0.0000  ρ=0.85  val AP=0.85379  AUC=0.9638
      round  125  λ=0.0000  ρ=0.85  val AP=0.86838  AUC=0.9652
      round  150  λ=0.0000  ρ=0.85  val AP=0.87986  AUC=0.9665
      round  175  λ=0.0000  ρ=0.85  val AP=0.88264  AUC=0.9669
      round  200  λ=0.0000  ρ=0.85  val AP=0.88453  AUC=0.9669
      round  225  λ=0.0000  ρ=0.85  val AP=0.88505  AUC=0.9671
      round  250  λ=0.0000  ρ=0.85  val AP=0.88583  AUC=0.9671
      round  275  λ=0.0000  ρ=0.85  val AP=0.88671  AUC=0.9668
      round  300  λ=0.0000  ρ=0.85  val AP=0.88721  AUC=0.9665
        bootstrap AP 95% CI = [0.1384, 0.2352]
        best_round=295  val AP=0.88721  test AP=0.17885  test AUC=0.8924  alerts=36
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65944  AUC=0.9291
      round   50  λ=0.0500  ρ=0.85  val AP=0.80063  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85627  AUC=0.9628
      round  100  λ=0.0500  ρ=0.85  val AP=0.87045  AUC=0.9651
      round  125  λ=0.0500  ρ=0.85  val AP=0.87825  AUC=0.9662
      round  150  λ=0.0500  ρ=0.85  val AP=0.88117  AUC=0.9663
      round  175  λ=0.0500  ρ=0.85  val AP=0.88354  AUC=0.9667
      round  200  λ=0.0500  ρ=0.85  val AP=0.88507  AUC=0.9671
      round  225  λ=0.0500  ρ=0.85  val AP=0.88645  AUC=0.9675
      round  250  λ=0.0500  ρ=0.85  val AP=0.88770  AUC=0.9676
      round  275  λ=0.0500  ρ=0.85  val AP=0.88829  AUC=0.9675
      round  300  λ=0.0500  ρ=0.85  val AP=0.88854  AUC=0.9670
        bootstrap AP 95% CI = [0.1441, 0.2368]
        best_round=291  val AP=0.88854  test AP=0.18443  test AUC=0.9082  alerts=31
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.62684  AUC=0.9260
      round   50  λ=0.0500  ρ=0.85  val AP=0.81582  AUC=0.9560
      round   75  λ=0.0500  ρ=0.85  val AP=0.86577  AUC=0.9645
      round  100  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9666
      round  125  λ=0.0500  ρ=0.85  val AP=0.88361  AUC=0.9674
      round  150  λ=0.0500  ρ=0.85  val AP=0.88541  AUC=0.9676
      round  175  λ=0.0500  ρ=0.85  val AP=0.88755  AUC=0.9678
      round  200  λ=0.0500  ρ=0.85  val AP=0.88911  AUC=0.9682
      round  225  λ=0.0500  ρ=0.85  val AP=0.89000  AUC=0.9682
      round  250  λ=0.0500  ρ=0.85  val AP=0.89058  AUC=0.9680
      round  275  λ=0.0500  ρ=0.85  val AP=0.89104  AUC=0.9678
      round  300  λ=0.0500  ρ=0.85  val AP=0.89116  AUC=0.9671
        bootstrap AP 95% CI = [0.1410, 0.2281]
        best_round=299  val AP=0.89116  test AP=0.18053  test AUC=0.9034  alerts=19
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.0093  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.65488  AUC=0.9289
      round   50  λ=0.0500  ρ=0.85  val AP=0.79854  AUC=0.9519
      round   75  λ=0.0500  ρ=0.85  val AP=0.85259  AUC=0.9623
      round  100  λ=0.0500  ρ=0.85  val AP=0.87026  AUC=0.9642
      round  125  λ=0.0500  ρ=0.85  val AP=0.87581  AUC=0.9648
      round  150  λ=0.0500  ρ=0.85  val AP=0.87865  AUC=0.9652
      round  175  λ=0.0500  ρ=0.85  val AP=0.88032  AUC=0.9652
      round  200  λ=0.0500  ρ=0.85  val AP=0.88125  AUC=0.9653
      round  225  λ=0.0500  ρ=0.85  val AP=0.88318  AUC=0.9656
      round  250  λ=0.0500  ρ=0.85  val AP=0.88451  AUC=0.9655
      round  275  λ=0.0500  ρ=0.85  val AP=0.88550  AUC=0.9653
      round  300  λ=0.0500  ρ=0.85  val AP=0.88551  AUC=0.9648
        bootstrap AP 95% CI = [0.1609, 0.2689]
        best_round=279  val AP=0.88551  test AP=0.20851  test AUC=0.9087  alerts=45
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✓ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — elliptic  [random]
==========================================================================
[1/3] 載入：N=203,769  F0=182  Φ=7  μ=-2.2239  L̃ nnz=672,479  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(203769, 182)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95707  AUC=0.9918
      round   50  λ=0.0000  ρ=0.85  val AP=0.97116  AUC=0.9948
      round   75  λ=0.0000  ρ=0.85  val AP=0.97751  AUC=0.9961
      round  100  λ=0.0000  ρ=0.85  val AP=0.98038  AUC=0.9967
      round  125  λ=0.0000  ρ=0.85  val AP=0.98228  AUC=0.9970
      round  150  λ=0.0000  ρ=0.85  val AP=0.98375  AUC=0.9973
      round  175  λ=0.0000  ρ=0.85  val AP=0.98472  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98546  AUC=0.9977
      round  225  λ=0.0000  ρ=0.85  val AP=0.98605  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98674  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98719  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98781  AUC=0.9982
        bootstrap AP 95% CI = [0.9666, 0.9823]
        best_round=298  val AP=0.98781  test AP=0.97481  test AUC=0.9945  alerts=634
  [wo_laplacian] X_aug=(203769, 189)  operator=none  λ_base=0.0  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.95501  AUC=0.9921
      round   50  λ=0.0000  ρ=0.85  val AP=0.97210  AUC=0.9952
      round   75  λ=0.0000  ρ=0.85  val AP=0.97937  AUC=0.9965
      round  100  λ=0.0000  ρ=0.85  val AP=0.98261  AUC=0.9970
      round  125  λ=0.0000  ρ=0.85  val AP=0.98429  AUC=0.9973
      round  150  λ=0.0000  ρ=0.85  val AP=0.98539  AUC=0.9975
      round  175  λ=0.0000  ρ=0.85  val AP=0.98599  AUC=0.9976
      round  200  λ=0.0000  ρ=0.85  val AP=0.98654  AUC=0.9978
      round  225  λ=0.0000  ρ=0.85  val AP=0.98699  AUC=0.9979
      round  250  λ=0.0000  ρ=0.85  val AP=0.98746  AUC=0.9980
      round  275  λ=0.0000  ρ=0.85  val AP=0.98803  AUC=0.9981
      round  300  λ=0.0000  ρ=0.85  val AP=0.98857  AUC=0.9982
        bootstrap AP 95% CI = [0.9692, 0.9843]
        best_round=299  val AP=0.98857  test AP=0.97699  test AUC=0.9949  alerts=638
  [wo_signs] X_aug=(203769, 189)  operator=unsigned  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95583  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97289  AUC=0.9952
      round   75  λ=0.0500  ρ=0.85  val AP=0.97880  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98089  AUC=0.9966
      round  125  λ=0.0500  ρ=0.85  val AP=0.98258  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98354  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98458  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98573  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98648  AUC=0.9978
      round  250  λ=0.0500  ρ=0.85  val AP=0.98738  AUC=0.9980
      round  275  λ=0.0500  ρ=0.85  val AP=0.98791  AUC=0.9981
      round  300  λ=0.0500  ρ=0.85  val AP=0.98832  AUC=0.9982
        bootstrap AP 95% CI = [0.9660, 0.9826]
        best_round=299  val AP=0.98832  test AP=0.97466  test AUC=0.9938  alerts=637
  [wo_mu] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95669  AUC=0.9920
      round   50  λ=0.0500  ρ=0.85  val AP=0.97326  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97834  AUC=0.9963
      round  100  λ=0.0500  ρ=0.85  val AP=0.98093  AUC=0.9967
      round  125  λ=0.0500  ρ=0.85  val AP=0.98256  AUC=0.9970
      round  150  λ=0.0500  ρ=0.85  val AP=0.98396  AUC=0.9972
      round  175  λ=0.0500  ρ=0.85  val AP=0.98473  AUC=0.9974
      round  200  λ=0.0500  ρ=0.85  val AP=0.98546  AUC=0.9976
      round  225  λ=0.0500  ρ=0.85  val AP=0.98601  AUC=0.9976
      round  250  λ=0.0500  ρ=0.85  val AP=0.98669  AUC=0.9978
      round  275  λ=0.0500  ρ=0.85  val AP=0.98720  AUC=0.9979
      round  300  λ=0.0500  ρ=0.85  val AP=0.98758  AUC=0.9980
        bootstrap AP 95% CI = [0.9648, 0.9819]
        best_round=297  val AP=0.98758  test AP=0.97354  test AUC=0.9936  alerts=621
  [full] X_aug=(203769, 189)  operator=signed  λ_base=0.05  μ'=-2.2239  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.95503  AUC=0.9921
      round   50  λ=0.0500  ρ=0.85  val AP=0.97313  AUC=0.9953
      round   75  λ=0.0500  ρ=0.85  val AP=0.97916  AUC=0.9962
      round  100  λ=0.0500  ρ=0.85  val AP=0.98086  AUC=0.9965
      round  125  λ=0.0500  ρ=0.85  val AP=0.98179  AUC=0.9966
      round  150  λ=0.0500  ρ=0.85  val AP=0.98246  AUC=0.9967
      round  175  λ=0.0500  ρ=0.85  val AP=0.98282  AUC=0.9967
      round  200  λ=0.0500  ρ=0.85  val AP=0.98355  AUC=0.9969
      round  225  λ=0.0500  ρ=0.85  val AP=0.98410  AUC=0.9970
      round  250  λ=0.0500  ρ=0.85  val AP=0.98478  AUC=0.9971
      round  275  λ=0.0500  ρ=0.85  val AP=0.98525  AUC=0.9972
      round  300  λ=0.0500  ρ=0.85  val AP=0.98559  AUC=0.9973
        bootstrap AP 95% CI = [0.9642, 0.9815]
        best_round=298  val AP=0.98559  test AP=0.97337  test AUC=0.9937  alerts=628
[3/3] 方向性驗收
      ✓ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/elliptic/random/training_report.json
==========================================================================
  DSGLRGBoost Training — amazon  [random]
==========================================================================
[1/3] 載入：N=11,944  F0=25  Φ=7  μ=-2.6074  L̃ nnz=10,857,358  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(11944, 25)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.90938  AUC=0.9901
      round   50  λ=0.0000  ρ=0.85  val AP=0.91547  AUC=0.9913
        bootstrap AP 95% CI = [0.8775, 0.9363]
        best_round=35  val AP=0.91523  test AP=0.89266  test AUC=0.9873  alerts=270
  [wo_laplacian] X_aug=(11944, 32)  operator=none  λ_base=0.0  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.91670  AUC=0.9910
      round   50  λ=0.0000  ρ=0.85  val AP=0.91650  AUC=0.9918
      round   75  λ=0.0000  ρ=0.85  val AP=0.94198  AUC=0.9921
        bootstrap AP 95% CI = [0.8865, 0.9407]
        best_round=54  val AP=0.94141  test AP=0.91806  test AUC=0.9867  alerts=264
  [wo_signs] X_aug=(11944, 32)  operator=unsigned  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91892  AUC=0.9919
      round   50  λ=0.0500  ρ=0.85  val AP=0.91558  AUC=0.9906
        bootstrap AP 95% CI = [0.8781, 0.9326]
        best_round=35  val AP=0.91271  test AP=0.90784  test AUC=0.9851  alerts=265
  [wo_mu] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91211  AUC=0.9909
      round   50  λ=0.0500  ρ=0.85  val AP=0.93869  AUC=0.9916
      round   75  λ=0.0500  ρ=0.85  val AP=0.93297  AUC=0.9911
        bootstrap AP 95% CI = [0.8667, 0.9309]
        best_round=47  val AP=0.93274  test AP=0.89074  test AUC=0.9795  alerts=275
  [full] X_aug=(11944, 32)  operator=signed  λ_base=0.05  μ'=-2.6074  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.91773  AUC=0.9917
      round   50  λ=0.0500  ρ=0.85  val AP=0.93935  AUC=0.9922
      round   75  λ=0.0500  ρ=0.85  val AP=0.93866  AUC=0.9920
        bootstrap AP 95% CI = [0.8822, 0.9392]
        best_round=54  val AP=0.93930  test AP=0.91384  test AUC=0.9872  alerts=262
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✓ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/amazon/random/training_report.json
==========================================================================
  DSGLRGBoost Training — yelpchi  [random]
==========================================================================
[1/3] 載入：N=45,954  F0=32  Φ=7  μ=-1.7719  L̃ nnz=7,739,899  unsigned=有
[2/3] 訓練 5 個 arm
  [vanilla] X_aug=(45954, 32)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.54349  AUC=0.8605
      round   50  λ=0.0000  ρ=0.85  val AP=0.60532  AUC=0.8744
      round   75  λ=0.0000  ρ=0.85  val AP=0.63002  AUC=0.8810
      round  100  λ=0.0000  ρ=0.85  val AP=0.65084  AUC=0.8863
      round  125  λ=0.0000  ρ=0.85  val AP=0.66339  AUC=0.8910
      round  150  λ=0.0000  ρ=0.85  val AP=0.67508  AUC=0.8943
      round  175  λ=0.0000  ρ=0.85  val AP=0.68845  AUC=0.8985
      round  200  λ=0.0000  ρ=0.85  val AP=0.69529  AUC=0.9010
      round  225  λ=0.0000  ρ=0.85  val AP=0.70179  AUC=0.9036
      round  250  λ=0.0000  ρ=0.85  val AP=0.70754  AUC=0.9053
      round  275  λ=0.0000  ρ=0.85  val AP=0.71611  AUC=0.9080
      round  300  λ=0.0000  ρ=0.85  val AP=0.72071  AUC=0.9097
        bootstrap AP 95% CI = [0.7131, 0.7462]
        best_round=299  val AP=0.72071  test AP=0.72994  test AUC=0.9145  alerts=2,963
  [wo_laplacian] X_aug=(45954, 39)  operator=none  λ_base=0.0  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.59024  AUC=0.8725
      round   50  λ=0.0000  ρ=0.85  val AP=0.62752  AUC=0.8852
      round   75  λ=0.0000  ρ=0.85  val AP=0.64529  AUC=0.8905
      round  100  λ=0.0000  ρ=0.85  val AP=0.66547  AUC=0.8964
      round  125  λ=0.0000  ρ=0.85  val AP=0.67779  AUC=0.9006
      round  150  λ=0.0000  ρ=0.85  val AP=0.68573  AUC=0.9029
      round  175  λ=0.0000  ρ=0.85  val AP=0.69734  AUC=0.9064
      round  200  λ=0.0000  ρ=0.85  val AP=0.70729  AUC=0.9098
      round  225  λ=0.0000  ρ=0.85  val AP=0.71597  AUC=0.9123
      round  250  λ=0.0000  ρ=0.85  val AP=0.72420  AUC=0.9147
      round  275  λ=0.0000  ρ=0.85  val AP=0.73073  AUC=0.9169
      round  300  λ=0.0000  ρ=0.85  val AP=0.73762  AUC=0.9191
        bootstrap AP 95% CI = [0.7245, 0.7560]
        best_round=299  val AP=0.73762  test AP=0.74100  test AUC=0.9211  alerts=2,711
  [wo_signs] X_aug=(45954, 39)  operator=unsigned  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59229  AUC=0.8729
      round   50  λ=0.0500  ρ=0.85  val AP=0.63692  AUC=0.8878
      round   75  λ=0.0500  ρ=0.85  val AP=0.65563  AUC=0.8939
      round  100  λ=0.0500  ρ=0.85  val AP=0.66831  AUC=0.8974
      round  125  λ=0.0500  ρ=0.85  val AP=0.68161  AUC=0.9006
      round  150  λ=0.0500  ρ=0.85  val AP=0.69042  AUC=0.9032
      round  175  λ=0.0500  ρ=0.85  val AP=0.70130  AUC=0.9068
      round  200  λ=0.0500  ρ=0.85  val AP=0.71119  AUC=0.9103
      round  225  λ=0.0500  ρ=0.85  val AP=0.71870  AUC=0.9131
      round  250  λ=0.0500  ρ=0.85  val AP=0.72622  AUC=0.9158
      round  275  λ=0.0500  ρ=0.85  val AP=0.73457  AUC=0.9186
      round  300  λ=0.0500  ρ=0.85  val AP=0.74155  AUC=0.9209
        bootstrap AP 95% CI = [0.7274, 0.7594]
        best_round=299  val AP=0.74155  test AP=0.74396  test AUC=0.9233  alerts=2,629
  [wo_mu] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=0.0000  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59143  AUC=0.8722
      round   50  λ=0.0500  ρ=0.85  val AP=0.62215  AUC=0.8844
      round   75  λ=0.0500  ρ=0.85  val AP=0.64358  AUC=0.8906
      round  100  λ=0.0500  ρ=0.85  val AP=0.66772  AUC=0.8967
      round  125  λ=0.0500  ρ=0.85  val AP=0.67928  AUC=0.9005
      round  150  λ=0.0500  ρ=0.85  val AP=0.69123  AUC=0.9041
      round  175  λ=0.0500  ρ=0.85  val AP=0.70141  AUC=0.9073
      round  200  λ=0.0500  ρ=0.85  val AP=0.71280  AUC=0.9112
      round  225  λ=0.0500  ρ=0.85  val AP=0.72053  AUC=0.9134
      round  250  λ=0.0500  ρ=0.85  val AP=0.72788  AUC=0.9160
      round  275  λ=0.0500  ρ=0.85  val AP=0.73565  AUC=0.9189
      round  300  λ=0.0500  ρ=0.85  val AP=0.74189  AUC=0.9211
        bootstrap AP 95% CI = [0.7335, 0.7649]
        best_round=299  val AP=0.74189  test AP=0.75016  test AUC=0.9237  alerts=2,644
  [full] X_aug=(45954, 39)  operator=signed  λ_base=0.05  μ'=-1.7719  backend=xgboost
      round   25  λ=0.0125  ρ=0.85  val AP=0.59295  AUC=0.8733
      round   50  λ=0.0500  ρ=0.85  val AP=0.64103  AUC=0.8861
      round   75  λ=0.0500  ρ=0.85  val AP=0.64946  AUC=0.8876
      round  100  λ=0.0500  ρ=0.85  val AP=0.66168  AUC=0.8897
      round  125  λ=0.0500  ρ=0.85  val AP=0.67379  AUC=0.8928
      round  150  λ=0.0500  ρ=0.85  val AP=0.68362  AUC=0.8951
      round  175  λ=0.0500  ρ=0.85  val AP=0.69762  AUC=0.8988
      round  200  λ=0.0500  ρ=0.85  val AP=0.70663  AUC=0.9013
      round  225  λ=0.0500  ρ=0.85  val AP=0.71184  AUC=0.9025
      round  250  λ=0.0500  ρ=0.85  val AP=0.71784  AUC=0.9044
      round  275  λ=0.0500  ρ=0.85  val AP=0.72278  AUC=0.9060
      round  300  λ=0.0500  ρ=0.85  val AP=0.72908  AUC=0.9079
        bootstrap AP 95% CI = [0.7176, 0.7482]
        best_round=299  val AP=0.72908  test AP=0.73408  test AUC=0.9135  alerts=2,661
[3/3] 方向性驗收
      ✗ signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      ✗ laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      ✗ corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/yelpchi/random/training_report.json
(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m model.run_train --dataset dgraphfin --protocol oot \
    --arm full --verify-derivatives
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
        導數驗證：grad rel_err=1.65e-08  hess rel_err=1.44e-06
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model/dgraphfin/oot/training_report.json

========
========
========

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ for lam in 0.001 0.005 0.01 0.05; do
  python -m model.run_train --dataset dgraphfin --protocol oot --arm full \
      --base-lambda $lam --out-root data/model_sweep/lambda_$lam
done
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.001  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0007  ρ=0.85  val AP=0.01053  AUC=0.3825
        bootstrap AP 95% CI = [0.0194, 0.0225]
        best_round=30  val AP=0.01884  test AP=0.02028  test AUC=0.5184  alerts=17,040
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model_sweep/lambda_0.001/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.005  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0033  ρ=0.85  val AP=0.02343  AUC=0.7200
      round   75  λ=0.0050  ρ=0.85  val AP=0.03134  AUC=0.7629
      round  100  λ=0.0050  ρ=0.85  val AP=0.03707  AUC=0.7780
      round  125  λ=0.0050  ρ=0.85  val AP=0.03853  AUC=0.7814
      round  150  λ=0.0050  ρ=0.85  val AP=0.03980  AUC=0.7834
      round  175  λ=0.0050  ρ=0.85  val AP=0.03984  AUC=0.7837
      round  200  λ=0.0050  ρ=0.85  val AP=0.04021  AUC=0.7841
      round  225  λ=0.0050  ρ=0.85  val AP=0.04000  AUC=0.7839
        bootstrap AP 95% CI = [0.0368, 0.0418]
        best_round=188  val AP=0.03996  test AP=0.03911  test AUC=0.7647  alerts=22,025
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model_sweep/lambda_0.005/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.01  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0067  ρ=0.85  val AP=0.02678  AUC=0.7317
      round   75  λ=0.0100  ρ=0.85  val AP=0.03016  AUC=0.7348
      round  100  λ=0.0100  ρ=0.85  val AP=0.03097  AUC=0.7347
      round  125  λ=0.0100  ρ=0.85  val AP=0.03175  AUC=0.7358
      round  150  λ=0.0100  ρ=0.85  val AP=0.03184  AUC=0.7357
      round  175  λ=0.0100  ρ=0.85  val AP=0.03357  AUC=0.7419
      round  200  λ=0.0100  ρ=0.85  val AP=0.03463  AUC=0.7494
      round  225  λ=0.0100  ρ=0.85  val AP=0.03551  AUC=0.7560
      round  250  λ=0.0100  ρ=0.85  val AP=0.03601  AUC=0.7611
      round  275  λ=0.0100  ρ=0.85  val AP=0.03641  AUC=0.7635
      round  300  λ=0.0100  ρ=0.85  val AP=0.03682  AUC=0.7643
      round  325  λ=0.0100  ρ=0.85  val AP=0.03715  AUC=0.7646
      round  350  λ=0.0100  ρ=0.85  val AP=0.03713  AUC=0.7645
      round  375  λ=0.0100  ρ=0.85  val AP=0.03712  AUC=0.7645
        bootstrap AP 95% CI = [0.0346, 0.0394]
        best_round=336  val AP=0.03710  test AP=0.03664  test AUC=0.7448  alerts=20,069
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model_sweep/lambda_0.01/dgraphfin/oot/training_report.json
==========================================================================
  DSGLRGBoost Training — dgraphfin  [oot]
==========================================================================
[1/3] 載入：N=3,700,550  F0=17  Φ=7  μ=-4.4679  L̃ nnz=5,781,224  unsigned=有
[2/3] 訓練 1 個 arm
  [full] X_aug=(3700550, 24)  operator=signed  λ_base=0.05  μ'=-4.4679  backend=xgboost
      round   25  λ=0.0000  ρ=0.85  val AP=0.01505  AUC=0.5000
      round   50  λ=0.0333  ρ=0.85  val AP=0.03201  AUC=0.7357
      round   75  λ=0.0500  ρ=0.85  val AP=0.03112  AUC=0.7247
        bootstrap AP 95% CI = [0.0308, 0.0355]
        best_round=46  val AP=0.03087  test AP=0.03296  test AUC=0.7173  alerts=12,964
[3/3] 方向性驗收
      – signs_are_a_precondition: w/o signs 的測試 AP 應低於 vanilla —— 符號語義是 Laplacian 的前提而非增強
      – laplacian_adds_over_descriptors: Full > w/o Laplacian > vanilla
      – corollary4_ap_auc_dissociation: w/o μ 的 ROC-AUC 可能高於 Full，但 AP 與 Recall@1% 較低

輸出：data/model_sweep/lambda_0.05/dgraphfin/oot/training_report.json

(DSGLRGBoost) hsukuan@hsukuan:/mnt/d/Projects/DSGLRGBoost-TANET$ python -m graph.run_graph_layer --dataset elliptic --protocol oot \
    --hetero-quantile-p 0.05 --build-unsigned-control
==========================================================================
  DSGLRGBoost Graph Layer — elliptic  [oot]
==========================================================================
[1/5] Ingestion 產物：N=203,769  F=182  V_train=31,294  snapshots=['train', 'val', 'test']
[2/5] 判別維度剖析（僅 V_train）：K=[52, 88, 54]  metric=mean_diff  thresholds=quantile
      train  nnz=   174,856  pos=0.8234  neg=0.1766  zero=0  rho_exp=0.0084  E_tot=58,944.79
      val    nnz=   206,646  pos=0.8379  neg=0.1621  zero=0  rho_exp=0.0120  E_tot=70,467.28
      test   nnz=   234,355  pos=0.8509  neg=0.1491  zero=0  rho_exp=0.0144  E_tot=81,336.33
[3/5] 建立 L_tilde（來源：train 快照，degree_mode=symmetrize_w）
      trace: sum d_bar=58,944.79 vs E_tot=58,944.79  match=True
      nnz 553,481 -> 501,183  (自環 0)
      有效節點 151,471 / 203,769  力場外 25.67%
      對角均值 0.3609045445919037  恆等式 match=True
      列和非零列 41,029  1 在核空間中=False
      取消質量 kappa>0.5 的節點 1,729  signed 機制有效=True
      譜界估計 lambda_max=1.8009 <= 2 ? True
[4/5] Theorem 1 能量分解：relative_error=1.618e-10  match=True
      w/o signs 對照：列和非零列 0  （應為 0）
[5/5] 未執行重現性比對（--reference-check 且 dataset=dgraphfin 時啟用）

輸出：
  train        data/graph/elliptic/oot/signed/train.npz
  val          data/graph/elliptic/oot/signed/val.npz
  test         data/graph/elliptic/oot/signed/test.npz
  operator     data/graph/elliptic/oot/operator.npz
  operator_unsigned data/graph/elliptic/oot/operator_unsigned.npz
  report       data/graph/elliptic/oot/graph_report.json

耗時 3.30s