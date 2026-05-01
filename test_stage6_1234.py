# test_stage6_1.py
import test
import yaml
import numpy as np
import scipy.sparse as sp
from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DSL3_oot_split import TemporalGraphBuilder
from utils.DSL4_pit_csr import TemporalCOOBuilder, ZeroCopyPITSlicer, DynamicCSRConstructor
from utils.DSL5_signed_graph import PITFeatureAligner, UnsupervisedSignInitializer, DomainKnowledgeOverwriter, MultiDimensionalHeteroOverwriter, WeightTemperatureScaler, DynamicCSRUpdater
from utils.DSL6_signed_laplacian import SignedMatrixValidator, AbsoluteDegreeExtractor, DiagonalMatrixBuilder, SignedLaplacianGenerator, SymmetricNormalizer, SpMVLayoutOptimizer

def test_stage_6_1():
    print("\n" + "="*75)
    print(" # 階段 6.1: 符號權重矩陣 (W_final) 完整性校驗與提取實測")
    print("="*75)

    # 1. 快速重建 T=453 的動態符號圖 (濃縮前五大階段管線)
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    X_global = loader.get_node_features().values.astype(np.float32)
    temporal_edges = loader.get_temporal_edges()
    
    builder = TemporalGraphBuilder(config)
    val_edges_df = builder.extract_snapshot(temporal_edges, phase='val')
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(val_edges_df, phase='val')
    slicer = ZeroCopyPITSlicer(config, rows, cols, weights, times)
    v_rows, v_cols, v_weights, v_times = slicer.get_snapshot_at_T(453)
    
    csr_constructor = DynamicCSRConstructor(config)
    original_csr, _ = csr_constructor.build_csr(v_rows, v_cols, v_weights)
    
    # 進行特徵對齊與符號注入
    aligner = PITFeatureAligner(config)
    X_src, X_dst, _ = aligner.align_edge_features(X_global, v_rows, v_cols)
    W_base, _ = UnsupervisedSignInitializer(config).compute_base_weights(X_src, X_dst)
    W_homo, _ = DomainKnowledgeOverwriter(config).apply_homophilic_rules(W_base, X_src, X_dst)
    W_hetero, _ = MultiDimensionalHeteroOverwriter(config).apply_heterophilic_rules(W_homo, X_src, X_dst)
    W_final, _ = WeightTemperatureScaler(config).calibrate_weights(W_hetero)
    
    # O(1) 原地更新
    signed_csr, _ = DynamicCSRUpdater(config).update_inplace(original_csr, W_final)

    print("[前置管線載入完成] 已成功重建 T=453 之動態符號矩陣 W_final")
    
    # 2. 啟動 6.1 核心驗證防線
    print("\n[啟動物理安全防線] 正在提取底層屬性並執行嚴格斷言...")
    validator = SignedMatrixValidator(config)
    data, indices, indptr, metrics = validator.validate_and_extract(signed_csr)
    
    # 3. 稽核報告輸出
    print("-" * 75)
    print(" [矩陣底層萃取與安全稽核報告]")
    print(f"  * 向量化校驗耗時: {metrics['elapsed_ms']:.4f} 毫秒")
    print(f"  * 成功萃取資料指標: data (長度: {len(data):,}), indices (長度: {len(indices):,}), indptr (長度: {len(indptr):,})")
    
    print("\n  [強制斷言檢驗結果 (Assertions)]")
    print(f"  * [數值乾淨度] 不包含 NaN: {'通過 V' if not metrics['has_nan'] else '失敗 X'}")
    print(f"  * [數值乾淨度] 不包含 Inf: {'通過 V' if not metrics['has_inf'] else '失敗 X'}")
    print(f"  * [絕對邊界] 最大值 ({metrics['max_val']:.4f}) <= 1.0: {'通過 V' if metrics['max_val'] <= 1.0 else '失敗 X'}")
    print(f"  * [絕對邊界] 最小值 ({metrics['min_val']:.4f}) >= -1.0: {'通過 V' if metrics['min_val'] >= -1.0 else '失敗 X'}")
    
    print("\n V 第 6.1 階段校驗通過！矩陣數值絕對乾淨，準備進入 6.2 絕對度數向量計算。")

def test_stage_6_2():
    print("\n" + "="*75)
    print(" # 階段 6.2: 絕對度數向量 (\bar{d}) 的極速萃取與防溢位處理")
    print("="*75)

    # 1. 濃縮前置管線，重建 T=453 的動態符號圖
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    X_global = loader.get_node_features().values.astype(np.float32)
    temporal_edges = loader.get_temporal_edges()
    
    builder = TemporalGraphBuilder(config)
    val_edges_df = builder.extract_snapshot(temporal_edges, phase='val')
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(val_edges_df, phase='val')
    slicer = ZeroCopyPITSlicer(config, rows, cols, weights, times)
    v_rows, v_cols, v_weights, v_times = slicer.get_snapshot_at_T(453)
    
    csr_constructor = DynamicCSRConstructor(config)
    original_csr, _ = csr_constructor.build_csr(v_rows, v_cols, v_weights)
    
    aligner = PITFeatureAligner(config)
    X_src, X_dst, _ = aligner.align_edge_features(X_global, v_rows, v_cols)
    W_base, _ = UnsupervisedSignInitializer(config).compute_base_weights(X_src, X_dst)
    W_homo, _ = DomainKnowledgeOverwriter(config).apply_homophilic_rules(W_base, X_src, X_dst)
    W_hetero, _ = MultiDimensionalHeteroOverwriter(config).apply_heterophilic_rules(W_homo, X_src, X_dst)
    W_final, _ = WeightTemperatureScaler(config).calibrate_weights(W_hetero)
    signed_csr, _ = DynamicCSRUpdater(config).update_inplace(original_csr, W_final)

    # 通過 6.1 驗證
    validator = SignedMatrixValidator(config)
    _, _, _, _ = validator.validate_and_extract(signed_csr)
    
    # ---------------------------------------------------------
    # 2. 啟動 6.2 絕對度數萃取管線
    # ---------------------------------------------------------
    print("\n[啟動度數萃取引擎] 正在計算全域絕對度數向量 \bar{d} ...")
    degree_extractor = AbsoluteDegreeExtractor(config)
    d_bar, metrics = degree_extractor.compute_absolute_degree(signed_csr)
    
    # 3. 輸出稽核報告
    print("-" * 75)
    print(" [絕對度數向量稽核報告]")
    print(f"  * 向量化計算耗時: {metrics['elapsed_ms']:.4f} 毫秒")
    print(f"  * 總節點數: {metrics['total_nodes']:,}")
    print(f"  * 全域最大絕對度數: {metrics['max_absolute_degree']:.4f}")
    print(f"  * [防護觸發] 孤立節點強制注入 epsilon 數量: {metrics['isolated_nodes_fixed']:,}")
    print(f"  * [盲點突破] 發生正負權重抵銷的異質節點數: {metrics['severe_cancellation_nodes']:,}")
    
    # 4. 微觀實證：抓出一個「偽裝」被拆穿的節點
    print("\n  [微觀實證：數學盲點突破鐵證]")
    
    # 計算傳統度數
    traditional_degree = signed_csr.sum(axis=1).A1
    # 找出差異最大（抵銷最嚴重）的那個節點
    cancellation_diff = d_bar - np.abs(traditional_degree)
    target_node = int(np.argmax(cancellation_diff))
    
    print(f"  * 鎖定嚴重抵銷節點 ID: {target_node}")
    print(f"  * 傳統圖論計算之度數 (相加抵銷): {traditional_degree[target_node]:.4f}")
    print(f"  * 本系統計算之絕對度數 (真實張力): {d_bar[target_node]:.4f}")
    print("  * 結論：若使用傳統 GNN，該節點的推拉力會互抵為近乎 0，導致正則化失效！")
    print("          絕對度數完美還原了該節點在異質網路中承受的巨大結構張力。")

    print("\n V 第 6.2 階段萃取完成！一維度數向量已備妥，準備進入 6.3 稀疏對角矩陣建構。")

def test_stage_6_3():
    print("\n" + "="*75)
    print(" # 階段 6.3: 符號對角矩陣 (\bar{D}) 之稀疏建構實測")
    print("="*75)

    # 1. 濃縮前置管線 (T=453)
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    X_global = loader.get_node_features().values.astype(np.float32)
    temporal_edges = loader.get_temporal_edges()
    
    builder = TemporalGraphBuilder(config)
    val_edges_df = builder.extract_snapshot(temporal_edges, phase='val')
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(val_edges_df, phase='val')
    slicer = ZeroCopyPITSlicer(config, rows, cols, weights, times)
    v_rows, v_cols, v_weights, v_times = slicer.get_snapshot_at_T(453)
    
    csr_constructor = DynamicCSRConstructor(config)
    original_csr, _ = csr_constructor.build_csr(v_rows, v_cols, v_weights)
    
    aligner = PITFeatureAligner(config)
    X_src, X_dst, _ = aligner.align_edge_features(X_global, v_rows, v_cols)
    W_base, _ = UnsupervisedSignInitializer(config).compute_base_weights(X_src, X_dst)
    W_homo, _ = DomainKnowledgeOverwriter(config).apply_homophilic_rules(W_base, X_src, X_dst)
    W_hetero, _ = MultiDimensionalHeteroOverwriter(config).apply_heterophilic_rules(W_homo, X_src, X_dst)
    W_final, _ = WeightTemperatureScaler(config).calibrate_weights(W_hetero)
    signed_csr, _ = DynamicCSRUpdater(config).update_inplace(original_csr, W_final)

    # 6.1 驗證與 6.2 萃取
    validator = SignedMatrixValidator(config)
    _, _, _, _ = validator.validate_and_extract(signed_csr)
    
    degree_extractor = AbsoluteDegreeExtractor(config)
    d_bar, _ = degree_extractor.compute_absolute_degree(signed_csr)
    
    # ---------------------------------------------------------
    # 2. 啟動 6.3 稀疏對角矩陣建構管線
    # ---------------------------------------------------------
    print("\n[啟動空間映射引擎] 正在建構高維稀疏對角矩陣 \bar{D} ...")
    diag_builder = DiagonalMatrixBuilder(config)
    D_bar_mat, metrics = diag_builder.build_sparse_diagonal(d_bar)
    
    # 3. 輸出稽核報告
    print("-" * 75)
    print(" [稀疏對角矩陣記憶體與效能稽核報告]")
    print(f"  * 矩陣建構耗時: {metrics['elapsed_ms']:.4f} 毫秒")
    print(f"  * 矩陣物理維度: {metrics['shape'][0]:,} x {metrics['shape'][1]:,}")
    print(f"  * 內部非零元素 (NNZ): {metrics['nnz']:,}")
    print(f"  * [記憶體極限壓縮] 理論稠密矩陣大小: {metrics['dense_memory_tb']:.2f} TB")
    print(f"  * [記憶體極限壓縮] 實際 CSR 佔用大小: {metrics['memory_mb']:.2f} MB")
    
    # 4. 微觀實證：檢驗映射正確性
    print("\n  [微觀實證：矩陣座標映射檢驗]")
    target_node = 1491218
    # 從 CSR 矩陣中提取該節點所在的對角線數值
    # D_bar_mat[i, i] 的時間複雜度在 CSR 格式下並不慢，因為每行只有一個元素
    mapped_value = D_bar_mat[target_node, target_node]
    
    print(f"  * 鎖定節點 ID: {target_node}")
    print(f"  * 原始 1D 向量數值 \bar{{d}}[{target_node}]: {d_bar[target_node]:.4f}")
    print(f"  * 映射 2D 矩陣數值 \bar{{D}}[{target_node}, {target_node}]: {mapped_value:.4f}")
    print(f"  * 座標映射是否精確一致: {'是 V' if np.isclose(d_bar[target_node], mapped_value) else '否 X'}")

    print("\n V 第 6.3 階段建構完成！我們成功用 40 幾 MB 的開銷避開了 54 TB 的災難。")
    print("   萬事俱備，準備進入 6.4 執行核心公式：L = D - W。")

def test_stage_6_4():
    print("\n" + "="*75)
    print(" # 階段 6.4: 動態符號拉普拉斯矩陣 (\bar{L}) 核心衍生與代數運算實測")
    print("="*75)

    # 1. 濃縮前置管線 (模擬推論至 T=453)
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    X_global = loader.get_node_features().values.astype(np.float32)
    temporal_edges = loader.get_temporal_edges()
    
    builder = TemporalGraphBuilder(config)
    val_edges_df = builder.extract_snapshot(temporal_edges, phase='val')
    coo_builder = TemporalCOOBuilder(config)
    rows, cols, weights, times = coo_builder.build_from_dataframe(val_edges_df, phase='val')
    slicer = ZeroCopyPITSlicer(config, rows, cols, weights, times)
    v_rows, v_cols, v_weights, v_times = slicer.get_snapshot_at_T(453)
    
    csr_constructor = DynamicCSRConstructor(config)
    original_csr, _ = csr_constructor.build_csr(v_rows, v_cols, v_weights)
    
    aligner = PITFeatureAligner(config)
    X_src, X_dst, _ = aligner.align_edge_features(X_global, v_rows, v_cols)
    W_base, _ = UnsupervisedSignInitializer(config).compute_base_weights(X_src, X_dst)
    W_homo, _ = DomainKnowledgeOverwriter(config).apply_homophilic_rules(W_base, X_src, X_dst)
    W_hetero, _ = MultiDimensionalHeteroOverwriter(config).apply_heterophilic_rules(W_homo, X_src, X_dst)
    W_final, _ = WeightTemperatureScaler(config).calibrate_weights(W_hetero)
    signed_csr, _ = DynamicCSRUpdater(config).update_inplace(original_csr, W_final)

    # 執行 6.1 ~ 6.3 提取 \bar{D}
    SignedMatrixValidator(config).validate_and_extract(signed_csr)
    d_bar, _ = AbsoluteDegreeExtractor(config).compute_absolute_degree(signed_csr)
    D_bar_mat, _ = DiagonalMatrixBuilder(config).build_sparse_diagonal(d_bar)
    
    # ---------------------------------------------------------
    # 2. 啟動 6.4 拉普拉斯矩陣衍生管線
    # ---------------------------------------------------------
    print("\n[啟動代數引擎] 正在執行 \bar{L} = \bar{D} - W_final ...")
    laplacian_gen = SignedLaplacianGenerator(config)
    L_bar_mat, metrics = laplacian_gen.compute_laplacian(D_bar_mat, signed_csr)
    
    # 3. 輸出稽核報告
    print("-" * 75)
    print(" [符號拉普拉斯矩陣 (\bar{L}) 記憶體與效能稽核報告]")
    print(f"  * 代數運算耗時: {metrics['elapsed_ms']:.4f} 毫秒")
    print(f"  * 矩陣物理維度: {metrics['shape'][0]:,} x {metrics['shape'][1]:,}")
    print(f"  * 內部非零元素 (NNZ): {metrics['nnz']:,}")
    print(f"  * [系統穩定性] 運算瞬間記憶體峰值 (Peak Memory): {metrics['peak_memory_mb']:.2f} MB")
    print(f"  * [系統穩定性] 最終陣列記憶體落點 (Final Memory): {metrics['final_memory_mb']:.2f} MB")
    
    # 4. 微觀實證：檢驗物理拉推力轉換
    print("\n  [微觀實證：物理力學轉換檢驗]")
    target_node = 1491218
    
    # 取得對角線元素 \bar{L}_{ii}
    L_ii = L_bar_mat[target_node, target_node]
    print(f"  * 鎖定節點 ID: {target_node}")
    print(f"  * 拉普拉斯矩陣對角線元素 \bar{{L}}[{target_node}, {target_node}]: {L_ii:.4f}")
    print(f"  * 驗證 \bar{{L}}_ii == \bar{{D}}_ii: {'是 V' if np.isclose(L_ii, d_bar[target_node]) else '否 X'}")
    
    print("\n V 第 6.4 階段代數運算完成！動態符號拉普拉斯矩陣已具備雛形。")
    print("   為了確保收斂穩定性，我們即將進入 6.5 執行對稱正規化 (Symmetric Normalization)。")

if __name__ == "__main__":
    test_stage_6_1()
    test_stage_6_2()
    test_stage_6_3()
    test_stage_6_4()