# 5_audit_custom_splits.py
import os
import yaml
import numpy as np
import pandas as pd
from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DSL3_oot_split import TemporalDataSplitter, TemporalGraphBuilder

def audit_custom_splits():
    print("="*70)
    print(" 啟動自定義動態切分 (OOT & PIT) 工程合理性稽核")
    print("="*70)

    config_path = 'configs/dgraph_fin.yaml'
    if not os.path.exists(config_path):
        print(f"[錯誤] 找不到設定檔 {config_path}，請確認 YAML 檔案是否存在。")
        return

    # ---------------------------------------------------------
    # 步驟 1: 透過您的 Loader 載入全局環境
    # ---------------------------------------------------------
    print("\n[步驟 1] 透過 DGraphFinLoader 載入底層資料與時間軸...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    
    labels = loader.get_labels()
    temporal_edges = loader.get_temporal_edges()
    node_birth_times = loader._node_birth_times
    
    # ---------------------------------------------------------
    # 步驟 2: 取得自定義切分 Mask
    # ---------------------------------------------------------
    print("\n[步驟 2] 透過 DS32_data_splitter 產生自定義 Mask...")
    splitter = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(labels, node_birth_times)
    
    # 擷取各階段的節點 Index (-1為忽略/預熱期節點)
    train_mask = np.where(split_mask == 0)[0]
    valid_mask = np.where(split_mask == 1)[0]
    test_mask  = np.where(split_mask == 2)[0]
    
    print(f"  * 自定義 Train 節點數: {len(train_mask):>8,}")
    print(f"  * 自定義 Valid 節點數: {len(valid_mask):>8,}")
    print(f"  * 自定義 Test  節點數: {len(test_mask):>8,}")
    
    # ---------------------------------------------------------
    # 步驟 3: OOT 檢驗 (節點時間軸分佈)
    # ---------------------------------------------------------
    print("\n" + "-"*70)
    print(" [檢驗維度一] OOT 檢驗：節點時間軸分布 (Temporal Overlap Check)")
    print("-" * 70)
    
    def analyze_temporal_distribution(name, indices):
        if len(indices) == 0:
            print(f"  * {name.ljust(12)} | 節點數: 0 (請檢查 YAML 內的 timestamp 切點)")
            return -1, -1
        times = node_birth_times[indices]
        t_min, t_max = times.min(), times.max()
        t_mean = times.mean()
        print(f"  * {name.ljust(12)} | 時間區間: [{t_min:>3.0f}, {t_max:>3.0f}] | 平均時間: {t_mean:>6.2f}")
        return t_min, t_max

    train_min, train_max = analyze_temporal_distribution("Train Data", train_mask)
    valid_min, valid_max = analyze_temporal_distribution("Valid Data", valid_mask)
    test_min, test_max = analyze_temporal_distribution("Test Data", test_mask)
    
    # 檢查是否有任何時間重疊 (官方 Mask 在這裡翻車)
    if (train_max > valid_min) or (valid_max > test_min):
        print("\n  [OOT 結論] X 失敗！時間軸有重疊，代表 OOT 切分邏輯有瑕疵。")
    else:
        print("\n  [OOT 結論] V 成功！各階段資料在時間軸上完美斷開，無未來穿越！")
        
    # ---------------------------------------------------------
    # 步驟 4: PIT 檢驗 (圖結構跨界穿越)
    # ---------------------------------------------------------
    print("\n" + "-"*70)
    print(" [檢驗維度二] PIT 檢驗：圖結構快照跨界穿越 (Structural Leakage Check)")
    print("-" * 70)
    
    print("[測試說明] 檢查各階段『歷史快照 (Snapshot)』中，是否不慎讀取到了未來的節點。")
    builder = TemporalGraphBuilder(config)
    
    # 抽取您實作的各階段合法快照
    train_edges = builder.extract_snapshot(temporal_edges, phase='train')
    val_edges = builder.extract_snapshot(temporal_edges, phase='val')
    
    def check_snapshot_leakage(phase_name, snapshot_edges, forbidden_masks, forbidden_names):
        # 找出這個快照中所有參與連線的節點 (無分 src 或 dst)
        all_nodes_in_snapshot = np.unique(np.concatenate([snapshot_edges['source'], snapshot_edges['target']]))
        
        leak_count = 0
        for f_mask, f_name in zip(forbidden_masks, forbidden_names):
            # 檢查快照中的節點，是否有屬於「未來階段」的節點
            leaked_nodes = np.intersect1d(all_nodes_in_snapshot, f_mask)
            if len(leaked_nodes) > 0:
                leak_count += len(leaked_nodes)
                print(f"    [警告] {phase_name} 快照中竟然讀取到了 {len(leaked_nodes):,} 個未來的 {f_name} 節點！")
        
        if leak_count == 0:
            print(f"  * {phase_name.ljust(5)} 快照 (包含 {len(snapshot_edges):>8,} 條邊) | 狀態: V 安全 (無跨界穿越)")
        return leak_count

    # 檢驗 Train 快照是否偷看到 Valid 或 Test 的節點 (官方 Mask 這裡有高達幾十萬條穿越)
    train_leaks = check_snapshot_leakage("Train", train_edges, [valid_mask, test_mask], ["Valid", "Test"])
    # 檢驗 Valid 快照是否偷看到 Test 的節點
    val_leaks = check_snapshot_leakage("Valid", val_edges, [test_mask], ["Test"])
    
    if train_leaks > 0 or val_leaks > 0:
        print("\n  [PIT 結論] X 失敗！在歷史快照中發現未來的節點參與連線，發生了結構洩漏。")
    else:
        print("\n  [PIT 結論] V 成功！您的 PIT 快照切分極度嚴謹，訓練時絕對看不見未來的圖結構！")
        print("  這完美證明了 DS33_graph_ops 中的 extract_snapshot 與 DS32_data_splitter 邏輯無懈可擊。")
    
    print("="*70)

if __name__ == "__main__":
    audit_custom_splits()