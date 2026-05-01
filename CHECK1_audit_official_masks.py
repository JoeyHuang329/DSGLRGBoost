# 3_audit_official_masks.py
import numpy as np
import pandas as pd
import os

def audit_official_masks(file_path="data/raw/dgraphfin.npz"):
    print("="*70)
    print(" 啟動 DGraph-Fin 官方 Mask 工程合理性稽核 (OOT & PIT 檢驗)")
    print("="*70)

    if not os.path.exists(file_path):
        print(f"[錯誤] 找不到檔案: {file_path}")
        return

    # 1. 載入資料 (參考 1_explore_dgraph.py 的安全載入方式)
    print("\n[步驟 1] 載入原始 NPZ 資料...")
    with np.load(file_path, allow_pickle=True) as data:
        x = data['x']
        edge_index = data['edge_index']
        edge_timestamp = data['edge_timestamp']
        train_mask = data['train_mask']
        valid_mask = data['valid_mask']
        test_mask = data['test_mask']
        
    num_nodes = x.shape[0]
    num_edges = edge_index.shape[0]
    print(f"  -> 總節點數: {num_nodes:,} | 總邊數: {num_edges:,}")

    # 2. 計算節點誕生時間 (Node Birth Time)
    print("\n[步驟 2] 基於 edge_timestamp 反推各節點誕生時間...")
    # 將邊資料轉為 DataFrame 以加速聚合運算
    edges_df = pd.DataFrame({
        'src': edge_index[:, 0],
        'dst': edge_index[:, 1],
        'time': edge_timestamp
    })
    
    # 節點的誕生時間定義為：它第一次參與連線(無論是 source 或 target) 的時間
    min_src_time = edges_df.groupby('src')['time'].min()
    min_dst_time = edges_df.groupby('dst')['time'].min()
    
    # 合併並取最小值
    node_birth_series = pd.concat([min_src_time, min_dst_time], axis=1).min(axis=1)
    
    # 建立一個全局的節點時間陣列，預設為無限大 (代表孤立節點)
    node_birth_times = np.full(num_nodes, np.inf)
    node_birth_times[node_birth_series.index] = node_birth_series.values

    # 3. 進行 OOT 檢驗 (節點時間軸分佈)
    print("\n" + "-"*70)
    print(" [檢驗維度一] OOT 檢驗：節點時間軸分佈 (Temporal Overlap Check)")
    print("-"*70)
    
    def analyze_temporal_distribution(mask_name, mask_indices):
        times = node_birth_times[mask_indices]
        # 過濾掉可能沒有連線的孤立節點
        valid_times = times[times != np.inf] 
        t_min = valid_times.min() if len(valid_times) > 0 else "N/A"
        t_max = valid_times.max() if len(valid_times) > 0 else "N/A"
        t_mean = valid_times.mean() if len(valid_times) > 0 else "N/A"
        print(f"  * {mask_name.ljust(12)} | 節點數: {len(mask_indices):>8,} | 時間區間: [{t_min:>3.0f}, {t_max:>3.0f}] | 平均時間: {t_mean:>6.2f}")
        return t_min, t_max

    train_min, train_max = analyze_temporal_distribution("Train Mask", train_mask)
    valid_min, valid_max = analyze_temporal_distribution("Valid Mask", valid_mask)
    test_min, test_max = analyze_temporal_distribution("Test Mask", test_mask)

    # 判斷是否穿越
    oot_failed = False
    if (train_max >= valid_min) or (valid_max >= test_min):
        oot_failed = True
        print("\n  [OOT 結論] X 失敗！官方 Mask 存在嚴重的「時間重疊 (Temporal Overlap)」。")
        print("  這意味著它是採用隨機或分層抽樣，違反了金融風控嚴格按時間順序 (OOT) 切分的物理法則。")
    else:
        print("\n  [OOT 結論] V 成功！官方 Mask 具備嚴格的時序隔離。")

    # 4. 進行 PIT 檢驗 (圖結構連通性與穿越檢驗)
    print("\n" + "-"*70)
    print(" [檢驗維度二] PIT 檢驗：圖結構跨界穿越 (Structural Leakage Check)")
    print("-"*70)
    
    # 標記所有節點的角色：0=Train, 1=Valid, 2=Test, -1=未標記/無關
    node_roles = np.full(num_nodes, -1)
    node_roles[train_mask] = 0
    node_roles[valid_mask] = 1
    node_roles[test_mask] = 2

    # 將每條邊的 Source 和 Target 映射到對應的角色
    edges_df['src_role'] = node_roles[edges_df['src'].values]
    edges_df['dst_role'] = node_roles[edges_df['dst'].values]

    # 統計跨界邊
    def count_cross_edges(role1, role2):
        # 無向圖概念統計雙向，因為訊息傳遞(Message Passing)通常是雙向或至少會利用全局結構
        mask1 = (edges_df['src_role'] == role1) & (edges_df['dst_role'] == role2)
        mask2 = (edges_df['src_role'] == role2) & (edges_df['dst_role'] == role1)
        return (mask1 | mask2).sum()

    train_valid_edges = count_cross_edges(0, 1)
    train_test_edges = count_cross_edges(0, 2)
    valid_test_edges = count_cross_edges(1, 2)

    print(f"  * Train <--> Valid 跨界邊數: {train_valid_edges:>8,} 條")
    print(f"  * Train <--> Test  跨界邊數: {train_test_edges:>8,} 條")
    print(f"  * Valid <--> Test  跨界邊數: {valid_test_edges:>8,} 條")

    # 判斷結構洩漏
    if train_test_edges > 0 or train_valid_edges > 0:
        print("\n  [PIT 結論] X 警告！全局邊結構存在「跨界邊 (Cross-edges)」。")
        print("  如果基準模型 (Baseline) 在訓練階段直接餵入整份 edge_index (這在 PyG 極為常見)，")
        print("  Train 節點就能直接沿著這些邊，讀取到未來 Valid/Test 節點的特徵，發生嚴重的結構洩漏！")
        print("  這再次證明您在 export_baselines_data.py 中自行實作「邊緣截斷快照 (Snapshot)」的必要性。")
    else:
        print("\n  [PIT 結論] V 成功！各個 Mask 子圖之間在結構上是完全斷開的。")

    print("="*70)

if __name__ == "__main__":
    audit_official_masks()