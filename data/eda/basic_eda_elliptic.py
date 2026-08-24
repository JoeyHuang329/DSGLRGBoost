import os
import pandas as pd

def run_elliptic_txs_eda():
    """
    針對 Elliptic++ Dataset 進行結構探索的修正版腳本。
    修復了 features 檔案帶有 Header 所造成的 Dtype 錯誤。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(current_dir, '..', 'Elliptic++ Dataset')
    
    print("==================================================")
    print("  [國立台灣大學 資訊工程學系 圖機器學習實驗室]  ")
    print("  Elliptic 比特幣交易資料集 (txs) - 修正版探索  ")
    print("==================================================")
    print(f"預期資料夾路徑: {dataset_dir}\n")
    
    if not os.path.exists(dataset_dir):
        print("錯誤：找不到指定的資料夾。請確認路徑。")
        return

    target_files = {
        '節點標籤 (Classes)': 'txs_classes.csv',
        '圖結構邊界 (Edgelist)': 'txs_edgelist.csv',
        '節點特徵 (Features)': 'txs_features.csv'
    }

    for desc, filename in target_files.items():
        filepath = os.path.join(dataset_dir, filename)
        print(f"--- 載入 {desc}: {filename} ---")
        
        if not os.path.exists(filepath):
            print(f"  > 警告: 找不到檔案 {filename}")
            print("-" * 50)
            continue
            
        try:
            # 移除強制 header=None，讓 Pandas 自動推斷；加入 low_memory=False 避免記憶體區塊型態警告
            df = pd.read_csv(filepath, low_memory=False)
            
            print(f"  - 資料維度 (Shape): {df.shape}")
            
            if 'classes' in filename:
                class_col = df.columns[1] if len(df.columns) > 1 else df.columns[-1]
                print(f"  - 標籤欄位名稱: {class_col}")
                print(f"  - 標籤分佈 (Class Distribution):")
                class_counts = df[class_col].value_counts(dropna=False)
                for cls_val, count in class_counts.items():
                    print(f"    類別 '{cls_val}': {count} 筆")
                    
            elif 'edgelist' in filename:
                print("  - 研判: 這是 Source 到 Target 的有向邊。")
                print(f"  - 前 3 筆邊界:\n{df.head(3).to_string(index=False)}")
                
            elif 'features' in filename:
                # 第二個欄位通常是時間步 (Time step)，無論欄位名稱為何，取 index 1
                time_col_name = df.columns[1]
                print(f"  - 研判: 第 0 欄為 txId，第 1 欄 '{time_col_name}' 推測為時間步。")
                
                # 強制轉換為數值型態，若有無法轉換的字串則轉為 NaN，確保可計算極值
                time_series = pd.to_numeric(df[time_col_name], errors='coerce')
                print(f"  - '{time_col_name}' 的極值: Min={time_series.min()}, Max={time_series.max()}")
                
        except Exception as e:
            print(f"  > 讀取或分析時發生錯誤: {e}")
            
        print("-" * 50)

if __name__ == '__main__':
    run_elliptic_txs_eda()