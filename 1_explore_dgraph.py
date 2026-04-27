# explore_dgraph.py
import numpy as np
import os

def inspect_npz(file_path):
    print(f"========== 啟動 DGraph-Fin 勘探 ==========")
    if not os.path.exists(file_path):
        print(f"找不到檔案: {file_path}")
        return

    try:
        # allow_pickle=True 是為了防止某些 npz 封裝了 python 物件
        with np.load(file_path, allow_pickle=True) as data:
            print(f"成功載入 NPZ。檔案內包含的陣列鍵值 (Keys): {data.files}\n")
            
            for key in data.files:
                arr = data[key]
                print(f"--- Key: '{key}' ---")
                
                # 處理純量或特例
                if not hasattr(arr, 'shape'):
                    print(f"  內容: {arr}")
                    continue
                
                print(f"  形狀 (Shape): {arr.shape}")
                print(f"  資料型別 (Dtype): {arr.dtype}")
                
                # 印出前 3 個元素來觀察資料樣貌
                if len(arr.shape) == 1:
                    print(f"  前 3 筆資料: {arr[:3]}")
                elif len(arr.shape) == 2:
                    print(f"  前 3 筆資料:\n{arr[:3, :]}")
                
                # 嘗試判斷此欄位的物理意義
                if key == 'x':
                    print("  -> 研判：這極可能是節點的特徵矩陣 (Features)。")
                elif key == 'y':
                    print("  -> 研判：這極可能是節點的標籤 (Labels, 0=正常, 1=詐騙, 等等)。")
                elif key == 'edge_index':
                    print("  -> 研判：這極可能是邊的連結列表 (Source, Target)。")
                elif 'time' in key.lower() or 'step' in key.lower():
                    print("  -> ⭐ 研判：這極可能就是我們在尋找的時間戳/時間步欄位！")
                
                print("")
                
    except Exception as e:
        print(f"讀取失敗: {e}")

if __name__ == "__main__":
    raw_path = "data/raw/dgraphfin.npz"
    inspect_npz(raw_path)