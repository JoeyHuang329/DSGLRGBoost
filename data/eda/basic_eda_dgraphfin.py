import os
import numpy as np

def run_dgraphfin_eda():
    """
    初步探索 dgraphfin.npz 結構的腳本。
    此函數會讀取 .npz 檔案，並印出各欄位的資料型態、維度以及前幾筆資料以供觀察。
    """
    # 根據腳本所在位置 (data/eda/)，推導出 dgraphfin.npz 的相對路徑 (data/)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, '..', 'dgraphfin.npz')
    
    print("==================================================")
    print("  DGraph-Fin 金融詐騙資料集 - 初步結構探索分析  ")
    print("==================================================")
    print(f"預期資料路徑: {dataset_path}\n")
    
    if not os.path.exists(dataset_path):
        print("錯誤：找不到指定的資料檔。請確認您是否已經將 dgraphfin.npz 放置於 data/ 目錄下。")
        return

    try:
        # allow_pickle=True 是為了防止某些 npz 封裝了 python 物件
        with np.load(dataset_path, allow_pickle=True) as data:
            print(f"資料載入成功！檔案內包含的陣列鍵值 (Keys): {data.files}\n")
            
            for key in data.files:
                arr = data[key]
                print(f"--- 欄位名稱 (Key): '{key}' ---")
                
                # 處理純量或特例
                if not hasattr(arr, 'shape'):
                    print(f"  - 內容: {arr}")
                    print("-" * 50)
                    continue
                
                print(f"  - 維度 (Shape): {arr.shape}")
                print(f"  - 資料型別 (Dtype): {arr.dtype}")
                
                # 印出前 3 個元素來觀察資料樣貌
                if len(arr.shape) == 1:
                    print(f"  - 前 3 筆資料: {arr[:3]}")
                elif len(arr.shape) >= 2:
                    print(f"  - 前 3 筆資料:\n{arr[:3, :]}")
                
                # 嘗試判斷此欄位的物理意義
                if key == 'x':
                    print("  -> 研判：這極可能是節點的特徵矩陣 (Features)。")
                elif key == 'y':
                    print("  -> 研判：這極可能是節點的標籤 (Labels, 0=正常, 1=詐騙, 等等)。")
                elif key == 'edge_index':
                    print("  -> 研判：這極可能是邊的連結列表 (Source, Target)。")
                elif 'time' in key.lower() or 'step' in key.lower():
                    print("  -> 研判：這極可能就是我們在尋找的時間戳/時間步欄位！這對於動態圖分析至關重要。")
                elif 'edge_type' in key.lower() or 'edge_attr' in key.lower():
                    print("  -> 研判：這極可能是邊的屬性或種類，暗示圖中可能存在多種互動行為。")
                
                print("-" * 50)
                
    except Exception as e:
        print(f"載入檔案時發生例外錯誤: {e}")
        return
        
    print("初步探索完成。DGraph-Fin 是一個巨型圖，請根據上述的維度數據評估您的記憶體開銷。")

if __name__ == '__main__':
    run_dgraphfin_eda()