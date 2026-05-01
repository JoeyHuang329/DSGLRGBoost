# 1_explore_dgraph.py
import numpy as np
import os
import glob

def inspect_raw_data_dir(raw_dir="data/raw"):
    print("="*70)
    print(f" 啟動 DGraph-Fin 全目錄資料勘探 (支援 .npz 與 .npy)")
    print("="*70)

    if not os.path.exists(raw_dir):
        print(f"[錯誤] 找不到目錄: {raw_dir}")
        return

    # 搜尋目錄下的所有 npz 與 npy 檔案
    target_files = glob.glob(os.path.join(raw_dir, "*.npz")) + glob.glob(os.path.join(raw_dir, "*.npy"))
    
    if not target_files:
        print(f"在 {raw_dir} 中找不到任何 .npz 或 .npy 檔案。")
        return

    # 按照檔名字母排序，讓輸出較有條理
    for file_path in sorted(target_files):
        print("\n" + "="*70)
        print(f" # 勘探檔案: {os.path.basename(file_path)}")
        print("="*70)
        
        try:
            # 處理 NPZ 檔案 (Dictionary of Arrays)
            if file_path.endswith('.npz'):
                with np.load(file_path, allow_pickle=True) as data:
                    print(f"V 成功載入 NPZ。包含的陣列鍵值 (Keys): {data.files}\n")
                    for key in data.files:
                        arr = data[key]
                        _print_array_info(key, arr)
                        
            # 處理 NPY 檔案 (Single Array)
            elif file_path.endswith('.npy'):
                arr = np.load(file_path, allow_pickle=True)
                # 使用檔名作為 Key 名稱
                key_name = os.path.basename(file_path).replace('.npy', '')
                print(f"V 成功載入 NPY。這是一個單一陣列檔案。\n")
                _print_array_info(key_name, arr)
                
        except Exception as e:
            print(f"X [錯誤] 讀取檔案 {file_path} 時發生嚴重錯誤: {e}")

def _print_array_info(name, arr):
    print(f"--- 陣列/欄位: '{name}' ---")
    
    # 處理純量或非 Numpy Array 特例
    if not hasattr(arr, 'shape'):
        print(f"  內容: {arr}")
        return
    
    print(f"  形狀 (Shape): {arr.shape}")
    print(f"  資料型別 (Dtype): {arr.dtype}")
    
    # 印出前 3 個元素來觀察資料樣貌
    if len(arr.shape) == 1:
        print(f"  前 3 筆資料: {arr[:3]}")
    elif len(arr.shape) >= 2:
        print(f"  前 3 筆資料:\n{arr[:3, :]}")

if __name__ == "__main__":
    inspect_raw_data_dir()