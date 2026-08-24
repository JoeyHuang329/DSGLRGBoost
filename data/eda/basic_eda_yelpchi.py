import os
import scipy.io
import numpy as np
import scipy.sparse as sp

def run_yelpchi_eda():
    """
    初步探索 YelpChi.mat 結構的腳本。
    此函數會讀取 .mat 檔案，並印出各欄位的資料型態、維度以及稀疏矩陣資訊。
    """
    # 根據腳本所在位置 (data/eda/)，推導出 YelpChi.mat 的相對路徑 (data/)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, '..', 'YelpChi.mat')
    
    print("==================================================")
    print("  YelpChi 詐騙偵測資料集 - 初步結構探索分析  ")
    print("==================================================")
    print(f"預期資料路徑: {dataset_path}\n")
    
    if not os.path.exists(dataset_path):
        print("錯誤：找不到指定的資料檔。請確認您是否已經將 YelpChi.mat 放置於 data/ 目錄下。")
        return

    # 載入 MAT 檔案
    try:
        data = scipy.io.loadmat(dataset_path)
        print("資料載入成功！開始解析內部欄位...\n")
    except Exception as e:
        print(f"載入檔案時發生例外錯誤: {e}")
        return

    # 迭代檢查檔案內的每一個 Key
    for key, value in data.items():
        # 略過 scipy.io.loadmat 自動生成的 metadata
        if key.startswith('__'):
            continue
            
        print(f"欄位名稱 (Key): {key}")
        print(f"  - 基礎型態: {type(value)}")
        
        # 針對圖資料中常見的 Numpy 陣列 (如特徵矩陣、標籤)
        if isinstance(value, np.ndarray):
            print(f"  - 維度 (Shape): {value.shape}")
            print(f"  - 資料型別 (Dtype): {value.dtype}")
            if value.size > 0:
                try:
                    print(f"  - 統計摘要: 最大值 = {np.max(value):.4f}, 最小值 = {np.min(value):.4f}")
                except TypeError:
                    print("  - 統計摘要: 該陣列包含無法直接計算極值的資料型別。")
                    
        # 針對圖資料中常見的稀疏矩陣 (如 YelpChi 特有的多重關係鄰接矩陣)
        elif sp.issparse(value):
            print(f"  - 稀疏矩陣維度: {value.shape}")
            print(f"  - 非零元素數量 (NNZ): {value.nnz}")
            # 增加精確度，因為 YelpChi 的某些圖可能會非常稀疏
            print(f"  - 稀疏度 (Sparsity): {(value.nnz / (value.shape[0] * value.shape[1])) * 100:.6f}%")
            print(f"  - 矩陣儲存格式: {value.format}")
            
        # 其他未知的資料結構
        else:
            print(f"  - 內容概覽: {str(value)[:100]}...")
            
        print("-" * 50)
        
    print("初步探索完成。請特別留意 YelpChi 特有的多重關係 (Multi-relation) 矩陣。")

if __name__ == '__main__':
    run_yelpchi_eda()