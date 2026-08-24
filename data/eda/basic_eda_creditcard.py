import os
import pandas as pd

def run_credit_card_eda():
    """
    針對具有實體意義特徵的信用卡詐騙資料集，進行結構探索的修正版腳本。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, '..', 'Kaggle_Credit_Card_Fraud.csv')
    
    print("==================================================")
    print("  信用卡詐騙資料集 - 實際欄位動態探索分析  ")
    print("==================================================")
    print(f"預期資料路徑: {dataset_path}\n")
    
    if not os.path.exists(dataset_path):
        print("錯誤：找不到指定的資料檔。請確認路徑是否正確。")
        return

    try:
        df = pd.read_csv(dataset_path)
        
        print("--- 基礎資料結構 ---")
        print(f"資料維度 (Shape): {df.shape} (列數, 欄位數)")
        print(f"欄位名稱: {df.columns.tolist()}\n")
        
        print("--- 統計摘要 (自動選取前 5 個數值特徵與標籤) ---")
        # 自動篩選出數值型態的欄位
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # 挑選前 5 個數值欄位
        cols_to_describe = numeric_cols[:5]
        
        # 如果 is_fraud 存在且還沒被選入，將其加入以觀察分佈
        if 'is_fraud' in df.columns and 'is_fraud' not in cols_to_describe:
            cols_to_describe.append('is_fraud')
            
        if cols_to_describe:
            print(df[cols_to_describe].describe().T)
        else:
            print("找不到任何數值型態的欄位可供統計。")
        print("\n")
        
        print("--- 類別型特徵 (Categorical Features) 觀察 ---")
        # 篩選出字串/類別型態的欄位
        cat_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()
        for col in cat_cols:
            unique_count = df[col].nunique()
            print(f"  - 欄位 '{col}' 共有 {unique_count} 種相異類別。")
            # 如果類別數量不多，印出前幾個最高頻的類別
            if unique_count <= 20:
                print(f"    高頻類別分佈: {df[col].value_counts().head(3).to_dict()}")
        print("\n")
        
        print("--- 標籤類別不平衡分析 (Class Distribution) ---")
        if 'is_fraud' in df.columns:
            class_counts = df['is_fraud'].value_counts()
            total_samples = len(df)
            for cls_val, count in class_counts.items():
                ratio = (count / total_samples) * 100
                print(f"  - 類別 {cls_val} (詐騙={cls_val}): {count} 筆資料 ({ratio:.4f}%)")
        else:
            print("警告：找不到 'is_fraud' 欄位，請確認標籤名稱。")
            
    except Exception as e:
        print(f"讀取或分析檔案時發生例外錯誤: {e}")
        return
        
    print("\n初步探索完成。請思考如何利用這些具備實體意義的特徵（如 merchant_category）來建構圖結構。")

if __name__ == '__main__':
    run_credit_card_eda()