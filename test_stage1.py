from data_loaders.dgraph_loader import DGraphFinLoader

if __name__ == "__main__":
    config = {'raw_data_path': 'data/raw/dgraphfin.npz'}
    loader = DGraphFinLoader(config)
    X, edges, y = loader.execute_pipeline()
    print("第一階段管線測試成功！等待進入第二階段。")