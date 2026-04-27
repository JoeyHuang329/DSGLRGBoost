# test_stage_3_6.py
import yaml
from data_loaders.dgraph_loader import DGraphFinLoader
from utils.DS32_data_splitter import TemporalDataSplitter
from utils.DS33_graph_ops import TemporalGraphBuilder
from utils.DS36_auditor import DataLeakageAuditor

def execute_final_audit():
    # 1. 初始化與資料載入
    with open('configs/dgraph_fin.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    loader = DGraphFinLoader(config)
    loader.load_raw_data()
    loader.enforce_time_sorting()
    labels = loader.get_labels()
    node_birth_times = loader._node_birth_times
    temporal_edges = loader.get_temporal_edges()
    
    # 2. 節點切分 (3.2)
    splitter = TemporalDataSplitter(config)
    split_mask = splitter.generate_split_mask(labels, node_birth_times)
    
    # 3. 邊界截斷 (3.3)
    builder = TemporalGraphBuilder(config)
    train_edges = builder.extract_snapshot(temporal_edges, phase='train')
    
    # 4. 啟動終極稽核 (3.6)
    if config.get('audit_pipeline', {}).get('enable_strict_leakage_audit', True):
        auditor = DataLeakageAuditor(config)
        auditor.execute_audit(split_mask, train_edges)

if __name__ == "__main__":
    execute_final_audit()