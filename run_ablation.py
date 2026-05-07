# 檔案位置：./run_ablation.py  (專案根目錄)
#
# 異質性符號圖拉普拉斯正則化的對照實驗驅動腳本。
#
# 使用方式
# ─────────────────────────────────────────────────────────
#   python3 run_ablation.py                  # 跑全部七組
#   python3 run_ablation.py --only A3        # 只跑 A3 (heterophily_only)
# ─────────────────────────────────────────────────────────

import os
import sys
import argparse
import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# 重用 train_v3 (原 train_c2_v2.py) 的所有資料管線函式
from train_v3 import (
    load_config, apply_v2_overrides, load_raw_data,
    build_oot_splits, _print_split_summary, audit_pipeline_integrity,
    determine_phase_end_cutoff,
    build_pit_snapshot_csr, run_signed_weight_pipeline,
    build_signed_laplacian,
    extract_graph_features, extract_graph_features_vectorized,
    build_augmented_features,
)
from utils.DSL5_signed_graph import FeatureDivergenceProfiler
from utils.ablation_runner import (
    AblationContext, LaplacianAblationRunner, LaplacianMutator
)


def build_ablation_context(config_path: str = 'configs/dgraph_fin.yaml') -> AblationContext:
    """執行 train_c2_v2 從 §1 到 §8 的所有資料管線，回傳 AblationContext。"""
    config = apply_v2_overrides(load_config(config_path))
    total_nodes = config['dataset']['total_nodes']

    # §1 載入 / §2 切分
    X_global, y_global, node_birth_times, src_arr, dst_arr, edge_ts = load_raw_data(config)
    train_idx, val_idx, test_idx = build_oot_splits(config, y_global, node_birth_times)
    _print_split_summary(y_global, train_idx, val_idx, test_idx)
    audit_pipeline_integrity(train_idx, val_idx, test_idx, edge_ts, config)

    # §3 Top-K 特徵
    profiler = FeatureDivergenceProfiler(config)
    top_k_indices, _ = profiler.profile_features(X_global[train_idx], y_global[train_idx])
    yaml_hetero = config.get('domain_rules', {}).get('hetero_anomaly_features', [])
    if not yaml_hetero and top_k_indices:
        config.setdefault('domain_rules', {})['hetero_anomaly_features'] = top_k_indices

    # §4 三快照 + 符號權重
    train_cutoff = determine_phase_end_cutoff('train', config)
    val_cutoff   = determine_phase_end_cutoff('val',   config)
    test_cutoff  = determine_phase_end_cutoff('test',  config)

    csr_train, vr_t, vc_t = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, train_cutoff, total_nodes, config, label="Train"
    )
    csr_train, _ = run_signed_weight_pipeline(
        csr_train, vr_t, vc_t, X_global, config, label="Train"
    )
    csr_val, vr_v, vc_v = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, val_cutoff, total_nodes, config, label="Val"
    )
    csr_val, _ = run_signed_weight_pipeline(
        csr_val, vr_v, vc_v, X_global, config, label="Val"
    )
    csr_test, vr_te, vc_te = build_pit_snapshot_csr(
        src_arr, dst_arr, edge_ts, test_cutoff, total_nodes, config, label="Test"
    )
    csr_test, _ = run_signed_weight_pipeline(
        csr_test, vr_te, vc_te, X_global, config, label="Test"
    )

    # §5 \tilde{L}
    L_tilde, _ = build_signed_laplacian(csr_train, config, label="Train")

    # §6 圖特徵
    train_label_mask = np.zeros(total_nodes, dtype=bool)
    train_label_mask[train_idx] = True
    X_g_tr = extract_graph_features(csr_train, train_idx, y_global, train_label_mask,
                                     total_nodes, config, label="Train")
    X_g_va = extract_graph_features(csr_val, val_idx, y_global, train_label_mask,
                                     total_nodes, config, label="Val")
    X_g_te = extract_graph_features(csr_test, test_idx, y_global, train_label_mask,
                                     total_nodes, config, label="Test")
    X_g_global = extract_graph_features_vectorized(
        csr_train, y_global, train_label_mask, total_nodes, label="Global"
    )

    # §7 24 維拼裝
    import numpy as _np
    X_train_aug  = build_augmented_features(X_global, X_g_tr, train_idx)
    X_val_aug    = build_augmented_features(X_global, X_g_va, val_idx)
    X_test_aug   = build_augmented_features(X_global, X_g_te, test_idx)
    X_global_aug = _np.concatenate([X_global, X_g_global], axis=1).astype(_np.float32)

    return AblationContext(
        config=config, L_tilde_base=L_tilde, train_idx=train_idx,
        X_train_aug=X_train_aug, y_train=y_global[train_idx].astype(_np.float32),
        X_val_aug=X_val_aug,     y_val=y_global[val_idx].astype(_np.float32),
        X_test_aug=X_test_aug,   y_test=y_global[test_idx].astype(_np.float32),
        X_global_aug=X_global_aug, total_nodes=total_nodes,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/dgraph_fin.yaml')
    parser.add_argument('--save-dir', default='runs/ablations')
    parser.add_argument('--only', default=None,
                        help="只跑特定 ablation (e.g. A3_heterophily_only)")
    args = parser.parse_args()

    print("\n" + "▒" * 78)
    print("▒  HETEROPHILY-AWARE LAPLACIAN ABLATION SUITE")
    print("▒  測試 §3.3.3 異質排斥力主張之核心宣稱")
    print("▒" * 78)

    ctx = build_ablation_context(args.config)
    runner = LaplacianAblationRunner(ctx, save_dir=args.save_dir)

    if args.only:
        # 自定義單跑
        L_base = ctx.L_tilde_base
        single_specs = {
            'A0_pure_focal':       (L_base, 0.0),
            'A1_default':          (L_base, None),
            'A2_homophily_only':   (LaplacianMutator.homophily_only(L_base), None),
            'A3_heterophily_only': (LaplacianMutator.heterophily_only(L_base), None),
            'A4_sign_shuffled':    (LaplacianMutator.sign_shuffled(L_base), None),
            'A5_node_permuted':    (LaplacianMutator.node_permuted(L_base), None),
            'A6_identity_topo':    (LaplacianMutator.identity_topo(L_base), None),
        }
        if args.only not in single_specs:
            print(f"!! 未知的 ablation 名稱：{args.only}")
            print(f"   可選：{list(single_specs.keys())}")
            sys.exit(1)
        L_t, l_ovr = single_specs[args.only]
        runner.run_custom(args.only, L_t, l_ovr)
    else:
        runner.run_all()


if __name__ == '__main__':
    main()
