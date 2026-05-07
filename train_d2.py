# ════════════════════════════════════════════════════════════════════════════════
#  train_d2.py
#  ──────────────────────────────────────────────────────────────────────────────
#  消融研究階段 D2：D1 + 靜態 PIT 結構特徵增強
#  Ablation Study Stage D2: D1 + Static PIT Topological Feature Augmentation
# ════════════════════════════════════════════════════════════════════════════════
#
#  學術定位 (Academic Positioning)
#  ─────────────────────────────────
#  本腳本為 d1 之上的「最小可行增量」(Minimum Viable Increment)：在 d1 的「靜態
#  圖拉普拉斯正則化」之上，僅且僅僅加入 DSL3/DSL4 所定義的「PIT 歷史結構特徵」
#  (Point-in-Time Historical Structural Features) 這一單一變因。其目的在於：
#  在控制其他變因下，精準量化「結構特徵作為 GBDT 表格輸入」對 AUCPR 的邊際貢獻
#  (Marginal Contribution of Structural Features as Tabular Inputs)。
#
#  d2 vs d1 的唯一差異 (Single-Variable Isolation)
#  ──────────────────────────────────────────────────
#    [+]  在 17 維原始特徵之上 concat 3 維 PIT 結構特徵：
#         hist_in_degree, hist_out_degree, hist_total_degree
#         全部以 train_end 切點的圖快照計算 (snapshot 嚴格防穿越)
#    [=]  其餘所有元素與 d1 完全相同：
#         圖建構 (二元同質鄰接)、Laplacian、目標函數、EMA Cache、超參、評估指標
#
#  d2 與最終 DSGLRGBoost 的「故意省略」項 (Deliberate Omissions for Ablation)
#  ─────────────────────────────────────────────────────────────────────────
#    [✗]  動態符號邊權重 (DSL5)：本階段所有邊權重統一設為 +1.0
#         ── 為避免 ablation 信號污染，本腳本徹底不 import utils.DSL5_signed_graph
#    [✗]  PIT 動態時間窗模擬 (DSL3 PointInTimeSimulator)：本階段為靜態快照
#    [✗]  Batch-Window 訓練策略：本階段採全集單視窗訓練
#    [✗]  動態正則化閘門 (Adaptive λ Gating)：本階段 λ 為固定常數
#
#  研究計畫對應章節 (Mapping to Research Proposal)
#  ─────────────────────────────────────────────────
#    §3.3.1  符號圖拉普拉斯之拓樸定義      → DSL6 完整流程 (退化為 unsigned)
#    §3.3.2  全局對抗性目標函數之建構      → DSL7 LaplacianObjectiveFactory
#    §3.3.3  反過度平滑之數學證明          → 本階段邊權 = +1.0，僅展現「同質性
#                                             聚合」半邊；異質性排斥力場留待 c2/c3
#    §3.4.1  梯度耦合困境                  → 由 DSL8 EMA Cache 解耦
#    §3.4.2  前一輪樹逼近法 (Lagged)       → GlobalGraphUpdateCallback
#    §3.4.3  毫秒級 SpMV 引擎              → DSL7 SpMVTopologicalEngine
#    §3.5    結構特徵化 (Structural Featurization, NEW in d2)
#                                          → DSL3 TopologicalFeatureExtractor
#                                            產生 hist_in/out/total_degree
#
#  公平性宣示 (Fairness Declaration)
#  ───────────────────────────────────
#    本腳本與 d1 共用：相同 OOT 切分邏輯、相同圖快照截斷、相同 max_depth /
#    learning_rate / subsample / colsample_bytree、相同 ExtendedMetricsEvaluator。
#    任何超越 d1 的 AUCPR 增益均可單一歸因於『PIT 歷史結構特徵』作為 tabular
#    輸入的邊際貢獻 (而非圖正則化或符號機制)。
#
#  PIT 結構特徵的「靜態快照」設計 (Static-Snapshot Design Decision)
#  ─────────────────────────────────────────────────────────────────────
#    一個容易被誤解的設計決策：本階段對「所有節點」(train/val/test) 一視同仁地
#    使用「train_end 時間切點」的圖快照來計算度數，而非分別用 val_end / test_end
#    切點。理由如下：
#      (1) 嚴格防穿越：train_end 是訓練時所能見到的最遠時間點，所有節點都用
#          這個切點的度數，可確保 val/test 節點在訓練期間「看不到自己未來的
#          鄰居」，符合 transductive 但不穿越的學術規範。
#      (2) 鎖定 ablation 變因：若 val 用 val_end、test 用 test_end，會引入
#          「度數隨時間漂移」這個額外變因，污染 d2 vs d1 的純粹比較。動態
#          時間窗推論將留待 d3 / v3 處理。
#      (3) 工程簡潔：單一靜態快照可重用 DSL6 已建構的鄰接矩陣 W_csr，無需
#          重複截斷與重建。
#
#  評估指標升級 (Metric Suite Upgrade — utils/metrics_extended.py)
#  ──────────────────────────────────────────────────────────────────
#    本版本使用 ExtendedMetricsEvaluator，提供：
#      [+] Threshold 自動挑選 ── val 集 PR 曲線最大 F1 點，再套用至 val + test
#                              (避免在 test 上挑 threshold 的循環論證)
#      [+] F1 95% 信賴區間   ── 1000 輪 percentile bootstrap (純 numpy 向量化)
#      [+] Confusion Matrix  ── TP / FP / FN / TN 完整四宮格
#      [+] Precision / Recall (point estimate at selected threshold)
#    保留原有：AP / AUCPR / ROC_AUC / Recall@1% / Recall@5%
#
#  自足性宣示 (Self-Containment Declaration)
#  ────────────────────────────────────────────
#    本腳本對 utils/ 的相依嚴格收斂為四者：
#      - utils.metrics_extended       (評估指標)
#      - utils.DSL3_oot_split         (TopologicalFeatureExtractor — 新增)
#      - utils.DSL6_signed_laplacian  (圖拉普拉斯建構)
#      - utils.DSL8_lagged_caching    (EMA 全域快取與 Callback)
#    [✗ 不 import] utils.DSL5_signed_graph：避免「壓符號為 0」的隱性依賴，使
#    d2 vs c2 的 ablation 邊界在 import 層級就清楚可見。
#    HardwareProfiler 已內聯重實作 (見下方 _InlineHardwareProfiler)。
#
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
import yaml
import time
import os
import sys
from typing import Tuple, Dict, Any

# ─── 專案根目錄路徑校準 ────────────────────────────────────────────────────────
# 確保無論從何處執行均可正確 import utils 與 models
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# 共用評估工具 (與 baseline 完全對齊)
#   * ExtendedMetricsEvaluator: 升級版指標套組，內建「val 挑 best-F1 → 套用 val+test」
#     協議；補完 F1+CI / CM / Precision / Recall，並保留 AP/AUCPR/ROC_AUC/Recall@K
from utils.metrics_extended import ExtendedMetricsEvaluator

# PIT 結構特徵萃取器 (DSL3，d2 唯一新增於 d1 之外的相依)
#   * TopologicalFeatureExtractor: 給定一張圖快照 (snapshot edges)，一次性算出
#     全集 N 個節點的 in-degree / out-degree / total-degree，輸出對齊到節點 ID
#     的 DataFrame。本階段在 train_end 時點呼叫一次，產生靜態結構特徵。
#
#   設計鎖定：本腳本「絕對不」import utils.DSL5_signed_graph。這個 import 邊界
#   就是 d2 vs c2 在程式碼層級的物理分隔線，使審查者可以在不執行程式的情況下
#   立即驗證 ablation 設計的純粹性。
from utils.DSL3_oot_split import TopologicalFeatureExtractor

# 圖拉普拉斯建構流程 (DSL6 全套)
from utils.DSL6_signed_laplacian import (
    SignedMatrixValidator,        # §6.1 物理邊界與 NaN/Inf 防線
    AbsoluteDegreeExtractor,      # §6.2 絕對度數萃取 (符號抵銷防護)
    DiagonalMatrixBuilder,        # §6.3 稀疏對角矩陣建構
    SignedLaplacianGenerator,     # §6.4 L̄ = D̄ − W
    SymmetricNormalizer,          # §6.5 L̃ = D̄^{−1/2} L̄ D̄^{−1/2}
    SpMVLayoutOptimizer,          # §6.6 CSR 佈局極致優化
)

# 自定義目標函數工廠 (整合 DSL7 + DSL8)
from models.laplacian_booster import LaplacianObjectiveFactory

# EMA 全域快取與 Callback (DSL8)
from utils.DSL8_lagged_caching import (
    EMAGlobalPredictionCacheManager,
    GlobalGraphUpdateCallback,
)


# ══════════════════════════════════════════════════════════════════════════════
#  內聯記憶體探針 (取代 utils.metrics.HardwareProfiler)
#  ──────────────────────────────────────────────────────────────────────────────
#  為何內聯化 (Why Inline)？
#    現行 utils/ 目錄已不再保留 metrics.py，只剩 metrics_extended.py。
#    為避免 ImportError 並使本腳本自足可運行 (self-contained)，將原
#    HardwareProfiler 輕量化重實作於此。對外 API 與原版完全相容：
#      profiler = _InlineHardwareProfiler()
#      profiler.start()
#      ... 推論程式 ...
#      hw_metrics = profiler.stop()  # 回傳 {key: float_in_MB}
#
#  追蹤精度 (Tracking Precision)
#    使用 psutil.Process().memory_info().rss 取得當下 RSS。在 start()/sample()
#    /stop() 三個取樣點維護 peak。對於推論期間 (~ 數百毫秒至數秒) 已足夠精確；
#    若您需要 kernel-level 高水位 (high-watermark)，可在 Linux 上改讀
#    /proc/self/status 的 VmHWM 欄位 (本實作未涵蓋此 OS-specific 路徑)。
# ══════════════════════════════════════════════════════════════════════════════

class _InlineHardwareProfiler:
    """輕量級 RSS 追蹤器，內聯實作以解除對 utils.metrics 的相依。"""

    def __init__(self):
        try:
            import psutil
            self._proc = psutil.Process()
        except ImportError as e:
            raise ImportError(
                "_InlineHardwareProfiler 需要 psutil；請執行 "
                "`pip install psutil` 後重試。"
            ) from e
        self._initial_mb = 0.0
        self._peak_mb    = 0.0
        self._running    = False

    def _cur_mb(self) -> float:
        """取得當下行程的 RSS (MB)。"""
        return self._proc.memory_info().rss / (1024 ** 2)

    def start(self) -> None:
        self._initial_mb = self._cur_mb()
        self._peak_mb    = self._initial_mb
        self._running    = True

    def sample(self) -> None:
        """可選：在多個推論步驟之間呼叫，更新 peak。"""
        if self._running:
            cur = self._cur_mb()
            if cur > self._peak_mb:
                self._peak_mb = cur

    def stop(self) -> Dict[str, float]:
        if not self._running:
            return {}
        final_mb = self._cur_mb()
        if final_mb > self._peak_mb:
            self._peak_mb = final_mb
        self._running = False
        return {
            'rss_before_mb': self._initial_mb,
            'rss_after_mb':  final_mb,
            'rss_peak_mb':   self._peak_mb,
            'rss_delta_mb':  final_mb - self._initial_mb,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  Phase 0  共用工具：設定載入與資料管線 (與 tabular_xgboost.py 100% 對齊)
# ══════════════════════════════════════════════════════════════════════════════

def load_config(config_path: str) -> dict:
    """載入 YAML 設定檔。"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _derive_node_birth_times(
        src_arr:            np.ndarray,
        dst_arr:            np.ndarray,
        edge_timestamps:    np.ndarray,
        total_nodes:        int,
        warmup_placeholder: int = -1) -> np.ndarray:
    """
    從邊界時間戳記推算每個節點的 birth time（首次出現於任一邊的時間戳）。

    本函式邏輯與 tabular_xgboost.py 中之 _derive_node_birth_times 完全一致，
    確保 d1 與 baseline 共享同一份 OOT 切分；任何 AUCPR 差異均不會源自切分偏差。
    """
    print(f"\n-> [Node Birth Time] 從 {len(edge_timestamps):,} 條邊推算節點 birth time...")
    t_start = time.perf_counter()

    node_birth_times = np.full(total_nodes, np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(node_birth_times, src_arr, edge_timestamps)
    np.minimum.at(node_birth_times, dst_arr, edge_timestamps)

    isolated_mask = (node_birth_times == np.iinfo(np.int32).max)
    node_birth_times[isolated_mask] = warmup_placeholder
    node_birth_times = node_birth_times.astype(np.int32)

    elapsed = (time.perf_counter() - t_start) * 1000
    print(f"   * 耗時: {elapsed:.2f} ms")
    print(f"   * 孤立節點 (birth time={warmup_placeholder}): {np.sum(isolated_mask):,}")
    print(f"   * 有效節點: {np.sum(~isolated_mask):,}")

    return node_birth_times


def load_raw_data(config: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    從 dgraphfin.npz 載入原始資料。

    本函式擴展自 tabular_xgboost.py 中之 load_raw_data：
      [+] 額外回傳 edge_timestamps_raw (供後續靜態圖建構截斷未來邊使用)

    回傳:
        X_global, y_global, node_birth_times, src_arr, dst_arr, edge_timestamps
    """
    npz_path    = config.get('dataset', {}).get('raw_data_path', 'data/raw/dgraphfin.npz')
    total_nodes = config.get('dataset', {}).get('total_nodes', 3700550)
    warmup_end  = config['temporal_splits']['warmup_end']

    print(f"-> [Memory] 載入資料：{npz_path}")
    t0 = time.perf_counter()
    with np.load(npz_path) as data:
        X_raw               = data['x'].astype(np.float32)   # float32 節省一半記憶體
        y_raw               = data['y']
        edge_index_raw      = data['edge_index']
        edge_timestamps_raw = data['edge_timestamp'].astype(np.int32)
    print(f"   * 耗時: {time.perf_counter() - t0:.2f} 秒")
    print(f"   * X 形狀: {X_raw.shape} | y 形狀: {y_raw.shape}")
    print(f"   * 邊數: {edge_index_raw.shape}")

    # 邊界方向正規化（兼容 [2, |E|] 與 [|E|, 2] 兩種儲存格式）
    if edge_index_raw.shape[0] == 2:
        src_arr = edge_index_raw[0].astype(np.int32)
        dst_arr = edge_index_raw[1].astype(np.int32)
    else:
        src_arr = edge_index_raw[:, 0].astype(np.int32)
        dst_arr = edge_index_raw[:, 1].astype(np.int32)

    node_birth_times = _derive_node_birth_times(
        src_arr, dst_arr, edge_timestamps_raw, total_nodes,
        warmup_placeholder=warmup_end,
    )

    return X_raw, y_raw, node_birth_times, src_arr, dst_arr, edge_timestamps_raw


def build_oot_splits(
        config:           dict,
        y_global:         np.ndarray,
        node_birth_times: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    OOT 切分（與 tabular_xgboost.py / DSL3 邏輯完全對齊）。

    切分定義
    --------
    Train : warmup_end < birth_time <= train_end  且 label ∈ {0, 1}
    Val   : train_end  < birth_time <= val_end    且 label ∈ {0, 1}
    Test  : val_end    < birth_time <= test_end   且 label ∈ {0, 1}
    """
    warmup_end = config['temporal_splits']['warmup_end']
    train_end  = config['temporal_splits']['train_end']
    val_end    = config['temporal_splits']['val_end']
    test_end   = config['temporal_splits']['test_end']

    is_labeled = np.isin(y_global, [0, 1])

    train_mask = is_labeled & (node_birth_times > warmup_end) & (node_birth_times <= train_end)
    val_mask   = is_labeled & (node_birth_times > train_end)  & (node_birth_times <= val_end)
    test_mask  = is_labeled & (node_birth_times > val_end)    & (node_birth_times <= test_end)

    return np.where(train_mask)[0], np.where(val_mask)[0], np.where(test_mask)[0]


def _print_split_summary(
        y_global:  np.ndarray,
        train_idx: np.ndarray,
        val_idx:   np.ndarray,
        test_idx:  np.ndarray) -> None:
    """印出 Train / Val / Test 的節點數量與詐騙比例（與 baseline 對齊以利交叉稽核）。"""
    def _fmt(name, idx):
        y = y_global[idx]
        n_fraud = int(np.sum(y == 1))
        ratio   = n_fraud / len(idx) * 100 if len(idx) > 0 else 0
        print(f"   * {name:<6}: {len(idx):>9,} 節點 | 詐騙: {n_fraud:>6,} ({ratio:.2f}%)")

    print("\n-> [Split Summary] OOT 切分結果（須與 tabular_xgboost.py 完全一致）：")
    _fmt("Train", train_idx)
    _fmt("Val",   val_idx)
    _fmt("Test",  test_idx)


# ══════════════════════════════════════════════════════════════════════════════
#  Phase 1  靜態圖快照建構 (Static Graph Snapshot Construction)
#  ──────────────────────────────────────────────────────────────────────────────
#  本階段對應研究計畫 §3.2 的弱化版本：
#  在 d1 階段，我們僅執行「物理性未來邊截斷」，而不執行：
#    (a) 動態符號邊權重分析 (DSL5)
#    (b) PIT 動態時間窗推進
#  這是 ablation 設計：我們先驗證「靜態同質圖」是否就足以帶來 AUCPR 增益，
#  再於 d2 階段疊加動態符號權重以分離增益來源。
# ══════════════════════════════════════════════════════════════════════════════

def build_static_unsigned_snapshot(
        src_arr:         np.ndarray,
        dst_arr:         np.ndarray,
        edge_timestamps: np.ndarray,
        total_nodes:     int,
        cutoff_time:     int,
        is_directed:     bool = True) -> sp.csr_matrix:
    """
    建構 d1 專用的靜態未簽署稀疏鄰接矩陣 W。

    工程脈絡
    ────────
    1. **未來邊截斷 (Future Edge Truncation)**：嚴格僅保留 timestamp ≤ cutoff_time
       的邊。對應 DSL3 §TemporalGraphBuilder.extract_snapshot 的核心物理防線，
       徹底阻絕「Val/Test 拓樸資訊穿越進訓練圖」的災難。

    2. **權重統一 +1.0 (Unsigned Edge Weight)**：在 d1 階段刻意捨棄 DSL5 的動態
       符號邊權重，所有邊權重設為 +1.0。從圖論觀點，此即標準 unsigned graph；
       套入 DSL6 的 signed laplacian 框架後，會自動退化為傳統 graph laplacian
       (因為 |w| = w 對所有邊恆成立)。如此設計確保 d1 單純展示「同質性平滑力」
       (homophilic smoothing)，而異質性排斥力 (heterophilic repulsion) 將留待
       d2 階段引入動態符號權重時才會啟動。

    3. **對稱化 (Symmetrization)**：DGraph-Fin 雖標註為 directed，但圖拉普拉斯
       的對稱半正定性 (Symmetric PSD) 要求底層鄰接矩陣對稱。我們透過將每條
       (src, dst) 邊同時注入 (dst, src) 來達成對稱化。

    4. **CSR 格式直出**：直接以 COO 建構並 .tocsr() 轉換，省略中介資料結構，
       為後續 DSL6 流程預留高效的記憶體佈局。

    回傳
    ────
        W: (N, N) 對稱 CSR 稀疏矩陣，所有非零元素值為 +1.0
    """
    print(f"\n-> [Static Snapshot] 啟動拓樸快照建構 (cutoff_time = {cutoff_time})")
    t_start = time.perf_counter()

    # ── 步驟 1：物理性未來邊截斷 ─────────────────────────────────────────────
    valid_mask = edge_timestamps <= cutoff_time
    src_kept = src_arr[valid_mask]
    dst_kept = dst_arr[valid_mask]

    n_total = len(src_arr)
    n_kept  = len(src_kept)
    n_drop  = n_total - n_kept
    print(f"   * 全局邊數: {n_total:,}")
    print(f"   * 快照保留 (t ≤ {cutoff_time}): {n_kept:,}")
    print(f"   * 物理剔除未來邊: {n_drop:,} ({n_drop/n_total*100:.2f}%)")

    assert n_kept > 0, "致命錯誤：截斷後快照中沒有任何邊，無法建構圖拉普拉斯！"

    # ── 步驟 2：對稱化（透過雙向邊注入）─────────────────────────────────────
    # DSL6 的 SignedLaplacianGenerator 需要 W 為對稱矩陣以保證 L̄ 為對稱半正定
    if is_directed:
        rows = np.concatenate([src_kept, dst_kept])
        cols = np.concatenate([dst_kept, src_kept])
        print(f"   * 已執行對稱化：directed → undirected (邊數翻倍至 {len(rows):,})")
    else:
        rows = src_kept
        cols = dst_kept

    # ── 步驟 3：權重統一為 +1.0 (d1 階段的 unsigned 設計)──────────────────────
    weights = np.ones(len(rows), dtype=np.float32)

    # ── 步驟 4：COO → CSR，並合併重複邊 ─────────────────────────────────────
    # 重複邊會被 .tocsr() 自動加總；這正符合 DGraph-Fin 多重邊代表「多次互動」
    # 的物理意義 (例如同一對使用者多次轉帳)。但為避免權重爆炸 (>1.0)，我們
    # 在 CSR 化後將 data 重新裁剪回 [0, 1]
    W = sp.coo_matrix((weights, (rows, cols)), shape=(total_nodes, total_nodes)).tocsr()
    W.sum_duplicates()
    # 將累加的多重邊權重「飽和化」回 1.0（保留連線存在性，但不放大同質性力場）
    W.data = np.minimum(W.data, 1.0)
    W.eliminate_zeros()
    W.sort_indices()

    elapsed = (time.perf_counter() - t_start) * 1000
    print(f"   * 最終 W 形狀: {W.shape} | NNZ: {W.nnz:,}")
    print(f"   * 權重範圍: [{W.data.min():.4f}, {W.data.max():.4f}] (應全為 1.0)")
    print(f"   * 對稱性檢驗: {'通過' if (W != W.T).nnz == 0 else '失敗（非對稱）'}")
    print(f"   * 耗時: {elapsed:.2f} ms")

    return W


# ══════════════════════════════════════════════════════════════════════════════
#  Phase 1.5  PIT 結構特徵增強 (NEW in d2)
#  ──────────────────────────────────────────────────────────────────────────────
#  對應研究計畫 §3.5：結構特徵化 (Structural Featurization)
#
#  本 Phase 是 d2 與 d1 在程式碼層級唯一的差異點。產生 3 維「歷史度數特徵」並
#  concat 到 17 維原始特徵之後，使 X_global 從 (N, 17) 擴展為 (N, 20)。
#
#  數學定義 (給定 train_end 切點的歷史邊集 E_T)
#  ────────────────────────────────────────────────
#       hist_out_degree(i) = |{ j : (i, j) ∈ E_T }|     (i 作為 source 的次數)
#       hist_in_degree(i)  = |{ j : (j, i) ∈ E_T }|     (i 作為 target 的次數)
#       hist_total_degree(i) = hist_out_degree(i) + hist_in_degree(i)
#
#  學術論證 (為什麼這比「邊計算邊用」更乾淨)
#  ────────────────────────────────────────────
#    替代方案 A：在訓練/推論的每一步重算度數 (例如 PITTemporalPipeline)
#      → 引入「度數隨時間漂移」的額外變因，污染 d2 vs d1 的 ablation 信號
#    替代方案 B：用全集 E (含未來邊) 算度數
#      → 嚴重資訊穿越，等於把 val/test 的未來連線提前洩漏給訓練
#    本 Phase 採用：用 train_end 切點快照算度數，套用到所有節點
#      → 統一 transductive 視角，無穿越，無變因污染
#
#  記憶體與運算複雜度 (Cost Analysis)
#  ──────────────────────────────────────
#    - 度數計算:  O(|E_T|) (純 value_counts，scipy/pandas 底層 C++)
#    - 額外記憶體: 3 × N × 4 bytes ≈ 44 MB (DGraph-Fin: N=3.7M, int32)
#    - X_global 擴展: (3.7M, 17) → (3.7M, 20)，約 +44 MB float32
#    - 對 XGBoost 的影響: max_depth=6 下，多 3 個候選特徵不會明顯延長訓練
# ══════════════════════════════════════════════════════════════════════════════

def augment_with_pit_structural_features(
        config:          dict,
        X_global:        np.ndarray,
        src_arr:         np.ndarray,
        dst_arr:         np.ndarray,
        edge_timestamps: np.ndarray,
        cutoff_time:     int) -> np.ndarray:
    """
    將「PIT 歷史結構特徵」concat 到原始特徵矩陣後方，產出增強後的 X_global。

    Parameters
    ──────────
    config          : 主配置 dict，會讀取 dataset.total_nodes 與
                       feature_engineering.degree_types
    X_global        : 原始 17 維特徵 (N, 17)，float32
    src_arr         : 全集邊 source 端 (E,)，int32
    dst_arr         : 全集邊 target 端 (E,)，int32
    edge_timestamps : 全集邊時間戳 (E,)，int32
    cutoff_time     : 結構特徵的時間切點 (在 d2 中固定為 train_end)

    Returns
    ───────
    X_augmented : (N, 17 + k) 的 float32 矩陣，k ∈ {1, 2, 3} 視 degree_types 設定

    工程注意事項
    ─────────────
      * 對 train_end 之後出現的節點 (val/test 節點)，其度數計算結果為 0。這正是
        我們要的物理意義：「在訓練可見時間點，這個節點根本還沒誕生，所以結構
        特徵為零向量」。XGBoost 的樹模型完全有能力學會「度數=0」這個 pattern
        對應「新生節點」的語意。
      * 為避免將整張 NumPy 邊列表轉 DataFrame 帶來的記憶體峰值，本實作先用
        bool mask 截斷，再僅將「截斷後」的子集轉 DataFrame，避免在 4.5GB 的
        全集邊列表上做物件化操作。
    """
    print("\n" + "=" * 70)
    print(f"[Phase 1.5] PIT 結構特徵增強 (NEW in d2) | cutoff_time = {cutoff_time}")
    print("=" * 70)

    t_start = time.perf_counter()
    total_nodes = config.get('dataset', {}).get('total_nodes', X_global.shape[0])

    # ── 步驟 1：物理截斷邊集 (與 Phase 1 完全一致的截斷規則) ─────────────────
    # 這保證了結構特徵與 Laplacian 矩陣使用「完全相同的歷史視角」，避免兩種
    # 圖資訊源（特徵側 vs 正則化側）出現時間錯位。
    print(f"\n-> [Step 1] 截斷至 timestamp ≤ {cutoff_time} (transductive but no leakage)...")
    edge_mask = (edge_timestamps <= cutoff_time)
    n_edges_total = len(edge_timestamps)
    n_edges_kept  = int(edge_mask.sum())
    print(f"   * 全集邊數      : {n_edges_total:,}")
    print(f"   * 截斷後保留    : {n_edges_kept:,} ({n_edges_kept/n_edges_total*100:.2f}%)")

    # ── 步驟 2：建構 DSL3.TopologicalFeatureExtractor 所需的 DataFrame ───────
    # DSL3 的 API 期望 DataFrame 帶 'source' / 'target' 欄位。我們只把「截斷後」
    # 的子集轉 DataFrame，避免全集物件化造成的記憶體峰值。
    print(f"\n-> [Step 2] 包裝為 DSL3 期望的 DataFrame 格式...")
    snapshot_edges = pd.DataFrame({
        'source': src_arr[edge_mask],
        'target': dst_arr[edge_mask],
    })
    snapshot_mem_mb = snapshot_edges.memory_usage(deep=True).sum() / (1024 ** 2)
    print(f"   * Snapshot DataFrame 記憶體佔用: {snapshot_mem_mb:.2f} MB")

    # ── 步驟 3：呼叫 DSL3.TopologicalFeatureExtractor 計算結構特徵 ───────────
    # 注意：傳入 phase='train' 是「特徵命名」用，不會影響數值計算。我們選用
    # 'train' 做為命名後綴，是因為這份特徵是用 train_end 切點算出來的，命名
    # 上應與其物理意義一致。
    print(f"\n-> [Step 3] DSL3.TopologicalFeatureExtractor 萃取歷史度數...")
    extractor = TopologicalFeatureExtractor(config, total_nodes=total_nodes)
    degree_df = extractor.compute_historical_degrees(snapshot_edges, phase='train')

    # ── 步驟 4：DataFrame → NumPy 並 concat 到 X_global ──────────────────────
    # degree_df 的 index 是 0..N-1 (extractor 內部已 reindex 對齊)，所以可以直接
    # 取 .values 得到 (N, k) 的陣列，無須再排序。
    print(f"\n-> [Step 4] 結構特徵轉 NumPy 並 concat 到 X_global...")
    structural = degree_df.values.astype(np.float32)
    assert structural.shape[0] == X_global.shape[0], \
        f"結構特徵 N 不一致: {structural.shape[0]} vs X_global 的 {X_global.shape[0]}"

    print(f"   * 新增結構特徵欄位: {list(degree_df.columns)}")
    print(f"   * 結構特徵形狀     : {structural.shape}")
    print(f"   * 結構特徵範圍     : [{structural.min():.0f}, {structural.max():.0f}]")
    print(f"   * 度數=0 節點數    : {int((structural.sum(axis=1) == 0).sum()):,} "
          f"(預期含 val/test 中尚未出現的節點)")

    X_augmented = np.concatenate([X_global, structural], axis=1).astype(np.float32)

    # ── 步驟 5：分位數稽核 (驗證度數分布的長尾性質) ───────────────────────────
    # 金融網絡通常呈現 power-law 度數分布，少數 hub 節點度數極高。這裡列出
    # 分位數，方便論文「資料描述」章節引用。
    print(f"\n-> [Audit] 度數分布分位數 (用於論文資料描述章節)...")
    for col in degree_df.columns:
        vals = degree_df[col].values
        q = np.percentile(vals, [50, 90, 99, 99.9])
        print(f"   * {col:<25}: median={q[0]:>5.0f} | "
              f"p90={q[1]:>5.0f} | p99={q[2]:>6.0f} | p99.9={q[3]:>7.0f} | "
              f"max={vals.max():>7,}")

    # ── 步驟 6：記憶體與時間結算 ─────────────────────────────────────────────
    elapsed = (time.perf_counter() - t_start) * 1000
    delta_mb = (X_augmented.nbytes - X_global.nbytes) / (1024 ** 2)
    print(f"\n-> [Result] 結構特徵增強完成")
    print(f"   * X_global 形狀  : {X_global.shape} → {X_augmented.shape}")
    print(f"   * 額外記憶體     : +{delta_mb:.2f} MB")
    print(f"   * 總耗時         : {elapsed:.2f} ms")

    # ── 立即釋放中介資料結構，避免在訓練期間佔據記憶體 ───────────────────────
    del snapshot_edges, degree_df, structural

    return X_augmented


# ══════════════════════════════════════════════════════════════════════════════
#  Phase 2  圖拉普拉斯矩陣 L̃ 之鏈式建構 (DSL6 流程的完整呼叫)
#  ──────────────────────────────────────────────────────────────────────────────
#  對應研究計畫 §3.3.1：符號圖拉普拉斯之拓樸定義
#
#       D̄_{ii} = Σ_j |W_{ij}|         (DSL6.2 絕對度數)
#       D̄      = diag(D̄_{ii})         (DSL6.3 對角矩陣)
#       L̄      = D̄ − W                (DSL6.4 拉普拉斯生成)
#       L̃      = D̄^{−1/2} L̄ D̄^{−1/2} (DSL6.5 對稱正規化)
#
#  d1 階段因 W 的所有元素 ≥ 0，|W_{ij}| = W_{ij}，上式自動退化為傳統 graph
#  laplacian。但保留完整 DSL6 流程的好處是：當 d2 階段切換為符號權重時，
#  此函式無須任何修改即可直接接手。
# ══════════════════════════════════════════════════════════════════════════════

def build_symmetric_laplacian(
        config: Dict[str, Any],
        W:      sp.csr_matrix) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    對 W 套用完整 DSL6 鏈式流程，輸出最終可注入梯度引擎的 L̃ 與 d̄。

    回傳
    ────
        L_tilde:  N×N 對稱正規化稀疏拉普拉斯矩陣 (CSR, float32)
        d_bar:    長度 N 的絕對度數向量 (供 SpMV 引擎計算 h_topo = λ·d̄ 使用)
    """
    print("\n" + "=" * 70)
    print("[Phase 2] 圖拉普拉斯矩陣 L̃ 鏈式建構 (DSL6 完整流程)")
    print("=" * 70)

    # ── 6.1 物理邊界與 NaN/Inf 校驗 ───────────────────────────────────────────
    print("\n-> [DSL6.1] 啟動 SignedMatrixValidator 物理邊界校驗...")
    validator = SignedMatrixValidator(config)
    _, _, _, m61 = validator.validate_and_extract(W)
    print(f"   * NNZ: {m61['nnz']:,} | "
          f"權重範圍: [{m61['min_val']:.4f}, {m61['max_val']:.4f}] | "
          f"耗時: {m61['elapsed_ms']:.2f} ms")

    # ── 6.2 絕對度數萃取 (符號抵銷防護) ───────────────────────────────────────
    print("\n-> [DSL6.2] 啟動 AbsoluteDegreeExtractor 計算 d̄...")
    deg_extractor = AbsoluteDegreeExtractor(config)
    d_bar, m62 = deg_extractor.compute_absolute_degree(W)
    print(f"   * 孤立節點修補數: {m62['isolated_nodes_fixed']:,}")
    print(f"   * 最大絕對度數: {m62['max_absolute_degree']:,.0f} | "
          f"平均: {m62['mean_absolute_degree']:.2f}")
    print(f"   * 耗時: {m62['elapsed_ms']:.2f} ms")

    # ── 6.3 稀疏對角矩陣 D̄ ────────────────────────────────────────────────────
    print("\n-> [DSL6.3] 啟動 DiagonalMatrixBuilder 建構 D̄...")
    diag_builder = DiagonalMatrixBuilder(config)
    D_bar, m63 = diag_builder.build_sparse_diagonal(d_bar)
    print(f"   * D̄ 記憶體佔用: {m63['memory_mb']:.2f} MB "
          f"(若稠密化將需 {m63['dense_memory_tb']*1024:.1f} GB)")
    print(f"   * 耗時: {m63['elapsed_ms']:.2f} ms")

    # ── 6.4 L̄ = D̄ − W ────────────────────────────────────────────────────────
    print("\n-> [DSL6.4] 啟動 SignedLaplacianGenerator 計算 L̄ = D̄ − W...")
    lap_gen = SignedLaplacianGenerator(config)
    L_bar, m64 = lap_gen.compute_laplacian(D_bar, W)
    print(f"   * L̄ NNZ: {m64['nnz']:,}")
    print(f"   * 記憶體峰值: {m64['peak_memory_mb']:.2f} MB | "
          f"耗時: {m64['elapsed_ms']:.2f} ms")

    # ── 6.5 對稱正規化 L̃ = D̄^{−1/2} L̄ D̄^{−1/2} ──────────────────────────────
    print("\n-> [DSL6.5] 啟動 SymmetricNormalizer 計算 L̃...")
    normalizer = SymmetricNormalizer(config)
    L_tilde, m65 = normalizer.normalize(L_bar, d_bar)
    print(f"   * L̃ NNZ: {m65['nnz']:,}")
    print(f"   * 對角線範圍: [{m65['diag_min']:.4f}, {m65['diag_max']:.4f}] (應 ≤ 1.0)")
    print(f"   * 非對角元素範圍: [{m65['mat_min']:.4f}, {m65['mat_max']:.4f}]")
    print(f"   * 耗時: {m65['elapsed_ms']:.2f} ms")

    # ── 6.6 SpMV 佈局終極優化 ─────────────────────────────────────────────────
    print("\n-> [DSL6.6] 啟動 SpMVLayoutOptimizer 終極壓縮...")
    optimizer = SpMVLayoutOptimizer(config)
    L_tilde, m66 = optimizer.optimize(L_tilde)
    print(f"   * 最終 NNZ: {m66['final_nnz']:,}")
    print(f"   * 最終記憶體: {m66['final_memory_mb']:.2f} MB")
    print(f"   * 元素裁剪後範圍: [{m66['val_min']:.4f}, {m66['val_max']:.4f}]")
    print(f"   * 耗時: {m66['elapsed_ms']:.2f} ms")

    # ── 防呆斷言：d_bar 必須對應 L_tilde 的對角線結構 ─────────────────────────
    assert L_tilde.shape[0] == len(d_bar), \
        f"嚴重錯誤：L_tilde 維度 ({L_tilde.shape[0]}) 與 d_bar 長度 ({len(d_bar)}) 不一致！"

    print(f"\n-> [Phase 2 Done] L̃ 已就緒，可注入 LaplacianObjectiveFactory")
    return L_tilde, d_bar


# ══════════════════════════════════════════════════════════════════════════════
#  Phase 3  類別不平衡補償 (與 baseline 相同的 scale_pos_weight 邏輯)
#  ──────────────────────────────────────────────────────────────────────────────
#  注意：當使用 Custom Objective 時，XGBoost 不會自動套用 scale_pos_weight
#  到梯度上 (這是 XGBoost 設計：custom obj 全權負責梯度)。然而我們在 d1 中
#  使用的 Focal Loss (DSL7) 已透過 alpha 參數內建類別權重 (詐騙=0.75, 正常=
#  0.25)，因此 scale_pos_weight 在 d1 階段被「隱性吸收」進 Focal Loss 中，
#  無須額外設定。
# ══════════════════════════════════════════════════════════════════════════════

def report_class_balance(y_train: np.ndarray, focal_alpha: float) -> None:
    """印出類別不平衡狀況與 Focal Loss alpha 的對應關係。"""
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    if n_pos == 0:
        raise ValueError("訓練集中詐騙節點數為 0，無法繼續訓練。")

    spw_equiv = n_neg / n_pos
    print(f"\n-> [Class Balance] 訓練集類別分佈與 Focal Loss 對應：")
    print(f"   * 負類 (正常): {n_neg:,}")
    print(f"   * 正類 (詐騙): {n_pos:,}")
    print(f"   * 等效 scale_pos_weight: {spw_equiv:.2f}")
    print(f"   * Focal Loss α (詐騙權重): {focal_alpha} → α/(1−α) = "
          f"{focal_alpha/(1-focal_alpha):.2f}")
    print(f"   * 註：custom obj 模式下，XGBoost 將忽略 scale_pos_weight 參數；"
          f"類別不平衡完全由 Focal Loss 之 α 補償。")


# ══════════════════════════════════════════════════════════════════════════════
#  Phase 4  訓練主迴圈 (Training Pipeline)
#  ──────────────────────────────────────────────────────────────────────────────
#  本階段是 d1 與 baseline 結構性差異最大的部位，但仍保留：
#    - 同樣的 max_depth / learning_rate / subsample / colsample_bytree
#    - 同樣的 num_boost_round 上限與 early stopping 邏輯
#  唯一新增的是 custom_obj 與 GlobalGraphUpdateCallback。
# ══════════════════════════════════════════════════════════════════════════════

def train_with_laplacian(
        config:    dict,
        X_global:  np.ndarray,
        y_global:  np.ndarray,
        train_idx: np.ndarray,
        val_idx:   np.ndarray,
        L_tilde:   sp.csr_matrix,
        d_bar:     np.ndarray) -> Tuple[xgb.Booster, EMAGlobalPredictionCacheManager]:
    """
    執行 d2 的核心訓練流程 (此函式對 X_global 的特徵維度 agnostic，因此 d1 / d2
    可共用同一套訓練程式碼；唯一差別是 d2 傳進來的 X_global 已含 PIT 結構特徵)。

    工程脈絡 (對應研究計畫 §3.4)
    ──────────────────────────────
    1. **建構 dtrain / dval / dglobal 三組 DMatrix**：
        - dtrain: 訓練樣本 (供 XGBoost 在每棵樹上計算梯度)
        - dval:   驗證樣本 (供 XGBoost 評估 early stopping)
        - dglobal: 全集 X (供 GlobalGraphUpdateCallback 在每棵樹後推論全域 logits)

    2. **初始化 EMA Cache**：以 logit(0.0134) 作為先驗預測值填充 f_global ∈ ℝ^N。
        這個先驗值與 DSL7 內建的 μ_logit 平移搭配，可使「已知無資訊」的節點 (尚
        未有任何鄰居資訊) 對 SpMV 結果不產生偏移：因為 (f̄ − μ_logit) ≈ 0。

    3. **掛載 Custom Objective**：透過 LaplacianObjectiveFactory 工廠取得閉包，
        該閉包在每次 XGBoost 索取梯度時：
            (a) 從 dtrain 取得 batch logits 與 labels
            (b) 從 cache_manager 取得 t−1 全域狀態 f̄^{(t−1)}
            (c) 計算 g_focal (batch space)
            (d) 計算 g_topo = λ·L̃·(f̄^{(t−1)} − μ_logit)  (global space, O(|E|))
            (e) g_topo[active_indices] 降至 batch space 後與 g_focal 融合
            (f) Hessian 凸性防護後回傳

    4. **掛載 GlobalGraphUpdateCallback**：在每棵樹完工後 (after_iteration)：
            (a) 用 dglobal 對全集做 raw margin 推論 (O(N×depth))
            (b) 透過 update_cache 將新 logits 以 EMA 滑入 f_global
        如此實現研究計畫 §3.4.2 的「前一輪樹逼近法」(Lagged Approximation)。
    """
    print("\n" + "=" * 70)
    print("[Phase 4] d2 訓練主迴圈：XGBoost + Static Graph-Laplacian Objective")
    print("                       + PIT Structural Features (in X_global)")
    print("=" * 70)

    # ── 步驟 1：切片訓練/驗證資料 ─────────────────────────────────────────────
    X_train = X_global[train_idx]
    y_train = y_global[train_idx].astype(np.float32)
    X_val   = X_global[val_idx]
    y_val   = y_global[val_idx].astype(np.float32)

    print(f"\n-> [Data] Train: X={X_train.shape}, y_pos={int(y_train.sum()):,}")
    print(f"-> [Data] Val:   X={X_val.shape},   y_pos={int(y_val.sum()):,}")

    focal_alpha = float(config.get('objective_function', {})
                              .get('focal_loss', {}).get('alpha', 0.75))
    report_class_balance(y_train, focal_alpha)

    # ── 步驟 2：建構三組 DMatrix ──────────────────────────────────────────────
    print("\n-> [DMatrix] 建構 dtrain / dval / dglobal 三組 DMatrix...")
    dtrain  = xgb.DMatrix(X_train, label=y_train)
    dval    = xgb.DMatrix(X_val,   label=y_val)
    # dglobal: 全集 N 個樣本 (含未標註)，供 Callback 每輪推論全域 logits
    dglobal = xgb.DMatrix(X_global)
    print(f"   * dtrain  rows: {dtrain.num_row():,}")
    print(f"   * dval    rows: {dval.num_row():,}")
    print(f"   * dglobal rows: {dglobal.num_row():,}  (含全部已標註與未標註節點)")

    # ── 步驟 3：初始化 EMA 全域 Logits 快取 ───────────────────────────────────
    print("\n-> [EMA Cache] 初始化全域 Logits 狀態池 f_global ∈ ℝ^N...")
    cache_manager = EMAGlobalPredictionCacheManager(config)
    cache_manager.initialize_window_cache()
    prior_logit = cache_manager.initial_logit
    print(f"   * 先驗詐騙比例 μ: {cache_manager.prior_prob:.4f}")
    print(f"   * 對應 prior logit: {prior_logit:.4f}")
    print(f"   * EMA α (init → final): {cache_manager.alpha_init} → "
          f"{cache_manager.alpha_final}")
    print(f"   * EMA warmup rounds: {cache_manager.warmup_rounds}")
    print(f"   * f_global 記憶體: {cache_manager.f_global.nbytes/(1024**2):.2f} MB")

    # ── 步驟 4：建構 Custom Objective 工廠 ────────────────────────────────────
    print("\n-> [Objective Factory] 建構 LaplacianObjectiveFactory...")
    # active_indices = train_idx：告知 Assembler 將 N-dim 全域梯度降維到
    # 與 dtrain 對齊的 batch 空間
    lambda_t = float(config.get('regularization_gating', {}).get('base_lambda', 0.1))
    print(f"   * λ (拓樸正則化強度): {lambda_t}  [d1 階段為固定常數]")

    # d1 階段的閘門邏輯：若快照邊數低於 burn_in_min_edges，則 λ_t = 0
    burn_in_min_edges = int(config.get('regularization_gating', {})
                                  .get('burn_in_min_edges', 10000))
    if L_tilde.nnz < burn_in_min_edges:
        print(f"   * [警告] L̃ NNZ ({L_tilde.nnz:,}) 低於 burn_in 閾值 "
              f"({burn_in_min_edges:,})，λ 強制歸零。")
        lambda_t = 0.0

    obj_factory = LaplacianObjectiveFactory(
        config         = config,
        L_tilde        = L_tilde,
        cache_manager  = cache_manager,
        lambda_t       = lambda_t,
        active_indices = train_idx.astype(np.int32),
    )
    custom_obj = obj_factory.get_objective()

    # ── 步驟 5：建構 Callback：每棵樹後刷新全域 logits ───────────────────────
    total_nodes = config.get('dataset', {}).get('total_nodes', X_global.shape[0])
    graph_update_cb = GlobalGraphUpdateCallback(
        cache_manager = cache_manager,
        dglobal       = dglobal,
        total_nodes   = total_nodes,
    )

    # ── 步驟 6：超參數設定 (與 baseline 對齊以確保公平性) ────────────────────
    model_cfg = config.get('model', {})
    baseline_cfg = config.get('baseline_xgboost', {})  # 若有獨立基準設定則優先取用

    params = {
        'tree_method':       'hist',
        'max_depth':         baseline_cfg.get('max_depth',       model_cfg.get('max_depth', 6)),
        'learning_rate':     baseline_cfg.get('learning_rate',   model_cfg.get('learning_rate', 0.05)),
        'subsample':         baseline_cfg.get('subsample',       model_cfg.get('subsample', 0.8)),
        'colsample_bytree':  baseline_cfg.get('colsample_bytree', model_cfg.get('colsample_bytree', 0.8)),
        'min_child_weight':  baseline_cfg.get('min_child_weight', model_cfg.get('min_child_weight', 5)),
        'reg_alpha':         baseline_cfg.get('reg_alpha',       model_cfg.get('reg_alpha', 0.1)),
        'reg_lambda':        baseline_cfg.get('reg_lambda',      model_cfg.get('reg_lambda', 1.0)),

        # Custom Objective 模式：XGBoost 不會啟用內建 logistic
        # 我們改以 'eval_metric: aucpr' 作為 early stopping 指標
        # （注意：在 raw margin 模式下 XGBoost 會自動在計算 aucpr 時套用 sigmoid）
        'eval_metric':       'aucpr',
        'verbosity':         0,
        'seed':              42,
    }
    print(f"\n-> [Hyperparameters]")
    for k, v in params.items():
        print(f"   * {k:<22}: {v}")

    num_boost_round       = baseline_cfg.get('num_boost_round',       500)
    early_stopping_rounds = baseline_cfg.get('early_stopping_rounds', 30)
    print(f"   * num_boost_round       : {num_boost_round}")
    print(f"   * early_stopping_rounds : {early_stopping_rounds}")

    # ── 步驟 7：啟動訓練 ──────────────────────────────────────────────────────
    print(f"\n-> [Training] 啟動帶圖正則化的訓練 (上限 {num_boost_round} 棵樹)...")
    t_train_start = time.perf_counter()

    evals_result = {}
    bst = xgb.train(
        params                = params,
        dtrain                = dtrain,
        num_boost_round       = num_boost_round,
        evals                 = [(dtrain, 'train'), (dval, 'val')],
        obj                   = custom_obj,            # ← d1 核心：拓樸感知目標函數
        callbacks             = [graph_update_cb],     # ← d1 核心：每樹後同步全域狀態
        early_stopping_rounds = early_stopping_rounds,
        evals_result          = evals_result,
        verbose_eval          = 50,
    )

    train_elapsed = time.perf_counter() - t_train_start
    best_round = bst.best_iteration + 1
    best_val_aucpr = evals_result['val']['aucpr'][bst.best_iteration]

    print(f"\n-> [Training Done] 耗時: {train_elapsed:.2f} 秒")
    print(f"   * 最佳迭代輪數: {best_round}")
    print(f"   * 最佳 Val AUCPR (XGBoost 原生估計): {best_val_aucpr:.4f}")

    return bst, cache_manager


# ══════════════════════════════════════════════════════════════════════════════
#  Phase 5  評估 (Evaluation)
#  ──────────────────────────────────────────────────────────────────────────────
#  使用 ExtendedMetricsEvaluator (utils/metrics_extended.py) 取得完整指標套組：
#    - Ranking 指標：AP / AUCPR / ROC_AUC / Recall@1% / Recall@5%
#    - Threshold 指標：Precision / Recall / F1 / Confusion Matrix
#    - 統計推論：F1 95% percentile bootstrap CI (n=1000)
#
#  Threshold 選擇協議 (極度重要的學術正當性)
#  ─────────────────────────────────────────────
#    (1) 先在 val 集的 PR 曲線上找出使 F1 最大化的 threshold
#    (2) 將該 threshold 同時套用到 val + test，產出 confusion matrix 與 F1
#    (3) 嚴禁在 test 上重新挑 threshold ── 否則構成循環論證 (test 集污染)
#    本協議由 ExtendedMetricsEvaluator.evaluate() 內建執行，主程式無須干預。
#
#  關鍵注意點：custom obj 模式下 bst.predict() 預設輸出的是 raw margin (logit)
#  而非機率，因此必須手動套用 sigmoid 才能餵給 sklearn 的 average_precision_score。
# ══════════════════════════════════════════════════════════════════════════════

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """數值穩定的 sigmoid 實作 (避免 exp(-x) 對極大正值溢位)。"""
    out = np.empty_like(x, dtype=np.float64)
    pos_mask = x >= 0
    out[pos_mask]  = 1.0 / (1.0 + np.exp(-x[pos_mask]))
    exp_x = np.exp(x[~pos_mask])
    out[~pos_mask] = exp_x / (1.0 + exp_x)
    return out.astype(np.float32)


def evaluate_d2(
        config:    dict,
        bst:       xgb.Booster,
        X_global:  np.ndarray,
        y_global:  np.ndarray,
        val_idx:   np.ndarray,
        test_idx:  np.ndarray) -> Dict[str, Any]:
    """
    評估 d2 訓練好的模型，輸出完整指標套組與學術定位報表。

    注意：傳入的 X_global 應為 augment_with_pit_structural_features() 輸出的
    增強後特徵矩陣 (N, 17 + k)，否則會與 booster 訓練時的特徵維度不一致而
    觸發 XGBoost 內部斷言失敗。

    回傳結構（向後相容 + 擴充）
    ────────────────────────────
        {
          'val'                : { AP, AUCPR, ROC_AUC, Precision, Recall, F1,
                                    F1_mean_bs, F1_95CI_lo, F1_95CI_hi,
                                    TP, FP, FN, TN, Recall@1%, Recall@5% },
          'test'               : { 同上 },
          'hw'                 : { rss_before_mb, rss_after_mb, rss_peak_mb,
                                    rss_delta_mb },
          'threshold_strategy' : 'best_f1_on_val',
          'threshold_value'    : float,
        }
    """
    print("\n" + "=" * 70)
    print("[Phase 5] d2 模型評估 (XGBoost + Static Graph-Lap + PIT Struct Features)")
    print("=" * 70)

    y_val_true  = y_global[val_idx]
    y_test_true = y_global[test_idx]

    for name, y in [('Val', y_val_true), ('Test', y_test_true)]:
        n_fraud = int(np.sum(y == 1))
        print(f"-> [{name}] 節點數: {len(y):,} | 詐騙: {n_fraud:,} "
              f"({n_fraud/len(y)*100:.2f}%)")
        if n_fraud == 0:
            print(f"!! 警告：{name} 集詐騙節點為 0，AUCPR 將輸出 0。")

    # ── 特徵維度斷言：確保推論時餵入的是「增強後」的 X_global ────────────────
    # 若用戶誤傳原始 17 維 X_global，會在這裡先攔下，比 XGBoost 內部錯誤訊息
    # 更具可讀性。
    booster_n_features = bst.num_features()
    assert X_global.shape[1] == booster_n_features, (
        f"特徵維度不一致：booster 訓練於 {booster_n_features} 維，"
        f"但評估時 X_global.shape[1] = {X_global.shape[1]}。"
        f"請確認傳入的是 augment_with_pit_structural_features() 的輸出。"
    )
    print(f"-> [Sanity] booster 特徵維度 = {booster_n_features} (含 PIT 結構特徵)")

    # ── Inference (custom obj → 必須手動 sigmoid) ───────────────────────────
    # 在 DMatrix 建構與兩次推論之間策略性 sample()，捕捉 peak RSS 高水位
    print(f"\n-> [Inference] 啟動硬體探針，執行推論...")
    profiler = _InlineHardwareProfiler()
    profiler.start()

    d_val  = xgb.DMatrix(X_global[val_idx])
    profiler.sample()
    d_test = xgb.DMatrix(X_global[test_idx])
    profiler.sample()

    # custom obj 模式下，bst.predict 預設輸出 raw margin (logit)
    # 透過 output_margin=True 顯式聲明，並手動套用 sigmoid 轉成機率
    best_ntree = bst.best_iteration + 1
    val_logits  = bst.predict(d_val,  iteration_range=(0, best_ntree), output_margin=True)
    profiler.sample()
    test_logits = bst.predict(d_test, iteration_range=(0, best_ntree), output_margin=True)
    profiler.sample()

    val_prob  = _sigmoid(val_logits)
    test_prob = _sigmoid(test_logits)
    profiler.sample()

    metrics_hw = profiler.stop()

    # ── ExtendedMetricsEvaluator：一次性完成 threshold 挑選 + 完整指標 ───────
    # bootstrap_n=1000：F1 信賴區間的標準設定
    # ci_alpha=0.05    ：95% CI (對應 percentile [2.5%, 97.5%])
    # seed=42          ：與其他隨機種子保持一致，確保可重現性
    evaluator = ExtendedMetricsEvaluator(
        top_k_ratios = (0.01, 0.05),
        bootstrap_n  = 1000,
        ci_alpha     = 0.05,
        seed         = 42,
    )

    print(f"\n-> [Evaluation] ExtendedMetricsEvaluator 啟動 "
          f"(bootstrap_n=1000, CI=95%)...")
    eval_t0 = time.perf_counter()
    extended_results = evaluator.evaluate(
        y_val=y_val_true,  p_val=val_prob,
        y_test=y_test_true, p_test=test_prob,
    )
    eval_elapsed = time.perf_counter() - eval_t0
    print(f"   * 評估完成耗時: {eval_elapsed:.2f} 秒")

    # ── 完整指標報表 (利用 ExtendedMetricsEvaluator 內建的 print_report) ─────
    evaluator.print_report(
        extended_results,
        header='# 效能評估報告 (d2: XGBoost + Static Graph-Lap + PIT Struct Features)'
    )

    # ── 硬體資源報告 ────────────────────────────────────────────────────────
    print("\n" + "-" * 60)
    print(" # 硬體資源吃載報告 (Hardware Profiling)")
    print("-" * 60)
    for k, v in metrics_hw.items():
        print(f"  * {k:<18}: {v:.2f} MB")

    # ── 學術定位 (Ablation Layer D2) ────────────────────────────────────────
    val_m  = extended_results['val']
    test_m = extended_results['test']
    thr    = extended_results['threshold_value']

    print("\n" + "=" * 70)
    print(" [學術定位 — Ablation Layer D2]")
    print(f"   Threshold (best-F1 on val) = {thr:.4f}")
    print()
    print(f"   ── Ranking 指標 (與 threshold 無關，可直接比較) ──")
    print(f"     AUCPR(Val)   = {val_m['AUCPR']:.4f}      AUCPR(Test)  = {test_m['AUCPR']:.4f}")
    print(f"     ROC_AUC(Val) = {val_m['ROC_AUC']:.4f}    ROC_AUC(Test)= {test_m['ROC_AUC']:.4f}")
    print(f"     R@1%(Test)   = {test_m.get('Recall@1%', 0.0):.4f}    "
          f"R@5%(Test)   = {test_m.get('Recall@5%', 0.0):.4f}")
    print()
    print(f"   ── Calibration 指標 (在 best-F1 threshold 上) ──")
    print(f"     F1(Test)         = {test_m['F1']:.4f}  "
          f"(95% CI: [{test_m['F1_95CI_lo']:.4f}, {test_m['F1_95CI_hi']:.4f}])")
    print(f"     Precision(Test)  = {test_m['Precision']:.4f}    "
          f"Recall(Test) = {test_m['Recall']:.4f}")
    print(f"     CM(Test)         = TP={test_m['TP']:,}  FP={test_m['FP']:,}  "
          f"FN={test_m['FN']:,}  TN={test_m['TN']:,}")
    print()
    print(" [對比方向]")
    print("   ↗ 比對 d1 (無 PIT 結構特徵)：")
    print("     若 d2 > d1 ⇒ 證明『PIT 歷史度數作為 tabular 輸入』本身可帶來增益")
    print("     若 d2 ≈ d1 ⇒ 結構資訊已在 Laplacian 正則化中被 XGBoost 隱式吸收")
    print("   ↗ 比對 c2 (有符號邊權 + 無結構特徵)：")
    print("     d2 與 c2 是兩條獨立的「圖資訊注入路徑」(特徵側 vs 正則化側)，")
    print("     兩者的差距可揭示『樹模型對結構資訊』vs『SpMV 拓樸梯度』的相對偏好")
    print("   ↻ 與最終 v3 比較：v3 = c2 (符號) + d2 (結構特徵) + PIT 動態時間窗")
    print("     若 v3 ≈ c2 + d2 之線性疊加 ⇒ 三條軸線資訊正交，分別貢獻獨立")
    print("     若 v3 ≫ c2 + d2 ⇒ 三者協同產生超線性效應 (理想結果)")
    print("   ↻ 若 d2 vs d1 的 F1 95% CI 不重疊，則『PIT 結構特徵』的增益")
    print("     在統計上顯著 (不能被 bootstrap 變異吸收)。")
    print("=" * 70)

    # ── 回傳結構：向後相容 (results['val']['AUCPR'] 仍可直接取用) ────────────
    return {
        'val'                : extended_results['val'],
        'test'               : extended_results['test'],
        'hw'                 : metrics_hw,
        'threshold_strategy' : extended_results['threshold_strategy'],
        'threshold_value'    : extended_results['threshold_value'],
    }


# ══════════════════════════════════════════════════════════════════════════════
#  主程式入口
# ══════════════════════════════════════════════════════════════════════════════

def run_d2(config_path: str = 'configs/dgraph_fin.yaml') -> Dict:
    """
    完整執行 d2 階段並回傳評估結果字典。
    可被外部呼叫 (例如從 run_ablation.py 集中管理)。

    流程概覽
    ──────────
        Phase 0   資料載入 + OOT 切分
        Phase 1   靜態同質性圖快照建構 (與 d1 完全相同)
        Phase 1.5 PIT 結構特徵增強 (★ d2 vs d1 的唯一新增變因)
        Phase 2   對稱正規化 L̃ 之鏈式建構
        Phase 4   訓練 (使用增強後的 X_global)
        Phase 5   評估 (使用增強後的 X_global)
    """
    config = load_config(config_path)

    print("\n" + "=" * 70)
    print(" Ablation Stage D2 — Static Graph-Laplacian + PIT Structural Features")
    print(" 定位：在 d1 之上僅加入單一變因『PIT 歷史結構特徵 (3 維度數)』")
    print("=" * 70)

    # ── Phase 0: 資料載入 ────────────────────────────────────────────────────
    X_global, y_global, node_birth_times, src_arr, dst_arr, edge_timestamps = \
        load_raw_data(config)

    # ── Phase 0: OOT 切分 (與 baseline / d1 完全對齊) ───────────────────────
    train_idx, val_idx, test_idx = build_oot_splits(config, y_global, node_birth_times)
    _print_split_summary(y_global, train_idx, val_idx, test_idx)

    # ── Phase 1: 靜態圖快照建構 (截斷至 train_end，與 d1 完全相同) ──────────
    # 嚴格防穿越：圖譜中只能含 timestamp ≤ train_end 的邊，使 Val/Test 評估時
    # 模型「看到的拓樸資訊」與訓練時完全一致 (即所謂 transductive 但不穿越)
    is_directed = bool(config.get('dataset', {}).get('is_directed', True))
    train_end   = config['temporal_splits']['train_end']
    total_nodes = config.get('dataset', {}).get('total_nodes', len(y_global))

    W = build_static_unsigned_snapshot(
        src_arr         = src_arr,
        dst_arr         = dst_arr,
        edge_timestamps = edge_timestamps,
        total_nodes     = total_nodes,
        cutoff_time     = train_end,
        is_directed     = is_directed,
    )

    # ── Phase 1.5: PIT 結構特徵增強 (★ d2 vs d1 唯一新增變因) ───────────────
    # 使用 train_end 切點計算度數，將 (N, 17) 擴展為 (N, 17 + k)。
    # 這是 d2 對 X_global 的「就地替換」：自此之後，所有訓練/評估路徑都使用
    # 增強後的 X_global，而不需要修改 train_with_laplacian 或 evaluate_d2 的
    # 介面 (它們對特徵維度 agnostic)。
    X_global = augment_with_pit_structural_features(
        config          = config,
        X_global        = X_global,
        src_arr         = src_arr,
        dst_arr         = dst_arr,
        edge_timestamps = edge_timestamps,
        cutoff_time     = train_end,
    )

    # ── Phase 2: L̃ 鏈式建構 (與 d1 完全相同) ───────────────────────────────
    L_tilde, d_bar = build_symmetric_laplacian(config, W)

    # ── Phase 4: 訓練 (X_global 已含 PIT 結構特徵) ─────────────────────────
    bst, cache_manager = train_with_laplacian(
        config    = config,
        X_global  = X_global,
        y_global  = y_global,
        train_idx = train_idx,
        val_idx   = val_idx,
        L_tilde   = L_tilde,
        d_bar     = d_bar,
    )

    # ── Phase 5: 評估 (X_global 已含 PIT 結構特徵) ─────────────────────────
    results = evaluate_d2(
        config    = config,
        bst       = bst,
        X_global  = X_global,
        y_global  = y_global,
        val_idx   = val_idx,
        test_idx  = test_idx,
    )

    return results


if __name__ == '__main__':
    # 支援從專案根目錄執行：python3 train_d2.py
    config_candidates = [
        'configs/dgraph_fin.yaml',
        '../configs/dgraph_fin.yaml',
    ]
    cfg_path = next((p for p in config_candidates if os.path.exists(p)), None)
    if cfg_path is None:
        print("!! 找不到 configs/dgraph_fin.yaml，請從專案根目錄執行。")
        sys.exit(1)

    run_d2(config_path=cfg_path)
