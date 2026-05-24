# utils/DSL3b_random_split.py
#
# ════════════════════════════════════════════════════════════════════════════════
#  DSL3b：原論文式「隨機切分 + 背景節點開關」前處理模組
#  Random-Split (paper-faithful) + Background-Node Toggle Pre-processing
# ════════════════════════════════════════════════════════════════════════════════
#
#  定位
#  ─────────────────────────────────────────────────────────────────
#  本模組是 DSL3_oot_split.py（時序硬切分）的「平行替代品」。
#  DSL3 解決的是「動態圖防穿越」；DSL3b 解決的是「與原論文對齊的隨機切分」。
#
#  與 DSL3 的根本差異
#  ─────────────────────────────────────────────────────────────────
#    DSL3 (OOT/Temporal)          DSL3b (Random, this file)
#    ─────────────────────        ─────────────────────────────────
#    切分依據：節點誕生時間          切分依據：原論文固定 70/15/15 mask
#    建圖：每階段 PIT 快照截斷未來    建圖：單一「全圖」靜態快照 (transductive)
#    防穿越重點：時序 future edge     防穿越重點：標籤洩漏 (label leakage)
#
#  為什麼隨機切分要用「全圖」而非 PIT 快照？
#  ─────────────────────────────────────────────────────────────────
#  原論文的圖模型 (GCN / SAGE / TGAT) 全部是 transductive：訓練時即可看見
#  全圖「結構」與全節點「特徵」，只隱藏 val/test 的「標籤」。要與其公平對照，
#  本管線同樣採 transductive —— 一張靜態符號圖 \tilde{L} 同時供 train/val/test
#  使用。此處「不存在未來邊洩漏」的問題（切分本就與時間無關）；真正要嚴防的是
#  「val/test 標籤」流入特徵或目標函數。標籤防線由下列三點共同保證：
#    (1) 鄰居詐騙率特徵僅用 train_label_mask（train 標籤）；
#    (2) Focal 梯度只作用於 active_indices = train_idx；
#    (3) base_score / EMA 先驗只由 train 標籤校準。
#  拓樸正則化所耦合的是「預測值 f_global」而非標籤，等同 GCN 的訊息傳遞，
#  屬 transductive 合法行為，並非洩漏。
#
#  背景節點開關（本檔核心需求）
#  ─────────────────────────────────────────────────────────────────
#  DGraph-Fin 標籤語意：0=正常、1=詐騙（皆為 target / ground-truth）；2,3=背景節點。
#  原論文官方 mask 僅涵蓋 label∈{0,1} 的 ~1.22M 節點（即 857,899 / 183,862 / 183,840）。
#    remove_background_nodes = True  → 物理移除背景節點（剔除所有觸及背景節點的邊），
#                                       重現原論文 §5.3「Removing background nodes」實驗。
#    remove_background_nodes = False → 保留背景節點，使其透過拓樸維繫連通性並貢獻
#                                       語意（原論文證實此時 AUC 較高）。
#  兩種模式下，train/val/test 永遠只包含 target 節點（背景節點從不被預測或評估），
#  差別僅在於「背景節點是否參與圖拓樸」。
#
#  索引空間策略
#  ─────────────────────────────────────────────────────────────────
#  即使移除背景節點，本模組仍保持全域索引空間 N（不做 compact reindex），
#  原因：官方 mask 是對原始 3.7M 陣列的「節點 ID」；保持 N 可確保 mask、
#  特徵矩陣、\tilde{L}、f_global 的索引完全一致，零重映射風險。被移除的背景
#  節點在鄰接矩陣中成為空列/空行，不貢獻任何 SpMV 能量（自然失活）。
# ════════════════════════════════════════════════════════════════════════════════

import numpy as np
from typing import Dict, Any, Tuple, Optional


# ════════════════════════════════════════════════════════════════════════════════
# §1  官方固定 mask 載入器
# ════════════════════════════════════════════════════════════════════════════════
class OfficialMaskLoader:
    """
    讀取 dgraphfin.npz 內建的隨機 70/15/15 固定切分（原論文：'We fix this split
    and provide it in the public dataset'）。npz 中的 *_mask 為「節點 ID 索引陣列」
    （非布林遮罩），本載入器負責型別正規化、排序、與基本稽核報告。
    """

    def __init__(self, config: Dict[str, Any]):
        rs_cfg = config.get('split_strategy', {}).get('random_split', {})
        self.mask_keys = rs_cfg.get('mask_keys', {
            'train': 'train_mask',
            'valid': 'valid_mask',
            'test':  'test_mask',
        })

    def load_from_npz(self, npz_path: str) -> Dict[str, np.ndarray]:
        """
        回傳 {'train': idx, 'valid': idx, 'test': idx}，皆為已排序的 int32 索引陣列。
        """
        print("\n[OfficialMaskLoader] 載入原論文固定隨機切分 mask...")
        with np.load(npz_path) as data:
            available = list(data.keys())
            masks: Dict[str, np.ndarray] = {}
            for split, key in self.mask_keys.items():
                if key not in available:
                    raise KeyError(
                        f"npz 中找不到 mask 鍵值 '{key}'（可用鍵值：{available}）。"
                        f" 請確認 split_strategy.random_split.mask_keys 設定。"
                    )
                arr = np.asarray(data[key])
                # 防呆：若使用者誤存成布林遮罩，轉成索引陣列
                if arr.dtype == bool:
                    arr = np.where(arr)[0]
                masks[split] = np.sort(arr.astype(np.int32))

        total = sum(len(v) for v in masks.values())
        print("-" * 56)
        print("  原論文固定切分稽核 (Official Random Split)")
        print("-" * 56)
        for split in ('train', 'valid', 'test'):
            cnt = len(masks[split])
            print(f"  * {split:<5} ({self.mask_keys[split]}): {cnt:>9,} 節點 "
                  f"({cnt / total:.2%})")
        print(f"  * 合計 labeled 節點: {total:,}")
        print("-" * 56)
        return masks


# ════════════════════════════════════════════════════════════════════════════════
# §2  後備：分層隨機切分（當 use_official_masks=False）
# ════════════════════════════════════════════════════════════════════════════════
class StratifiedRandomSplitter:
    """
    當設定 use_official_masks=False 時，依固定 seed 對 label∈{0,1} 的節點做
    分層隨機 70/15/15 切分（保留與原論文相同比例，但可自訂 seed 重抽）。
    多數情況請直接用官方 mask（OfficialMaskLoader）以確保可重現對照。
    """

    def __init__(self, config: Dict[str, Any]):
        fb = config.get('split_strategy', {}).get('random_split', {}) \
                   .get('fallback_regenerate', {})
        self.ratios = fb.get('ratios', [0.70, 0.15, 0.15])
        self.stratified = bool(fb.get('stratified', True))
        self.seed = int(fb.get('seed', 42))
        assert abs(sum(self.ratios) - 1.0) < 1e-6, "ratios 必須加總為 1.0"

    def generate(self, y: np.ndarray, target_label_values=(0, 1)) -> Dict[str, np.ndarray]:
        print(f"\n[StratifiedRandomSplitter] 重新分層隨機切分 "
              f"(seed={self.seed}, ratios={self.ratios}, stratified={self.stratified})...")
        rng = np.random.default_rng(self.seed)
        labeled = np.where(np.isin(y, list(target_label_values)))[0].astype(np.int32)

        def _split_indices(pool: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            perm = rng.permutation(pool)
            n = len(perm)
            n_tr = int(round(n * self.ratios[0]))
            n_va = int(round(n * self.ratios[1]))
            return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]

        if self.stratified:
            tr_list, va_list, te_list = [], [], []
            for cls in target_label_values:
                pool = labeled[y[labeled] == cls]
                tr, va, te = _split_indices(pool)
                tr_list.append(tr); va_list.append(va); te_list.append(te)
            train = np.sort(np.concatenate(tr_list)).astype(np.int32)
            valid = np.sort(np.concatenate(va_list)).astype(np.int32)
            test  = np.sort(np.concatenate(te_list)).astype(np.int32)
        else:
            tr, va, te = _split_indices(labeled)
            train, valid, test = np.sort(tr), np.sort(va), np.sort(te)

        return {'train': train, 'valid': valid, 'test': test}


# ════════════════════════════════════════════════════════════════════════════════
# §3  背景節點開關控制器（本檔核心）
# ════════════════════════════════════════════════════════════════════════════════
class BackgroundNodeController:
    """
    依 config 決定背景節點的去留，並據此產生「節點參與遮罩 (participation mask)」
    與「過濾後的邊」。重現原論文 §5.3 對背景節點的兩類處理。
    """

    def __init__(self, config: Dict[str, Any]):
        rs_cfg = config.get('split_strategy', {}).get('random_split', {})
        self.remove_background = bool(rs_cfg.get('remove_background_nodes', False))
        self.bg_label_values = list(rs_cfg.get('background_label_values', [2, 3]))

    # ── 節點分類 ────────────────────────────────────────────────────────────────
    def classify(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """回傳 (is_background, is_target) 兩個布林陣列。"""
        is_background = np.isin(y, self.bg_label_values)
        is_target = ~is_background
        return is_background, is_target

    # ── 參與遮罩 ────────────────────────────────────────────────────────────────
    def build_participation_mask(self, y: np.ndarray) -> np.ndarray:
        """
        回傳長度 N 的布林陣列：True 表該節點「參與圖拓樸」。
          - 保留模式：全 True（所有節點都參與）。
          - 移除模式：僅 target 節點為 True，背景節點不參與。
        """
        n = len(y)
        if not self.remove_background:
            return np.ones(n, dtype=bool)
        is_background, is_target = self.classify(y)
        return is_target

    # ── 邊過濾 ──────────────────────────────────────────────────────────────────
    def filter_edges(self,
                     src: np.ndarray,
                     dst: np.ndarray,
                     ts: np.ndarray,
                     participation_mask: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        依參與遮罩過濾邊：只保留「兩端皆參與」的邊。
        保留模式下不丟任何邊；移除模式下剔除所有觸及背景節點的邊（包含
        target↔background 與 background↔background），等同把背景節點從拓樸抽離。
        """
        n_total = len(src)
        if not self.remove_background:
            stats = {
                'mode': 'KEEP_BACKGROUND',
                'edges_before': n_total,
                'edges_after': n_total,
                'edges_dropped': 0,
                'drop_ratio': 0.0,
            }
            self._report(stats)
            return src, dst, ts, stats

        keep = participation_mask[src] & participation_mask[dst]
        src_f = src[keep]
        dst_f = dst[keep]
        ts_f = ts[keep]
        dropped = n_total - int(keep.sum())
        stats = {
            'mode': 'REMOVE_BACKGROUND',
            'edges_before': n_total,
            'edges_after': int(keep.sum()),
            'edges_dropped': dropped,
            'drop_ratio': dropped / n_total if n_total > 0 else 0.0,
        }
        self._report(stats)
        return src_f, dst_f, ts_f, stats

    @staticmethod
    def _report(stats: Dict[str, Any]) -> None:
        print("\n[BackgroundNodeController] 背景節點處理結果")
        print("-" * 56)
        print(f"  * 模式: {stats['mode']}")
        print(f"  * 過濾前邊數: {stats['edges_before']:,}")
        print(f"  * 過濾後邊數: {stats['edges_after']:,}")
        print(f"  * 剔除邊數  : {stats['edges_dropped']:,} ({stats['drop_ratio']:.2%})")
        if stats['mode'] == 'REMOVE_BACKGROUND':
            print("  * 註：剔除所有觸及背景節點的邊，重現原論文 §5.3 "
                  "「移除背景節點將打斷大量 target 節點的 2-hop 連通」之效果。")
        else:
            print("  * 註：保留背景節點以維繫連通性並貢獻語意（原論文證實此時 AUC 較高）。")
        print("-" * 56)


# ════════════════════════════════════════════════════════════════════════════════
# §4  隨機切分專用零洩漏稽核器
# ════════════════════════════════════════════════════════════════════════════════
class RandomSplitAuditor:
    """
    隨機 (transductive) 切分專用稽核。與 DSL3.DataLeakageAuditor 不同——
    這裡「不檢查未來邊」（切分與時間無關），改檢查三件事：
      (1) train/valid/test 節點互斥；
      (2) 所有被切分節點皆為 target（label∈{0,1}），背景節點不得混入；
      (3) 若移除背景節點：過濾後的圖中不得有任何邊觸及背景節點。
    """

    def __init__(self, config: Dict[str, Any]):
        rs_cfg = config.get('split_strategy', {}).get('random_split', {})
        self.bg_label_values = list(rs_cfg.get('background_label_values', [2, 3]))
        self.remove_background = bool(rs_cfg.get('remove_background_nodes', False))

    def execute_audit(self,
                      masks: Dict[str, np.ndarray],
                      y: np.ndarray,
                      src_filtered: np.ndarray,
                      dst_filtered: np.ndarray,
                      participation_mask: np.ndarray) -> None:
        print("\n" + "#" * 60)
        print(" 啟動隨機切分零洩漏稽核 (Random-Split Leakage Audit)")
        print("#" * 60)

        train = set(masks['train'].tolist())
        valid = set(masks['valid'].tolist())
        test = set(masks['test'].tolist())

        # ── 稽核 1：節點互斥性 ──────────────────────────────────────────────────
        print("[稽核 1] 節點互斥性 (Train/Val/Test Disjointness)...")
        ov_tv = len(train & valid)
        ov_tt = len(train & test)
        ov_vt = len(valid & test)
        assert ov_tv == 0, f"穿越！Train ∩ Val = {ov_tv}"
        assert ov_tt == 0, f"穿越！Train ∩ Test = {ov_tt}"
        assert ov_vt == 0, f"穿越！Val ∩ Test = {ov_vt}"
        print(f"  -> 通過。Train={len(train):,} | Val={len(valid):,} | Test={len(test):,}，三者完全互斥。")

        # ── 稽核 2：標籤純度（mask 不得含背景節點）──────────────────────────────
        print("[稽核 2] 標籤純度 (僅 target 節點可被切分)...")
        is_background = np.isin(y, self.bg_label_values)
        for split in ('train', 'valid', 'test'):
            idx = masks[split]
            n_bg = int(is_background[idx].sum())
            assert n_bg == 0, \
                f"嚴重錯誤：{split} mask 含 {n_bg} 個背景節點（label∈{self.bg_label_values}）！"
            # 額外確認皆為 0/1
            uniq = np.unique(y[idx])
            assert set(uniq.tolist()).issubset({0, 1}), \
                f"{split} mask 含非預期標籤值：{uniq.tolist()}"
        print("  -> 通過。train/val/test 皆僅含 target 節點（label∈{0,1}）。")

        # ── 稽核 3：背景節點拓樸隔離（僅移除模式）──────────────────────────────
        if self.remove_background:
            print("[稽核 3] 背景節點拓樸隔離 (Background Topological Isolation)...")
            bg_in_src = int(is_background[src_filtered].sum())
            bg_in_dst = int(is_background[dst_filtered].sum())
            assert bg_in_src == 0 and bg_in_dst == 0, \
                (f"嚴重錯誤：移除模式下仍有邊觸及背景節點 "
                 f"(src={bg_in_src}, dst={bg_in_dst})！")
            n_participate = int(participation_mask.sum())
            print(f"  -> 通過。過濾後圖中無任何邊觸及背景節點；"
                  f"參與拓樸節點數 = {n_participate:,}（target only）。")
        else:
            print("[稽核 3] 略過（保留背景模式，背景節點本就應參與拓樸）。")

        print(" V 隨機切分稽核全數通過。標籤防線完整，達 transductive 零洩漏標準。")
        print("#" * 60)


# ════════════════════════════════════════════════════════════════════════════════
# §5  便利整合函式
# ════════════════════════════════════════════════════════════════════════════════
def prepare_random_split(config: Dict[str, Any],
                         y: np.ndarray,
                         src: np.ndarray,
                         dst: np.ndarray,
                         ts: np.ndarray,
                         npz_path: str
                         ) -> Dict[str, Any]:
    """
    一站式整合：載入切分 → 背景節點處理 → 稽核。

    回傳字典：
        train_idx / val_idx / test_idx : np.ndarray（int32，已排序）
        participation_mask             : np.ndarray[bool]，長度 N
        src_f / dst_f / ts_f           : 過濾後（或原始）的邊陣列
        edge_stats                     : 邊過濾統計
    """
    rs_cfg = config.get('split_strategy', {}).get('random_split', {})
    use_official = bool(rs_cfg.get('use_official_masks', True))

    # 1. 取得切分
    if use_official:
        masks = OfficialMaskLoader(config).load_from_npz(npz_path)
    else:
        masks = StratifiedRandomSplitter(config).generate(y)

    # 2. 背景節點處理
    controller = BackgroundNodeController(config)
    participation_mask = controller.build_participation_mask(y)
    src_f, dst_f, ts_f, edge_stats = controller.filter_edges(src, dst, ts, participation_mask)

    # 3. 稽核
    RandomSplitAuditor(config).execute_audit(masks, y, src_f, dst_f, participation_mask)

    return {
        'train_idx': masks['train'],
        'val_idx':   masks['valid'],
        'test_idx':  masks['test'],
        'participation_mask': participation_mask,
        'src_f': src_f,
        'dst_f': dst_f,
        'ts_f':  ts_f,
        'edge_stats': edge_stats,
    }
