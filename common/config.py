"""
common/config.py
================
單一設定來源：`configs/base.yaml` + `configs/<dataset>.yaml` + CLI 覆寫。

三層合併，後者覆蓋前者：

    base.yaml            全資料集共用的預設與紀律
    <dataset>.yaml       該資料集特有的語義與已校準參數
    CLI 參數             單次實驗的臨時覆寫

設計原則沿用 ingestion 規範：**凡是會出現在論文裡的數字，都必須在設定檔中具名。**
特別是會改變正負邊比例的參數，全部集中在 `signed_graph.sign_sensitive` 區段，
並由 `sign_sensitive_parameters()` 匯出成一份清單寫進報告，
使「這次的負邊比例是哪些旋鈕造成的」永遠可以回溯。
"""

from __future__ import annotations

import copy
import os
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore

DEFAULT_CONFIG_DIR = "configs"
BASE_CONFIG = "base.yaml"

#: 直接決定符號分佈的參數（item 14）。這些是未來做參數掃描的軸。
SIGN_SENSITIVE_KEYS: List[str] = [
    "features.normalize",            # 置中與否直接決定餘弦能否為負
    "features.nan_fill",
    "signed_graph.temperature_tau",
    "signed_graph.cos_shift.enabled",
    "signed_graph.cos_shift.quantile_p",
    "signed_graph.cos_shift.kappa",
    "signed_graph.homophilic_override.enabled",
    "signed_graph.homophilic_override.critical_features",
    "signed_graph.homophilic_override.delta",
    "signed_graph.heterophilic_override.enabled",
    "signed_graph.heterophilic_override.top_k",
    "signed_graph.heterophilic_override.profiling_metric",
    "signed_graph.heterophilic_override.threshold_mode",
    "signed_graph.heterophilic_override.thresholds",
    "signed_graph.heterophilic_override.quantile_p",
    "graph_construction.relations",  # 選不同關係子集會換掉整組邊
]


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: str) -> Dict[str, Any]:
    if yaml is None:
        raise ImportError("需要 pyyaml：pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_path(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    """
    取出 dotted-path 的值；**顯式的 null 視同未設定**。

    這一行曾造成一次靜默的未來洩漏：base.yaml 寫 `snapshot_policy: null`
    表示「依協定自動決定」，但舊版的實作看到鍵存在就回傳 None，
    於是 OOT 協定拿到 None、快照退化為全圖、cut_points 連帶為 None、
    時間檢查全部走 N/A —— 洩漏稽核照樣印出 PASS。
    YAML 的 null 在本專案中一律表示「請用預設值」。
    """
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return default if node is None else node


def set_path(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def load_config(dataset: str,
                config_dir: str = DEFAULT_CONFIG_DIR,
                overrides: Optional[Dict[str, Any]] = None,
                required: bool = True) -> Dict[str, Any]:
    """載入 base + <dataset> 並套用 dotted-path 覆寫。"""
    base_path = os.path.join(config_dir, BASE_CONFIG)
    cfg: Dict[str, Any] = _read_yaml(base_path) if os.path.exists(base_path) else {}

    ds_path = os.path.join(config_dir, f"{dataset}.yaml")
    if os.path.exists(ds_path):
        cfg = _deep_merge(cfg, _read_yaml(ds_path))
    elif required:
        raise FileNotFoundError(
            f"找不到 {ds_path}。每個資料集都必須有自己的設定檔："
            f"同質覆寫的關鍵維度、異質門檻等參數在不同資料集之間沒有任何理由通用。")

    cfg.setdefault("dataset", {})["key"] = dataset
    for dotted, value in (overrides or {}).items():
        if value is not None:
            set_path(cfg, dotted, value)
    return cfg


def sign_sensitive_parameters(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """匯出所有會影響正負邊比例的參數值，供報告與參數掃描使用。"""
    return {k: get_path(cfg, k) for k in SIGN_SENSITIVE_KEYS}


def describe_provenance(cfg: Dict[str, Any], config_dir: str, dataset: str) -> Dict[str, Any]:
    return {
        "config_dir": config_dir,
        "base": os.path.join(config_dir, BASE_CONFIG),
        "dataset_config": os.path.join(config_dir, f"{dataset}.yaml"),
        "sign_sensitive_parameters": sign_sensitive_parameters(cfg),
    }
