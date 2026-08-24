"""
validation/sanity_gate.py
=========================
Graph Construction 前的 Dataset Sanity Gate (Regulation §17)。

把 schema / temporal / leakage / graph 四組檢查彙整成一張 [PASS] 清單。
任何資料集若未通過，`allowed_to_train` 為 False —— 這是一個回傳值，
也是模型層唯一該讀的旗標。
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..canonical.constants import SANITY_GATE_ITEMS

#: gate 項目 -> (來源區塊, 該區塊中的 check 名稱)
_ITEM_SOURCES: Dict[str, Tuple[str, str]] = {
    "node ID continuous": ("schema", "node ID continuous"),
    "feature/label/node alignment": ("schema", "feature/label/node alignment"),
    "all edge endpoints valid": ("schema", "all edge endpoints valid"),
    "no NaN/Inf": ("schema", "no NaN/Inf"),
    "label mapping verified": ("schema", "label mapping verified"),
    "temporal capability declared": ("temporal", "temporal capability declared"),
    "split protocol declared": ("temporal", "split protocol declared"),
    "sparse representation verified": ("graph", "sparse representation verified"),
    "relation count verified": ("graph", "relation count verified"),
    "graph is not accidentally empty": ("graph", "graph is not accidentally empty"),
}


def _find(block: Dict[str, Any], name: str) -> Dict[str, Any] | None:
    for c in block.get("checks", []):
        if c.get("check") == name:
            return c
    return None


def run_sanity_gate(schema: Dict[str, Any],
                    temporal: Dict[str, Any],
                    leakage: Dict[str, Any],
                    graph: Dict[str, Any],
                    label_audit: Dict[str, Any]) -> Dict[str, Any]:
    blocks = {"schema": schema, "temporal": temporal, "graph": graph}
    items: List[Dict[str, Any]] = []

    for item in SANITY_GATE_ITEMS:
        if item == "class distribution reported":
            ok = bool(label_audit.get("canonical_distribution"))
            items.append({"item": item, "status": "PASS" if ok else "FAIL",
                          "detail": label_audit.get("canonical_distribution")})
            continue
        if item == "leakage audit passed":
            items.append({"item": item,
                          "status": "PASS" if leakage.get("passed") else "FAIL",
                          "detail": leakage.get("summary")})
            continue
        src = _ITEM_SOURCES.get(item)
        if src is None:
            items.append({"item": item, "status": "UNKNOWN"})
            continue
        block_name, check_name = src
        found = _find(blocks[block_name], check_name)
        items.append({
            "item": item,
            "status": found["status"] if found else "MISSING",
            "source": f"{block_name}.{check_name}",
        })

    fails = [i["item"] for i in items if i["status"] in ("FAIL", "MISSING", "UNKNOWN")]
    blocked = [i["item"] for i in items if i["status"] == "BLOCKED"]
    exempt = [i["item"] for i in items if i["status"] == "PASS-BY-EXEMPTION"]

    allowed = not fails and not blocked
    return {
        "allowed_to_train": allowed,
        "items": items,
        "failed_items": fails,
        "blocked_items": blocked,
        "exempted_items": exempt,
        "verdict": ("PASS" if allowed and not exempt else
                    "PASS-WITH-EXEMPTION" if allowed else
                    "BLOCKED" if blocked else "FAIL"),
    }


def format_gate_table(gate: Dict[str, Any]) -> str:
    """列印成人眼可讀的 [PASS] 清單。"""
    lines = []
    width = max(len(i["item"]) for i in gate["items"]) + 2
    for i in gate["items"]:
        lines.append(f"[{i['status']:^18}] {i['item']:<{width}}")
    lines.append("-" * (width + 22))
    lines.append(f"[{gate['verdict']:^18}] allowed_to_train = {gate['allowed_to_train']}")
    return "\n".join(lines)
