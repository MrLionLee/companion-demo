"""Provider schema 共用的 strict object 规则。"""

from __future__ import annotations

from typing import Any


def ensure_strict_json_schema(value: Any) -> None:
    """就地补齐 strict JSON Schema 的 object 边界，并递归处理子 schema。"""

    if isinstance(value, list):
        for item in value:
            ensure_strict_json_schema(item)
        return
    if not isinstance(value, dict):
        return

    properties = value.get("properties")
    if value.get("type") == "object" or isinstance(properties, dict):
        value["additionalProperties"] = False
        if isinstance(properties, dict):
            value["required"] = list(properties)

    for child in value.values():
        ensure_strict_json_schema(child)
