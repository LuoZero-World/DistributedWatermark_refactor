"""实验报告的 JSON 与 CSV 输出。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"无法序列化类型：{type(value).__name__}")


def save_json(data: Mapping[str, Any], path: str | Path) -> Path:
    """保存结构化 JSON 报告。"""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(dict(data), stream, ensure_ascii=False, indent=2, default=_json_default)
    return output_path


def save_rows_csv(rows: Iterable[Mapping[str, Any]], path: str | Path) -> Path:
    """保存 UTF-8 BOM CSV，便于 Excel 和论文绘图读取。"""

    materialized = [dict(row) for row in rows]
    if not materialized:
        raise ValueError("CSV 报告至少需要一行数据")
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(materialized[0].keys())
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(materialized)
    return output_path
