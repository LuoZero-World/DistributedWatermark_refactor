"""参数平均与 ResNet BasicBlock 拼接合谋攻击。"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from ..config import ExperimentConfig, require_list
from ..utils.checkpoint import load_state_dict_file
from ..utils.reporting import save_json, save_rows_csv
from .evaluate import evaluate_checkpoint


BASIC_BLOCK_RE = re.compile(r"^(layer[1-4]\.\d+)\.")


def _validate_state_dicts(
    state_dicts: Sequence[Dict[str, torch.Tensor]],
    model_paths: Sequence[Path],
) -> None:
    """要求所有模型拥有完全相同的参数键和形状。"""

    reference_keys = list(state_dicts[0].keys())
    for index, state_dict in enumerate(state_dicts[1:], start=1):
        if list(state_dict.keys()) != reference_keys:
            raise ValueError(f"模型参数键不一致：{model_paths[index]}")
        for key in reference_keys:
            if state_dict[key].shape != state_dicts[0][key].shape:
                raise ValueError(f"参数形状不一致：{model_paths[index]} -> {key}")


def average_state_dicts(
    state_dicts: Sequence[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """逐参数平均；整型 BatchNorm 计数器沿用首个模型。"""

    averaged: Dict[str, torch.Tensor] = {}
    for key in state_dicts[0]:
        values = [state_dict[key] for state_dict in state_dicts]
        if values[0].is_floating_point() or values[0].is_complex():
            averaged[key] = torch.stack(values, dim=0).mean(dim=0)
        else:
            averaged[key] = values[0].clone()
    return averaged


def mix_basic_blocks(
    state_dicts: Sequence[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """按 BasicBlock 轮流选择参与者，其他层沿用首个模型。"""

    mixed = copy.deepcopy(state_dicts[0])
    blocks: List[str] = []
    for key in state_dicts[0]:
        match = BASIC_BLOCK_RE.match(key)
        if match and match.group(1) not in blocks:
            blocks.append(match.group(1))
    if not blocks:
        raise ValueError("block 合谋只适用于带 layer1.0.* 键的 ResNet")

    for block_index, block_name in enumerate(blocks):
        source_index = block_index % len(state_dicts)
        prefix = f"{block_name}."
        for key in mixed:
            if key.startswith(prefix):
                mixed[key] = state_dicts[source_index][key].clone()
        print(f"[合谋拼接] {block_name} <- 参与者 {source_index + 1}")
    return mixed


def _resolve_paths(config: ExperimentConfig, values) -> List[Path]:
    result = []
    for value in values:
        path = Path(str(value))
        if not path.is_absolute():
            path = config.project_root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"实验输入不存在：{path}")
        result.append(path)
    return result


def run_collusion(config: ExperimentConfig) -> Path:
    """生成合谋模型，并用每位参与者的触发器逐一检测。"""

    model_paths = _resolve_paths(
        config,
        require_list(config.get("collusion.model_paths"), "collusion.model_paths", minimum=2),
    )
    trigger_paths = _resolve_paths(
        config,
        require_list(
            config.get("collusion.trigger_paths"),
            "collusion.trigger_paths",
            minimum=2,
        ),
    )
    if len(model_paths) != len(trigger_paths):
        raise ValueError("collusion.model_paths 与 trigger_paths 数量必须一致")

    state_dicts = [load_state_dict_file(path, "cpu") for path in model_paths]
    _validate_state_dicts(state_dicts, model_paths)
    method = str(config.get("collusion.method", "average")).lower()
    if method == "average":
        colluded = average_state_dicts(state_dicts)
    elif method == "block":
        colluded = mix_basic_blocks(state_dicts)
    else:
        raise ValueError("collusion.method 只能是 average 或 block")

    name = str(config.require("dataset.name")).upper()
    output_dir = config.path(
        "collusion.output_dir", f"outputs/{name.lower()}/collusion"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"colluded_{method}.pth"
    torch.save(colluded, model_path)

    threshold = float(config.get("collusion.detection_threshold", 0.7))
    rows: List[Dict[str, object]] = []
    clean_accuracy = None
    for index, trigger_path in enumerate(trigger_paths, start=1):
        metrics = evaluate_checkpoint(config, model_path, trigger_path)
        clean_accuracy = metrics["clean_accuracy"]
        rows.append(
            {
                "participant": index,
                "trigger_path": str(trigger_path),
                "legacy_wsr": metrics["legacy_wsr"],
                "strict_asr": metrics["strict_asr"],
                "detected": metrics["legacy_wsr"] >= threshold,
            }
        )
    detection_rate = sum(bool(row["detected"]) for row in rows) / len(rows)
    save_json(
        {
            "method": method,
            "model_paths": model_paths,
            "colluded_model": model_path,
            "clean_accuracy": clean_accuracy,
            "detection_threshold": threshold,
            "detection_rate": detection_rate,
            "participants": rows,
        },
        output_dir / f"report_{method}.json",
    )
    save_rows_csv(rows, output_dir / f"participants_{method}.csv")
    return model_path

