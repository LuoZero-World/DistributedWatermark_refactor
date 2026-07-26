"""剪枝与均匀量化鲁棒性实验。"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn

from ..config import ExperimentConfig
from ..data import get_dataset_spec
from ..models import build_model
from ..utils.checkpoint import load_model_weights, save_model_weights
from ..utils.reporting import save_json, save_rows_csv
from .evaluate import evaluate_checkpoint


def weight_prune(model: nn.Module, pruning_percent: float) -> nn.Module:
    """复现旧实验的全局幅值剪枝。"""

    new_model = copy.deepcopy(model)
    if pruning_percent == 0:
        return new_model
    if not 0 <= pruning_percent <= 100:
        raise ValueError("剪枝比例必须位于 [0, 100]")

    weights = np.concatenate(
        [
            parameter.detach().abs().cpu().numpy().reshape(-1)
            for parameter in new_model.parameters()
            if parameter.ndim != 1
        ]
    )
    threshold = float(np.percentile(weights, pruning_percent))
    with torch.no_grad():
        for parameter in new_model.parameters():
            parameter.mul_(parameter.abs() > threshold)
    return new_model


def quantize_parameter(parameter: nn.Parameter, bits: int) -> None:
    """把参数均匀映射到 2**bits 个区间中心。"""

    if bits <= 0:
        raise ValueError("量化位数必须为正整数")
    levels = 2**bits
    with torch.no_grad():
        minimum = parameter.data.min()
        maximum = parameter.data.max()
        if (maximum - minimum).abs() < 1e-8:
            return
        bins = torch.linspace(
            minimum, maximum, steps=levels + 1, device=parameter.device
        )
        centers = (bins[:-1] + bins[1:]) / 2
        indices = torch.bucketize(parameter.data.reshape(-1), bins[1:-1])
        parameter.data = centers[indices].view_as(parameter.data)


def quantize_model(model: nn.Module, bits: int) -> nn.Module:
    """对模型全部可训练参数执行旧版均匀量化。"""

    new_model = copy.deepcopy(model)
    for parameter in new_model.parameters():
        quantize_parameter(parameter, bits)
    return new_model


def run_compression(config: ExperimentConfig) -> Dict[str, object]:
    """逐个加载原模型，独立执行剪枝/量化并评估水印。"""

    name = str(config.require("dataset.name")).upper()
    spec = get_dataset_spec(name)
    model_path = config.path("compression.model_path", must_exist=True)
    trigger_path = config.path("compression.trigger_path", must_exist=True)
    output_dir = config.path(
        "compression.output_dir", f"outputs/{name.lower()}/compression"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    experiments = []
    for percent in config.get("compression.pruning_percents", []):
        experiments.append(("pruning", float(percent)))
    for bits in config.get("compression.quantization_bits", [3, 4, 5, 6]):
        experiments.append(("quantization", int(bits)))
    if not experiments:
        raise ValueError("至少配置一个剪枝比例或量化位数")

    for method, value in experiments:
        base_model = build_model(
            name,
            spec.num_classes,
            resnet_depth=int(config.get("model.depth", 18)),
        )
        load_model_weights(base_model, model_path, strict=True)
        if method == "pruning":
            compressed = weight_prune(base_model, float(value))
            label = f"pruning_{value:g}"
        else:
            compressed = quantize_model(base_model, int(value))
            label = f"quantization_{int(value)}bit"
        compressed_path = save_model_weights(
            compressed,
            output_dir / f"{label}.pth",
            {"method": method, "value": value},
        )
        metrics = evaluate_checkpoint(config, compressed_path, trigger_path)
        row: Dict[str, object] = {
            "method": method,
            "value": value,
            "checkpoint": str(compressed_path),
            "clean_accuracy": metrics["clean_accuracy"],
            "legacy_wsr": metrics["legacy_wsr"],
            "strict_asr": metrics["strict_asr"],
        }
        rows.append(row)
        print(
            f"[压缩实验] {label} clean={metrics['clean_accuracy']:.4f} "
            f"legacy_wsr={metrics['legacy_wsr']:.4f}"
        )

    report: Dict[str, object] = {
        "source_model": str(model_path),
        "trigger_path": str(trigger_path),
        "results": rows,
    }
    save_json(report, output_dir / "report.json")
    save_rows_csv(rows, output_dir / "report.csv")
    return report
