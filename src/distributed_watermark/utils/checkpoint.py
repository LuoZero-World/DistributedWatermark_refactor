"""兼容旧项目的模型检查点读写。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import torch
from torch import nn


def _torch_load(path: Path, map_location: str | torch.device) -> Any:
    """优先使用安全的 weights_only 模式，并兼容旧版 PyTorch。"""

    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def extract_state_dict(payload: Any) -> Dict[str, torch.Tensor]:
    """同时接受纯 state_dict 与常见封装检查点格式。"""

    if isinstance(payload, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            nested = payload.get(key)
            if isinstance(nested, Mapping):
                payload = nested
                break
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("检查点中没有可识别的 state_dict")

    state_dict: Dict[str, torch.Tensor] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError("state_dict 必须由字符串键和 Tensor 值组成")
        state_dict[key] = value

    # 兼容 nn.DataParallel 保存的 module.* 键。
    if all(key.startswith("module.") for key in state_dict):
        state_dict = {key[7:]: value for key, value in state_dict.items()}
    return state_dict


def load_state_dict_file(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Dict[str, torch.Tensor]:
    """从磁盘读取并规范化 state_dict。"""

    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"模型检查点不存在：{checkpoint_path}")
    return extract_state_dict(_torch_load(checkpoint_path, map_location))


def load_model_weights(
    model: nn.Module,
    path: str | Path,
    *,
    strict: bool = True,
    map_location: str | torch.device = "cpu",
) -> Tuple[list[str], list[str]]:
    """加载权重并返回缺失键与多余键。"""

    result = model.load_state_dict(
        load_state_dict_file(path, map_location),
        strict=strict,
    )
    return list(result.missing_keys), list(result.unexpected_keys)


def save_model_weights(
    model: nn.Module,
    path: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """保存纯 state_dict，使新文件仍可被旧项目直接读取。"""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    unwrapped = model.module if isinstance(model, nn.DataParallel) else model
    torch.save(unwrapped.state_dict(), output_path)

    if metadata is not None:
        with output_path.with_suffix(".meta.json").open("w", encoding="utf-8") as stream:
            json.dump(dict(metadata), stream, ensure_ascii=False, indent=2)
    return output_path

