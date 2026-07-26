"""触发器读取、保存与像素叠加。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import Compose, Grayscale, Resize, ToPILImage, ToTensor

from ..utils.checkpoint import _torch_load


def add_trigger(images: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
    """复现旧实现：直接相加并截断到 [0, 1]。"""

    return torch.clamp(images + pattern.to(images.device, images.dtype), 0.0, 1.0)


def image_to_pattern(
    path: str | Path,
    *,
    channels: int,
    image_size: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """把引导图或旧 PNG 触发器转换为 CHW 浮点张量。"""

    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"触发器图片不存在：{image_path}")
    mode = "L" if channels == 1 else "RGB"
    with Image.open(image_path) as image:
        converted = image.convert(mode)
        transform = Compose([Resize((image_size, image_size)), ToTensor()])
        return transform(converted) * float(scale)


def load_trigger(
    path: str | Path,
    *,
    channels: int,
    image_size: int,
) -> torch.Tensor:
    """优先读取无损 ``.pt``，同时兼容旧项目的 PNG/JPG。"""

    trigger_path = Path(path)
    if trigger_path.suffix.lower() in {".pt", ".pth"}:
        payload: Any = _torch_load(trigger_path, "cpu")
        if isinstance(payload, dict) and "pattern" in payload:
            payload = payload["pattern"]
        if not isinstance(payload, torch.Tensor):
            raise ValueError(f"触发器文件不包含 Tensor：{trigger_path}")
        pattern = payload.detach().float().cpu()
    else:
        pattern = image_to_pattern(
            trigger_path,
            channels=channels,
            image_size=image_size,
        )

    expected = (channels, image_size, image_size)
    if tuple(pattern.shape) != expected:
        raise ValueError(
            f"触发器形状应为 {expected}，实际为 {tuple(pattern.shape)}：{trigger_path}"
        )
    return pattern


def save_trigger(pattern: torch.Tensor, output_dir: str | Path) -> tuple[Path, Path]:
    """同时保存精确张量与便于观察的 PNG 预览。"""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    tensor_path = directory / "trigger.pt"
    preview_path = directory / "trigger_preview.png"
    cpu_pattern = pattern.detach().float().cpu()
    torch.save({"pattern": cpu_pattern}, tensor_path)

    # 预览图仅展示 [0,1] 部分；实验始终使用 trigger.pt 保留负像素。
    preview = torch.clamp(cpu_pattern, 0.0, 1.0)
    ToPILImage()(preview).save(preview_path)
    return tensor_path, preview_path
