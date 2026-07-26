"""计算设备选择。"""

from __future__ import annotations

import torch


def select_device(requested: str = "auto") -> torch.device:
    """选择 CPU 或 CUDA，并对不可用的显卡请求立即报错。"""

    normalized = requested.lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前 PyTorch 环境没有可用 CUDA 设备")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("runtime.device 只能是 auto、cpu 或 cuda")
    return torch.device(normalized)

