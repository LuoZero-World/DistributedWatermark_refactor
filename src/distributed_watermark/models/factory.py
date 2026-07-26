"""按数据集创建默认模型。"""

from __future__ import annotations

from torch import nn

from .fmnist import FMNISTNetwork
from .resnet import ResNet


def build_model(
    dataset_name: str,
    num_classes: int,
    *,
    resnet_depth: int = 18,
) -> nn.Module:
    """按数据集创建模型；CIFAR 的 ResNet 深度可由配置指定。"""

    normalized = dataset_name.upper()
    if normalized == "FMNIST":
        if num_classes != 10:
            raise ValueError("FMNIST 的 num_classes 必须为 10")
        return FMNISTNetwork()
    if normalized in {"CIFAR10", "CIFAR100"}:
        return ResNet(resnet_depth, num_classes=num_classes)
    raise ValueError(f"不支持的数据集：{dataset_name}")
