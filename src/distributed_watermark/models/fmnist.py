"""FashionMNIST 分类网络。

层级名称 ``model1`` 与旧项目完全一致，因此旧 ``.pth`` 可严格加载。
"""

from __future__ import annotations

import torch
from torch import nn


class FMNISTNetwork(nn.Module):
    """旧项目使用的两段卷积分类器。"""

    def __init__(self) -> None:
        super().__init__()
        self.model1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=1, padding=1),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """返回十个服饰类别的未归一化 logits。"""

        return self.model1(inputs)

