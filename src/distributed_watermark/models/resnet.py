"""用于 CIFAR-10/100 的旧版 ResNet。

本文件保留 ``conv1/bn1/layer1...linear`` 参数命名，以兼容原项目权重。
"""

from __future__ import annotations

from typing import List, Type

import torch
import torch.nn.functional as functional
from torch import nn


class BasicBlock(nn.Module):
    """ResNet-18/34 的基础残差块。"""

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = functional.relu(self.bn1(self.conv1(inputs)))
        output = self.bn2(self.conv2(output))
        output += self.shortcut(inputs)
        return functional.relu(output)


class Bottleneck(nn.Module):
    """ResNet-50/101/152 的瓶颈残差块。"""

    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(
            planes, self.expansion * planes, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = functional.relu(self.bn1(self.conv1(inputs)))
        output = functional.relu(self.bn2(self.conv2(output)))
        output = self.bn3(self.conv3(output))
        output += self.shortcut(inputs)
        return functional.relu(output)


class _ResNet(nn.Module):
    """面向 32×32 图像的 ResNet 主干。"""

    def __init__(
        self,
        block: Type[BasicBlock] | Type[Bottleneck],
        num_blocks: List[int],
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(
        self,
        block: Type[BasicBlock] | Type[Bottleneck],
        planes: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for block_stride in strides:
            layers.append(block(self.in_planes, planes, block_stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = functional.relu(self.bn1(self.conv1(inputs)))
        output = self.layer1(output)
        output = self.layer2(output)
        output = self.layer3(output)
        output = self.layer4(output)
        output = functional.avg_pool2d(output, 4)
        output = output.view(output.size(0), -1)
        return self.linear(output)


def ResNet(depth: int, num_classes: int = 10) -> _ResNet:
    """按旧项目接口创建指定深度的 ResNet。"""

    structures = {
        18: (BasicBlock, [2, 2, 2, 2]),
        34: (BasicBlock, [3, 4, 6, 3]),
        50: (Bottleneck, [3, 4, 6, 3]),
        101: (Bottleneck, [3, 4, 23, 3]),
        152: (Bottleneck, [3, 8, 36, 3]),
    }
    if depth not in structures:
        raise NotImplementedError(f"不支持 ResNet-{depth}")
    block, blocks = structures[depth]
    return _ResNet(block, blocks, num_classes)

