"""三种数据集、DataLoader 与中毒训练集封装。"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import (
    Compose,
    RandomCrop,
    RandomHorizontalFlip,
    ToTensor,
)

from .utils.reproducibility import seed_worker
from .watermark.trigger import add_trigger


@dataclass(frozen=True)
class DatasetSpec:
    """描述数据集输入尺寸、通道数和类别数。"""

    name: str
    channels: int
    image_size: int
    num_classes: int


def get_dataset_spec(dataset_name: str) -> DatasetSpec:
    """返回数据集固定属性。"""

    normalized = dataset_name.upper()
    if normalized == "FMNIST":
        return DatasetSpec(normalized, channels=1, image_size=28, num_classes=10)
    if normalized == "CIFAR10":
        return DatasetSpec(normalized, channels=3, image_size=32, num_classes=10)
    if normalized == "CIFAR100":
        return DatasetSpec(normalized, channels=3, image_size=32, num_classes=100)
    raise ValueError(f"不支持的数据集：{dataset_name}")


def build_transforms(dataset_name: str) -> Tuple[Compose, Compose]:
    """复现旧项目的数据增强，不额外引入归一化。"""

    spec = get_dataset_spec(dataset_name)
    train_transform = Compose(
        [
            ToTensor(),
            RandomCrop(spec.image_size, padding=4),
            RandomHorizontalFlip(),
        ]
    )
    test_transform = Compose([ToTensor()])
    return train_transform, test_transform


def build_datasets(
    dataset_name: str,
    root: str | Path,
    *,
    download: bool = True,
) -> Tuple[Dataset, Dataset]:
    """创建官方训练集与测试集；按用户要求不划分验证集。"""

    normalized = dataset_name.upper()
    classes = {
        "FMNIST": torchvision.datasets.FashionMNIST,
        "CIFAR10": torchvision.datasets.CIFAR10,
        "CIFAR100": torchvision.datasets.CIFAR100,
    }
    if normalized not in classes:
        raise ValueError(f"不支持的数据集：{dataset_name}")
    train_transform, test_transform = build_transforms(normalized)
    dataset_class = classes[normalized]
    train_dataset = dataset_class(
        root=str(root), train=True, download=download, transform=train_transform
    )
    test_dataset = dataset_class(
        root=str(root), train=False, download=download, transform=test_transform
    )
    return train_dataset, test_dataset


def make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    drop_last: bool = False,
    pin_memory: bool = True,
) -> DataLoader:
    """创建带确定随机源的 DataLoader。"""

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory and torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator,
    )


class PoisonedTrainingDataset(Dataset):
    """在固定比例训练样本上叠加触发器并改成目标标签。"""

    def __init__(
        self,
        base_dataset: Dataset,
        pattern: torch.Tensor,
        target_label: int,
        poisoned_rate: float,
        seed: int,
    ) -> None:
        if not 0.0 <= poisoned_rate <= 1.0:
            raise ValueError("poisoned_rate 必须位于 [0, 1]")
        self.base_dataset = base_dataset
        self.pattern = pattern.detach().cpu()
        self.target_label = int(target_label)

        # 使用局部随机源，避免污染训练器的全局采样顺序。
        indices = list(range(len(base_dataset)))
        random.Random(seed).shuffle(indices)
        poisoned_count = int(len(indices) * poisoned_rate)
        self.poisoned_indices = frozenset(indices[:poisoned_count])

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        image, label = self.base_dataset[index]
        if index in self.poisoned_indices:
            image = add_trigger(image, self.pattern)
            label = self.target_label
        return image, label

