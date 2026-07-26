"""中毒数据集和触发器工具测试。"""

import torch
from torch.utils.data import TensorDataset

from distributed_watermark.data import PoisonedTrainingDataset
from distributed_watermark.watermark.trigger import add_trigger


def test_add_trigger_clamps_values():
    images = torch.full((2, 1, 4, 4), 0.8)
    pattern = torch.full((1, 4, 4), 0.5)
    result = add_trigger(images, pattern)
    assert torch.all(result == 1.0)


def test_poisoned_dataset_is_seeded_and_changes_labels():
    images = torch.zeros(10, 1, 4, 4)
    labels = torch.arange(10)
    base = TensorDataset(images, labels)
    pattern = torch.ones(1, 4, 4) * 0.25
    poisoned = PoisonedTrainingDataset(base, pattern, 1, 0.3, seed=666)
    assert len(poisoned.poisoned_indices) == 3
    for index in poisoned.poisoned_indices:
        image, label = poisoned[index]
        assert label == 1
        assert torch.allclose(image, pattern)

