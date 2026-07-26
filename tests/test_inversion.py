"""触发器反演最小烟雾测试。"""

import torch
from torch import nn

from distributed_watermark.watermark.inversion import PixelBackdoor


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Flatten(), nn.Linear(16, 2))

    def forward(self, inputs):
        return self.layers(inputs)


def test_inversion_runs_two_steps_on_cpu():
    model = TinyClassifier()
    inverter = PixelBackdoor(
        model,
        None,
        shape=(1, 4, 4),
        device=torch.device("cpu"),
        num_classes=2,
        steps=2,
        batch_size=2,
        guide_pattern=torch.zeros(1, 4, 4),
        learning_rate=0.001,
        min_learning_rate=0.0001,
    )
    inputs = torch.rand(4, 1, 4, 4)
    labels = torch.zeros(4, dtype=torch.long)
    pattern, history = inverter.generate(
        (999, 1),
        inputs,
        labels,
        attack_size=4,
    )
    assert pattern.shape == (1, 4, 4)
    assert len(history) == 2
