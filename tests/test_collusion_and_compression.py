"""合谋与模型压缩测试。"""

import torch

from distributed_watermark.experiments.collusion import (
    average_state_dicts,
    mix_basic_blocks,
)
from distributed_watermark.experiments.compression import (
    quantize_model,
    weight_prune,
)
from distributed_watermark.models import FMNISTNetwork, ResNet


def test_average_state_dicts_preserves_integer_counter():
    first = {
        "weight": torch.tensor([1.0, 3.0]),
        "counter": torch.tensor(2, dtype=torch.long),
    }
    second = {
        "weight": torch.tensor([3.0, 5.0]),
        "counter": torch.tensor(4, dtype=torch.long),
    }
    result = average_state_dicts([first, second])
    assert torch.allclose(result["weight"], torch.tensor([2.0, 4.0]))
    assert result["counter"].dtype == torch.long
    assert result["counter"].item() == 2


def test_block_mixing_uses_multiple_sources():
    first = ResNet(18, 10).state_dict()
    second = {key: torch.ones_like(value) for key, value in first.items()}
    mixed = mix_basic_blocks([first, second])
    assert torch.equal(mixed["layer1.1.conv1.weight"], second["layer1.1.conv1.weight"])
    assert torch.equal(mixed["conv1.weight"], first["conv1.weight"])


def test_pruning_and_quantization_return_independent_models():
    model = FMNISTNetwork()
    pruned = weight_prune(model, 50)
    quantized = quantize_model(model, 3)
    assert pruned is not model
    assert quantized is not model
    assert any(torch.count_nonzero(p) < p.numel() for p in pruned.parameters())

