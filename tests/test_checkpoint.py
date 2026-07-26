"""检查点格式兼容测试。"""

import torch
from torch import nn

from distributed_watermark.utils.checkpoint import (
    load_model_weights,
    load_state_dict_file,
    save_model_weights,
)


def test_pure_state_dict_round_trip(tmp_path):
    model = nn.Linear(4, 2)
    path = save_model_weights(model, tmp_path / "model.pth", {"epoch": 1})
    restored = nn.Linear(4, 2)
    missing, unexpected = load_model_weights(restored, path, strict=True)
    assert missing == []
    assert unexpected == []
    assert torch.allclose(model.weight, restored.weight)


def test_data_parallel_prefix_is_removed(tmp_path):
    path = tmp_path / "parallel.pth"
    torch.save({"module.weight": torch.ones(2, 4), "module.bias": torch.zeros(2)}, path)
    state_dict = load_state_dict_file(path)
    assert set(state_dict) == {"weight", "bias"}

