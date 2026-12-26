"""检查跨阶段最容易出错的两个边界。"""

import torch
from torch import nn

from .stages import optimize, verify


def test_calibration_keeps_original_guide_as_center():
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2, bias=False)).eval().requires_grad_(False)
    with torch.no_grad():
        model[1].weight[0].zero_()
        model[1].weight[1].fill_(1.)
    guide = torch.full((1, 2, 2), .25)
    batch = torch.zeros(4, 1, 2, 2)
    radius = 0.01
    trigger = optimize(model, guide, guide, 1, [batch] * 3, radius)
    calibrated = optimize(model, guide, trigger, 1, [batch] * 3, radius, [model])
    torch.testing.assert_close(calibrated, guide + radius)


def test_no_passing_strength_is_counted():
    model = nn.Sequential(nn.Flatten(), nn.Linear(4, 2))
    delta = torch.zeros(1, 2, 2)
    probes = {"a": (delta, None), "b": (delta, 0.85)}
    rows, results = verify({"a": model, "b": model}, {"full": probes}, {}, 1,
                           torch.zeros(4, 1, 2, 2))
    assert results[0]["failed"] == 1
    assert results[0]["pairs"] == 1
    assert all(r["wsr"] is None for r in rows if r["user"] == "a")
