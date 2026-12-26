"""只用随机输入和本地小文件，不读训练集或历史权重。"""

import math
from pathlib import Path

import pytest
import torch

from distributed_watermark.models.resnet import ResNet
from .fusion import match, recalibrate, signatures
from .metrics import score, summarize
from .transform import apply_plan, channels, copy_seed, make_plan


def test_reissue():
    guide = Path(__file__)
    seed = copy_seed(b"demo", guide, "001", "v1")
    assert seed != copy_seed(b"demo", guide, "002", "v1")
    assert seed != copy_seed(b"demo", guide, "001", "v2")
    a = channels(seed, "stage1", 64, math.log(2))
    b = channels(copy_seed(b"demo", guide, "001", "v1"), "stage1", 64, math.log(2))
    assert torch.equal(a.order, b.order) and torch.equal(a.scale, b.scale)
    assert sorted(a.order.tolist()) == list(range(64))
    assert a.scale.min() >= 0.5 and a.scale.max() < 2


@pytest.mark.parametrize("scale_conv", [True, False])
@torch.no_grad()
def test_resnet_equivalence_and_alignment(scale_conv):
    torch.manual_seed(9)
    model = ResNet(18, 100).double().eval()
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.running_mean.uniform_(-0.1, 0.1)
            layer.running_var.uniform_(0.3, 1.5)
            layer.bias.uniform_(-0.1, 0.1)
            layer.eps = 0.03  # 故意放大 eps，省略 BN 修正时测试应失败。
    x = torch.rand(4, 3, 32, 32, dtype=torch.float64)
    expected = model(x)
    before = signatures(model, x)
    plan = make_plan(model, b"demo", math.log(2))
    assert len(plan) == 12
    apply_plan(model, plan, scale_conv)
    torch.testing.assert_close(model(x), expected, rtol=1e-10, atol=1e-10)
    after = signatures(model, x)
    for name, (order, scale) in plan.items():
        # 同一 stage 的主分支、投影捷径和其他块须满足同一个关系。
        torch.testing.assert_close(after[name], before[name][order] * scale[:, None])
    inverse = match(before, after)
    apply_plan(model, inverse, scale_conv)
    torch.testing.assert_close(model(x), expected, rtol=1e-10, atol=1e-10)
    assert torch.equal(inverse["stage1"].order, plan["stage1"].order.argsort())


def test_bn_only_changes_statistics():
    model = ResNet(18).eval()
    weight = model.conv1.weight.detach().clone()
    recalibrate(model, torch.rand(6, 3, 32, 32), 3)
    assert model.bn1.num_batches_tracked.item() == 2
    assert not model.bn1.training and model.bn1.momentum == 0.1
    assert torch.equal(weight, model.conv1.weight)


def test_detection_and_undefined_rates():
    members = ["a", "b"]
    wsr = {"a": 0.5, "b": 0.2, "c": 1}
    result = score(0.85, wsr, members, 0.85, 0.5)
    assert result["hits"] == result["false_hits"] == 1
    assert result["usable"] and not result["attack_success"]
    screened = score(0.85, wsr, members, 0.85, 0.5, {"a": 0.1, "b": 0, "c": 0}, 0.2)
    assert screened["attack_success"]
    failed = score(0.1, {"a": 0.1, "b": 0.2}, members, 0.85, 0.5)
    row = dict(mode="perm", attack="average", bn="original", k=2, **failed)
    summary = next(summarize([row]))
    assert summary["attack_success_rate"] == 0
    assert summary["trace_if_usable"] is None and summary["innocent_fpr"] is None
