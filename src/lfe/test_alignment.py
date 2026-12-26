"""不需要数据集，检查排序口径、模拟融合和查询图约束。"""

import torch
from torch import nn

from distributed_watermark.models.resnet import ResNet
from .probes import optimize, proxy_model
from .ranking import summarize


def test_ties_outsiders_and_unusable():
    rows = []
    for group, scores in [("a|b", [0.8, 0.4, 0.8]), ("a|c", [0.7, 0.1, 0.5]),
                          ("b|c", [0.8, 0, 0]), ("a|b|c", [1, 1, 1]),
                          ("other", [0.2, 0.5, 0.9]), ("", [1, 1, 1])]:
        for user, value in zip("abc", scores):
            rows.append(dict(method="copy", bn="original", members=group, score=value,
                             member=str(user in group.split("|")), usable=str(group != "b|c")))
    result, = summarize(rows)
    assert result["groups"] == 2 and result["strict_top"] == 1 and result["tied"] == 1
    assert result["external_hits"] == result["external_models"] == 1
    assert result["false_at_half"] == 1 and result["negatives"] == 2


def test_queries_do_not_modify_models():
    torch.manual_seed(11)
    x = torch.rand(4, 3, 4, 4)
    models = [nn.Sequential(nn.Flatten(), nn.Linear(48, 10)).requires_grad_(False)
              for _ in range(3)]
    before = [m(x) for m in models]
    q = optimize(x, torch.arange(4), *models, steps=2)
    assert 0 <= q.min() and q.max() <= 1
    assert 0 < (q - x).abs().max() <= 16 / 255 + 1e-6
    for model, logits in zip(models, before):
        assert torch.equal(logits, model(x))


def test_proxy_keeps_inputs_frozen():
    model = ResNet(18, 10).eval().requires_grad_(False)
    x = torch.rand(3, 3, 32, 32)
    before = model(x)
    proxy = proxy_model(model, model, x, 0.35)
    torch.testing.assert_close(proxy(x), before)
    assert torch.equal(model(x), before)
