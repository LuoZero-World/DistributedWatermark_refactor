import torch
from torch import nn

from .calibrate import margin, refine
from .run import choose_strength, summarize


def test_margin():
    x = torch.tensor([[2., 1., 4.], [1., 5., 3.]])
    assert margin(x, 1).tolist() == [-3., 2.]


def test_only_trigger_changes():
    owner, a, b = [nn.Sequential(nn.Flatten(), nn.Linear(4, 3)).eval().requires_grad_(False)
                   for _ in range(3)]
    x = torch.rand(5, 1, 2, 2)
    delta = torch.zeros_like(x[0])
    before = [m(x) for m in (owner, a, b)]
    for method in ("prob", "margin", "pool", "pool_prob"):
        new = refine(owner, [a, b], delta, 1, [x] * 3, method, radius=0.012)
        assert new.abs().max() <= 0.012001 and not delta.any()
        assert not new.requires_grad
    for model, y in zip((owner, a, b), before):
        assert torch.equal(model(x), y)


def test_strength_uses_first_passing_value():
    def classifier(x):
        v = x.flatten(1)[:, 0]
        return torch.stack([0.32 * torch.ones_like(v), v], dim=1)
    inputs = torch.zeros(20, 1, 1, 1)
    assert choose_strength(classifier, inputs, torch.ones(1, 1, 1), 1) == 0.35
    assert choose_strength(classifier, inputs, torch.zeros(1, 1, 1), 1) is None


def test_conflicts_and_misses_are_different():
    rows = []
    for model, scores in zip(("a", "b", "external"), [(0.99, 0.95), (0.9, 0.7), (0., 0.2)]):
        for user, score in zip(("a", "b"), scores):
            role = "external" if model == "external" else "owner" if user == model else "peer"
            rows.append(dict(method="test", model=model, trigger=user, wsr=score, role=role))
    result = summarize(rows, 0.7)
    assert result["misses"] == 1 and result["false_pairs"] == 2
    assert result["abstain"] == 1 and result["wrong"] == 1
