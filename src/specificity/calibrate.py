"""模型嵌入完成后，只微调验证用的共享扰动，不改变交付权重。"""

import torch
import torch.nn.functional as F

from distributed_watermark.watermark.trigger import add_trigger


def margin(logits, target):
    """目标类领先最强竞争类别多少分。正数表示目标类胜出。"""
    other = torch.cat((logits[:, :target], logits[:, target + 1:]), dim=1)
    return logits[:, target] - other.amax(dim=1)


def refine(owner, negatives, pattern, target, batches, method, gap=4., radius=32/255):
    """每张图都用最容易误触的参考模型施加约束。所有模型须已冻结并处于 eval 模式。"""
    if method not in ("prob", "margin", "pool", "pool_prob"):
        raise ValueError(method)
    refs = negatives if method in ("pool", "pool_prob") else negatives[:1]
    delta = pattern.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([delta], lr=0.01)
    for x in batches:
        q = add_trigger(x, delta)
        own = owner(q)
        if method in ("prob", "pool_prob"):
            # 论文概率项的嵌入后对照，保留相同的扰动预算和底图。
            labels = torch.full((len(x),), target, device=x.device, dtype=torch.long)
            probs = torch.stack([ref(q).softmax(1)[:, target] for ref in refs])
            loss = F.cross_entropy(own, labels) + probs.amax(0).mean()
        else:
            worst = torch.stack([margin(ref(q), target) for ref in refs]).amax(0)
            loss = (F.relu(gap - margin(own, target)) + F.relu(gap + worst)).mean()
        loss = loss + 10 * F.mse_loss(delta, pattern)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            # 允许有符号扰动，实际送入模型的图仍截断到 [0, 1]。
            delta.copy_(pattern + (delta - pattern).clamp(-radius, radius))
            delta.clamp_(-1, 1)
    return delta.detach()
