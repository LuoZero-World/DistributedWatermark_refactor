"""只改 CIFAR ResNet-18 的参数，不改变网络结构。"""

import hashlib
import hmac
import math
from typing import NamedTuple

import torch


class Channels(NamedTuple):
    order: torch.Tensor
    scale: torch.Tensor


def _derive(key, *fields):
    # 每段前加 4 字节长度，防止不同的字段组合拼出同一串字节。
    data = bytearray()
    for field in fields:
        value = field if isinstance(field, bytes) else str(field).encode("utf-8")
        data.extend(len(value).to_bytes(4, "big"))
        data.extend(value)
    return hmac.digest(key, data, "sha256")


def copy_seed(key, guide, copy_id, version):
    digest = hashlib.sha256(guide.read_bytes()).digest()
    return _derive(key, "LFE-v1", digest, copy_id, version)


def channels(seed, group, count, alpha, permute=True):
    indices = range(count)
    order = list(indices)
    if permute:
        order.sort(key=lambda i: _derive(seed, group, count, "perm", i + 1))
    scale = []
    for i in indices:
        raw = _derive(seed, group, count, "scale", i + 1)
        q = int.from_bytes(raw[:4], "big") / 2**32
        scale.append(math.exp((2 * q - 1) * alpha))
    return Channels(torch.tensor(order), torch.tensor(scale, dtype=torch.float64))


def connections(model):
    """按前向顺序列出卷积、BN、输入组和输出组。相加两侧必须用相同的组。"""
    current = "stage1"
    yield model.conv1, model.bn1, "rgb", current
    for stage in range(1, 5):
        for index, block in enumerate(getattr(model, f"layer{stage}")):
            hidden = f"layer{stage}.{index}.hidden"
            output = f"stage{stage}"
            yield block.conv1, block.bn1, current, hidden
            yield block.conv2, block.bn2, hidden, output
            if len(block.shortcut):
                yield block.shortcut[0], block.shortcut[1], current, output
            else:
                assert current == output
            current = output


def make_plan(model, seed, alpha, permute=True):
    sizes = {out: bn.num_features for _, bn, _, out in connections(model)}
    return {name: channels(seed, name, n, alpha, permute) for name, n in sizes.items()}


@torch.no_grad()
def apply_plan(model, plan, scale_conv=True):
    """原地修改一份副本。scale_conv=True 对应 A=D，False 对应 A=I。"""
    weight = model.conv1.weight
    groups = {name: Channels(p.to(weight.device), d.to(weight)) for name, (p, d) in plan.items()}
    groups["rgb"] = Channels(torch.arange(3, device=weight.device), weight.new_ones(3))
    for conv, bn, src, dst in connections(model):
        pin, din = groups[src]
        p, d = groups[dst]
        a = d if scale_conv else torch.ones_like(d)
        # 上一层放大了几倍，这一层就先除以几倍。卷积核的空间位置不变。
        w = conv.weight.index_select(0, p).index_select(1, pin)
        conv.weight.copy_(w * (a[:, None] / din)[:, :, None, None])
        if conv.bias is not None:
            conv.bias.copy_(conv.bias[p] * a)

        # BN 分母里还有 eps，方差缩放后要补偿这部分差异。
        var = bn.running_var[p]
        new_var = var * a.square()
        correction = ((new_var + bn.eps) / (var + bn.eps)).sqrt() / a
        bn.weight.copy_(bn.weight[p] * d * correction)
        bn.bias.copy_(bn.bias[p] * d)
        bn.running_mean.copy_(bn.running_mean[p] * a)
        bn.running_var.copy_(new_var)

    p, d = groups["stage4"]
    model.linear.weight.copy_(model.linear.weight[:, p] / d)
