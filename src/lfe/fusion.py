"""对齐只看交付副本和一批干净图，不读引导图、密钥或变换记录。"""

from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from .transform import Channels, connections


@torch.no_grad()
def signatures(model, images):
    """同一批图片上，同一通道的响应即使被放大，方向也不会变。"""
    responses = defaultdict(list)

    def capture(group):
        def hook(module, inputs, output):
            # 保留少量空间位置并立即复制，避免后续残差加法原地改掉 BN 输出。
            step = output.shape[-1] // 4
            sampled = output[:, :, ::step, ::step].transpose(0, 1).flatten(1).clone()
            responses[group].append(sampled)
        return hook

    handles = [bn.register_forward_hook(capture(out)) for _, bn, _, out in connections(model)]
    try:
        model.eval()(images)
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.cat(parts, dim=1) for name, parts in responses.items()}


def match(reference, candidate):
    from scipy.optimize import linear_sum_assignment

    plan = {}
    for name, x in reference.items():
        y = candidate[name]
        # 一对一分配，避免两个参考通道都选中同一个通道。
        similarity = F.normalize(x) @ F.normalize(y).T
        _, columns = linear_sum_assignment(-similarity.cpu().numpy())
        order = torch.as_tensor(columns, device=y.device)
        # 近乎静默的通道可能让估计值爆炸，限制补偿幅度。
        scale = (x.norm(dim=1) + 1e-8) / (y.norm(dim=1)[order] + 1e-8)
        plan[name] = Channels(order, scale.clamp(0.125, 8))
    return plan


@torch.no_grad()
def recalibrate(model, images, batch_size):
    """丢弃混合得到的 BN 统计量，用训练集图片重新估计，不更新权重。"""
    layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    momenta = [bn.momentum for bn in layers]
    for bn in layers:
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    try:
        for batch in images.split(batch_size):
            model(batch)
    finally:
        for bn, momentum in zip(layers, momenta):
            bn.momentum = momentum
        model.eval()
