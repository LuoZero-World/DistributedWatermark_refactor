"""补充消融：同源参考池概率抑制失效时，直接约束预测类别的分类间隔。"""

import argparse

import torch

from .ood_queries import ROOT, evaluate_round, restore_cohort


def margins(logits):
    """每个类别的 logit 减去最强竞争类别的 logit。"""
    values, ids = logits.topk(2, dim=1)
    others = values[:, :1].expand_as(logits).clone()
    others.scatter_(1, ids[:, :1], values[:, 1:2])
    return logits - others


def gap_loss(own, worst, gamma=0.2):
    return (gamma - own).relu() + (gamma + worst).relu()


@torch.no_grad()
def response_margins(model, refs, images):
    own, worst = [], []
    for batch in images.split(128):
        own.append(margins(model(batch)))
        worst.append(torch.stack([margins(ref(batch)) for ref in refs]).amax(0))
    return torch.cat(own), torch.cat(worst)


def margin_batch(model, refs, base, labels, steps):
    x = base.clone().requires_grad_()
    optimizer = torch.optim.Adam([x], lr=0.005)
    for _ in range(steps):
        optimizer.zero_grad()
        own = margins(model(x)).gather(1, labels[:, None]).squeeze(1)
        worst = torch.stack([
            margins(ref(x)).gather(1, labels[:, None]).squeeze(1) for ref in refs
        ]).amax(0)
        gap_loss(own, worst).mean().backward()
        optimizer.step()
        with torch.no_grad():
            x.copy_((base + (x - base).clamp(-16 / 255, 16 / 255)).clamp(0, 1))
    return x.detach()


def rank_gap(own, worst):
    # 优先满足两侧分类要求，代价相同时倾向于更大的本人/参考间隔差。
    return gap_loss(own, worst) - 0.001 * (own - worst)


def enroll_margin(user, model, source, refs, domains, seed, count, steps,
                  triggers, calibrated, target):
    result, info = {}, []
    for name, (images, indices) in domains.items():
        own, worst = response_margins(model, refs, images)
        loss, labels = rank_gap(own, worst).min(1)
        candidates = loss.argsort()[:min(len(images), 2 * count)]
        bases, labels = images[candidates], labels[candidates]
        # 先在自然图片中挑选池内最难误触的64张，作为新增的筛选基线。
        result[name + "_poolraw"] = (bases[:count], labels[:count])
        optimized = torch.cat([
            margin_batch(model, refs, x, y, steps)
            for x, y in zip(bases.split(16), labels.split(16))
        ])
        own, worst = response_margins(model, refs, optimized)
        row = torch.arange(len(labels), device=labels.device)
        pos, neg = own[row, labels], worst[row, labels]
        chosen = rank_gap(pos, neg).argsort()[:count]
        result[name + "_margin"] = (optimized[chosen], labels[chosen])
        # 如实保存注册阶段池内分离是否成功；不能用这些分数代替独立用户结果。
        for j, idx in enumerate(chosen.tolist()):
            info.append(dict(user=user, domain=name, order=j,
                             dataset_index=int(indices[candidates[idx]]), target=int(labels[idx]),
                             own_margin=float(pos[idx]), reference_margin=float(neg[idx]),
                             separated=bool(pos[idx] > 0 and neg[idx] < 0)))
    return result, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classes", type=int, choices=(10, 100))
    parser.add_argument("--seeds", type=int, nargs="+", default=[666, 2026])
    parser.add_argument("--candidates", type=int, default=512)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    parent = ROOT / "outputs/lfe" / f"cifar{args.classes}"
    cohort = restore_cohort(args.classes, args.device, parent / "ood/cohort.pt")
    source, refs, models, negatives, triggers, calibrated, target, pool_names = cohort
    for seed in args.seeds:
        evaluate_round(args.classes, args, seed, source, refs, models, negatives,
                       triggers, calibrated, target, parent / "ood_margin", pool_names,
                       enroll_fn=enroll_margin)
