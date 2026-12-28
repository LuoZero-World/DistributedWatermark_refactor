"""复用工作一验证触发器，在交付前进行合谋感知微调。"""

import argparse
import csv
import math
import random
from copy import deepcopy
from itertools import combinations
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call

from distributed_watermark.data import build_datasets
from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.reporting import save_json, save_rows_csv
from distributed_watermark.watermark.trigger import add_trigger, image_to_pattern
from specificity.stages import data_split, optimize, accuracy
from .fusion import match, recalibrate, signatures
from .ood_queries import restore_cohort
from .run import ROOT, aligned_average
from .transform import apply_plan, copy_seed, make_plan

METHODS = ("baseline", "solo", "merge", "merge_specific")
MIN_ACC = {10: .85, 100: .65}


def tensors(dataset, ids, device):
    x = torch.as_tensor(dataset.data)[ids].permute(0, 3, 1, 2).to(device, torch.float32) / 255
    y = torch.as_tensor(dataset.targets)[ids].to(device)
    return x, y


def training_data(n, device, steps):
    train, _ = build_datasets(f"CIFAR{n}", ROOT / "data_all", download=False)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(2026))
    # 前 6912 张已用于工作一。增强训练、模拟对齐、实际攻击各用独立子集。
    amount = 32 * steps
    x, y = tensors(train, order[6912:6912 + amount], device)
    alignment, _ = tensors(train, order[6912 + amount:6912 + amount + 64], device)
    return x, y, alignment


@lru_cache(maxsize=2)
def test_data(n, seed, device, steps):
    train, test = build_datasets(f"CIFAR{n}", ROOT / "data_all", download=False)
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(test), generator=rng)
    clean = tensors(test, order[:1024], device)
    queries, _ = tensors(test, order[1024:1280], device)
    remain = torch.randperm(len(train), generator=torch.Generator().manual_seed(2026))[6912 + 32 * steps + 64:]
    attack, _ = tensors(train, remain[torch.randperm(len(remain), generator=rng)[:256]], device)
    return clean, queries, attack


def shadow_triggers(n, source, refs, names, target, device):
    """重新构造内部影子副本的验证触发器，作为增强训练中的无辜用户样本。"""
    gen, _, cal, _, _, _ = data_split(n, 2026, device)
    path = ROOT / "outputs/lfe" / f"cifar{n}" / "ood/cohort.csv"
    radii = {r["name"]: int(r["radius"]) / 255 for r in csv.DictReader(path.open(encoding="utf-8-sig"))}
    result = []
    for i, name in enumerate(names):
        guide = image_to_pattern(ROOT / "assets/guides" / name, channels=3, image_size=32).to(device)
        delta = optimize(source, guide, guide, target, gen, radii[name])
        others = [r for j, r in enumerate(refs) if j != i + 1]
        result.append(optimize(refs[i + 1], guide, delta, target, cal, radii[name], others))
    return result


def target_margin(logits, target):
    # 正值代表目标类排第一，负值代表有其他类更强。
    other = logits.clone()
    other[:, target] = -torch.inf
    return logits[:, target] - other.amax(1)


def fingerprint_loss(logits, count, target, negative, gamma=.5):
    margin = target_margin(logits, target)
    positive = (gamma - margin[:count]).relu().mean()
    if negative:
        return positive + (gamma + margin[count:]).relu().mean()
    return positive


@torch.no_grad()
def background_states(user, refs, alignment):
    """公开分发前，用户与影子模型本来同源；另外模拟攻击者的通道匹配。"""
    anchor = signatures(user, alignment)
    native, aligned = [], []
    for ref in refs:
        native.append({k: v.detach() for k, v in ref.state_dict().items()})
        copy = deepcopy(ref)
        apply_plan(copy, match(anchor, signatures(copy, alignment)))
        aligned.append({k: v.detach() for k, v in copy.state_dict().items()})
    return native, aligned


def virtual_forward(model, backgrounds, alpha, clean, inputs, reset):
    """融合权重保留对当前用户参数的梯度，影子模型始终冻结。"""
    def background(name):
        return sum(state[name] for state in backgrounds) / len(backgrounds)

    params = {k: alpha * p + (1 - alpha) * background(k) for k, p in model.named_parameters()}
    buffers = {k: (alpha * b + (1 - alpha) * background(k) if b.is_floating_point() else b.clone())
               for k, b in model.named_buffers()}
    if reset:
        # 只重估虚拟副本的 BN 统计量，不改用户副本，更不对统计量反传梯度。
        layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        momenta = [m.momentum for m in layers]
        for m in layers:
            m.train()
            m.momentum = 1.
        try:
            with torch.no_grad():
                functional_call(model, (params, buffers), (clean,))
        finally:
            for m, momentum in zip(layers, momenta):
                m.eval()
                m.momentum = momentum
    return functional_call(model, (params, buffers), (inputs,))


def enhance(initial, refs, delta, shadow_patterns, data, target, method, steps, lr, strength, tail=False):
    """同一套验证触发器，额外训练只改变当前用户参数。"""
    x, y, alignment = data
    model = deepcopy(initial).eval().requires_grad_(True)
    if tail:
        # 后段微调可减少合法副本的特征漂移。
        model.requires_grad_(False)
        model.layer4.requires_grad_(True)
        model.linear.requires_grad_(True)
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=lr, momentum=.9)
    native, aligned = background_states(initial, refs, alignment)
    rng = random.Random(918)
    losses = []
    for step in range(steps):
        clean, labels = x[32 * step:32 * (step + 1)], y[32 * step:32 * (step + 1)]
        own = add_trigger(clean[:16], delta)
        # 从其他影子模型中选择一个无辜用户，训练当前及虚拟合谋模型拒绝其凭证。
        innocent = rng.randrange(len(shadow_patterns))
        use_negative = method in ("merge_specific", "solo_specific")
        images = torch.cat([own, add_trigger(clean[16:], shadow_patterns[innocent])]) if use_negative else own
        optimizer.zero_grad()
        loss = F.cross_entropy(model(clean), labels) + .5 * fingerprint_loss(
            model(images), len(own), target, use_negative)
        loss.backward()
        merge_loss = 0.
        # 匹配对照也抽取同一序列，使影子负样本及训练批次完全一致。
        partners = [i for i in range(len(refs)) if i != innocent + 1]
        count = rng.choice((1, 2))
        chosen = rng.sample(partners, count)
        alpha = rng.choice((.25, 1/3, .5))
        if method not in ("solo", "solo_specific"):
            states = aligned if step % 2 == 0 else native
            output = virtual_forward(model, [states[i] for i in chosen], alpha, clean, images, step % 4 < 2)
            penalty = fingerprint_loss(output, len(own), target, use_negative)
            (strength * penalty).backward()
            merge_loss = penalty.item()
        optimizer.step()
        losses.append(dict(step=step + 1, loss=loss.item(), virtual=merge_loss))
    return model.eval().requires_grad_(False), losses


@torch.no_grad()
def evaluate(n, method, models, negatives, triggers, target, seed, steps, device, out):
    """攻击者重新对齐真实用户的交付副本，注册阶段没有读取其配对或融合结果。"""
    clean, queries, attack = test_data(n, seed, device, steps)
    released, features = {}, {}
    model = ResNet(18, n).to(device).eval().requires_grad_(False)
    users = list(models)
    for user, copy in models.items():
        model.load_state_dict(copy.state_dict())
        key = copy_seed(b"merge-aware-demo", ROOT / "assets/guides" / user, user, str(seed))
        apply_plan(model, make_plan(model, key, math.log(2)))
        released[user] = {k: v.clone() for k, v in model.state_dict().items()}
        features[user] = signatures(model, attack[:64])

    query_batch = torch.cat([add_trigger(queries, triggers[u]) for u in users])
    rows = []

    def record(group, role, bn):
        acc = accuracy(model, clean)
        pred = torch.cat([model(q).argmax(1) for q in query_batch.split(128)]).reshape(len(users), -1)
        scores = (pred == target).float().mean(1).tolist()
        for user, score in zip(users, scores):
            rows.append(dict(method=method, role=role, k=len(group), members="|".join(group),
                             bn=bn, acc=acc, usable=acc >= MIN_ACC[n], user=user,
                             member=user in group if role != "holdout" else False, score=score))

    for name, copy in negatives.items():
        model.load_state_dict(copy.state_dict())
        record((name,), "holdout", "original")
    for k in range(1, len(users) + 1):
        for group in combinations(users, k):
            if seed == 2026:
                group = group[::-1]
            if k == 1:
                model.load_state_dict(released[group[0]])
                record(group, "single", "original")
            else:
                model.load_state_dict(aligned_average(model, released, group, features, True))
                record(group, "coalition", "original")
                recalibrate(model, attack, 128)
                record(group, "coalition", "reset")
    save_rows_csv(rows, out / str(seed) / f"{method}.csv")
    print(n, method, seed, "evaluated", len(rows), flush=True)


def main(args):
    n, device = args.classes, args.device
    root = ROOT / "outputs/lfe" / f"cifar{n}"
    out = root / args.tag
    source, refs, users, negatives, _, calibrated, target, pool_names = restore_cohort(
        n, device, root / "ood/cohort.pt")
    out.mkdir(parents=True, exist_ok=True)
    save_json(vars(args), out / "run.json")
    data = training_data(n, device, args.steps)
    # 同一个固定参考池用于全部用户。真实用户副本不参与彼此的增强训练。
    patterns_path = out / "shadow_patterns.pt"
    if patterns_path.exists():
        patterns = [p.to(device) for p in torch.load(patterns_path, weights_only=True)]
    else:
        patterns = shadow_triggers(n, source, refs, pool_names, target, device)
        torch.save([p.cpu() for p in patterns], patterns_path)
    for method in args.methods:
        enhanced = {}
        for user, initial in users.items():
            path = out / method / f"{user}.pt"
            if method == "baseline":
                enhanced[user] = initial
            elif path.exists():
                m = deepcopy(initial)
                m.load_state_dict(torch.load(path, weights_only=True))
                enhanced[user] = m
            else:
                m, losses = enhance(initial, refs, calibrated[user], patterns, data, target,
                                    method, args.steps, args.lr, args.strength)
                enhanced[user] = m
                save_rows_csv(losses, path.with_suffix(".csv"))
                torch.save({k: v.cpu() for k, v in m.state_dict().items()}, path)
                print(n, method, user, "trained", losses[-1], flush=True)
        for seed in args.seeds:
            evaluate(n, method, enhanced, negatives, calibrated, target, seed, args.steps, device, out)
        del enhanced
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classes", type=int, choices=(10, 100))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--strength", type=float, default=1.)
    parser.add_argument("--seeds", nargs="+", type=int, default=[666, 2026])
    parser.add_argument("--tag", default="merge_aware")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    main(args)
