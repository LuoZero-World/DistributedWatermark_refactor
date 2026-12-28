"""工作二的外部数据查询实验。复用工作一的模型训练和原有通道对齐代码。"""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from distributed_watermark.data import build_datasets
from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.checkpoint import load_model_weights
from distributed_watermark.utils.reporting import save_json, save_rows_csv
from distributed_watermark.watermark.trigger import add_trigger, image_to_pattern
from specificity.stages import (
    BACKUPS, SHADOWS, SOURCES, USERS, accuracy, data_split, embed, optimize, wsr,
)
from .fusion import recalibrate, signatures
from .ood_data import DATA
from .probes import OUTSIDERS, optimize as optimize_legacy
from .run import ROOT, aligned_average
from .transform import apply_plan, copy_seed, make_plan


def load_cohort(n, device, out):
    """保持工作一的四个用户及原始两份影子，按固定候选顺序补第三份及独立阴性副本。"""
    path = ROOT / "outputs/stages" / f"cifar{n}" / "screen32_seed2026/run.json"
    prior = json.loads(path.read_text(encoding="utf8"))
    target, users, shadows = prior["target"], prior["users"], prior["shadow"]
    source = ResNet(18, n).to(device).eval().requires_grad_(False)
    source_path = ROOT.parent / "DisrtributedWatermark/experiments" / f"CIFAR{n}" / SOURCES[n]
    load_model_weights(source, source_path)
    gen, train, cal, _, screening, test = data_split(n, 2026, device)
    candidates = list(dict.fromkeys([*shadows, *users, *SHADOWS, *USERS, *BACKUPS]))
    models, extra, triggers, guides, radii, rows = {}, {}, {}, {}, {}, []

    for name in candidates:
        guide = image_to_pattern(ROOT / "assets/guides" / name, channels=3, image_size=32).to(device)
        for radius in (16 / 255, 32 / 255):
            delta = optimize(source, guide, guide, target, gen, radius)
            response = wsr(source, screening, delta, target)
            if response >= .70:
                break
        if name in users:
            role = "user"
        elif name in shadows:
            role = "shadow"
        elif sum(r["role"] == "extra_shadow" for r in rows) == 0:
            role = "extra_shadow"
        else:
            role = "holdout"
        passed = response >= .70
        row = dict(name=name, role=role if passed else "rejected", screen=response,
                   radius=round(radius * 255), clean_acc=None, own_wsr=None)
        if passed:
            model = embed(source, train, delta, target)
            row.update(clean_acc=accuracy(model, test), own_wsr=wsr(model, test[0][:512], delta, target))
            if role == "user":
                models[name], triggers[name], guides[name], radii[name] = model, delta, guide, radius
            else:
                extra[name] = model
        elif name in [*shadows, *users]:
            raise RuntimeError(f"既有副本 {name} 未复现嵌入前的准入条件")
        rows.append(row)
        save_rows_csv(rows, out / "cohort.csv")
        print(n, row, flush=True)
        if sum(r["role"] == "extra_shadow" for r in rows) == 1 and sum(r["role"] == "holdout" for r in rows) >= 2:
            break

    pool_names = [r["name"] for r in rows if r["role"] in ("shadow", "extra_shadow")]
    assert len(models) == 4 and len(pool_names) == 3, "通过筛选的参考副本不足"
    refs = [source, *(extra[name] for name in pool_names)]
    negatives = {name: model for name, model in extra.items() if name not in pool_names}
    calibrated = {u: optimize(m, guides[u], triggers[u], target, cal, radii[u], refs)
                  for u, m in models.items()}
    # 保存本轮权重，后续更换查询方法时可以复用同一批副本。
    def cpu_state(model):
        return {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(dict(source=cpu_state(source), refs=[cpu_state(m) for m in refs[1:]],
                    models={u: cpu_state(m) for u, m in models.items()},
                    negatives={u: cpu_state(m) for u, m in negatives.items()},
                    triggers={u: v.cpu() for u, v in triggers.items()},
                    calibrated={u: v.cpu() for u, v in calibrated.items()},
                    target=target, pool_names=pool_names), out / "cohort.pt")
    return source, refs, models, negatives, triggers, calibrated, target, pool_names


def restore_cohort(n, device, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    def restore(weights):
        model = ResNet(18, n).to(device).eval().requires_grad_(False)
        model.load_state_dict(weights)
        return model
    source = restore(state["source"])
    refs = [source, *(restore(m) for m in state["refs"])]
    models = {u: restore(m) for u, m in state["models"].items()}
    negatives = {u: restore(m) for u, m in state["negatives"].items()}
    triggers = {u: v.to(device) for u, v in state["triggers"].items()}
    calibrated = {u: v.to(device) for u, v in state["calibrated"].items()}
    return source, refs, models, negatives, triggers, calibrated, state["target"], state["pool_names"]


def split_queries(n, seed, candidates, device):
    train, test = build_datasets(f"CIFAR{n}", ROOT / "data_all", download=False)
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(test), generator=rng)
    # 与工作一的训练划分分开，攻击者只使用剩余的干净训练图做对齐及 BN 重估。
    train_order = torch.randperm(len(train), generator=torch.Generator().manual_seed(2026))[6912:]
    attack = train_order[torch.randperm(len(train_order), generator=rng)[:256]]
    def tensor(ds, ids):
        return torch.as_tensor(ds.data)[ids].permute(0, 3, 1, 2).to(device, torch.float32) / 255

    clean = tensor(test, order[:1024])
    labels = torch.as_tensor(test.targets)[order[:1024]].to(device)
    id_images = tensor(test, order[1024:1024 + candidates])
    svhn = np.load(DATA / "test_images.npy", mmap_mode="r")
    ood_ids = torch.randperm(len(svhn), generator=rng)[:candidates]
    ood_images = torch.from_numpy(svhn[ood_ids.numpy()].copy()).permute(0, 3, 1, 2)
    return clean, labels, tensor(train, attack), {
        "id": (id_images, order[1024:1024 + candidates]),
        "ood": (ood_images.to(device, torch.float32) / 255, ood_ids),
    }


@torch.no_grad()
def select_natural(model, anchor, images, count):
    """优先选择本人预测与源模型不同的原图，余下按目标概率差排序。"""
    own = torch.cat([model(x).softmax(1) for x in images.split(128)])
    ref = torch.cat([anchor(x).softmax(1) for x in images.split(128)])
    # 如果本人和源模型预测相同，就取本人最希望输出的另一个类别。
    possible = own.clone()
    possible.scatter_(1, ref.argmax(1, keepdim=True), -1)
    labels = possible.argmax(1)
    row = torch.arange(len(images), device=images.device)
    hits = own.argmax(1) == labels
    gap = own[row, labels] - ref[row, labels]
    ids = (3 * hits.float() + gap).argsort(descending=True)[:count]
    return ids, labels[ids]


def optimize_batch(model, refs, images, targets, steps):
    """只更新图片。逐图惩罚最容易误触的参考模型，保持同样的像素约束。"""
    x = images.clone().requires_grad_()
    opt = torch.optim.Adam([x], lr=0.005)
    for _ in range(steps):
        opt.zero_grad()
        positive = F.cross_entropy(model(x), targets)
        negative = torch.stack([
            ref(x).softmax(1).gather(1, targets[:, None]).squeeze(1) for ref in refs
        ]).amax(0).mean()
        (positive + negative).backward()
        opt.step()
        with torch.no_grad():
            x.copy_((images + (x - images).clamp(-16 / 255, 16 / 255)).clamp(0, 1))
    result = x.detach()
    assert (result - images).abs().max() <= 16 / 255 + 1e-6
    return result


def optimize_queries(model, refs, images, targets, steps):
    # 显存有限时逐批优化，每张图片仍独立优化相同次数。
    return torch.cat([optimize_batch(model, refs, x, y, steps)
                      for x, y in zip(images.split(16), targets.split(16))])


def enroll(user, model, source, refs, domains, seed, count, steps, triggers, calibrated, target):
    """四组共用相同的候选预算；自然、优化、参考池组共享各自底图和标签。"""
    result, info = {}, []
    for name, (images, indices) in domains.items():
        ids, labels = select_natural(model, source, images, count)
        selected = images[ids]
        result[name + "_raw"] = (selected, labels)
        result[name + "_opt"] = (optimize_queries(model, [source], selected, labels, steps), labels)
        result[name + "_pool"] = (optimize_queries(model, refs, selected, labels, steps), labels)
        for j, idx in enumerate(ids.tolist()):
            info.append(dict(user=user, domain=name, order=j, dataset_index=int(indices[idx]),
                             target=int(labels[j])))
        # 保留上一轮随机标签方案，验证收益是否来自底图选择。
        rng = torch.Generator().manual_seed(int.from_bytes(seed[:8], "big"))
        offset = torch.randint(1, source.linear.out_features, (count,), generator=rng).to(images.device)
        base = images[:count]
        labels = (source(base).argmax(1) + offset) % source.linear.out_features
        result[name + "_legacy"] = (torch.cat([
            optimize_legacy(x, y, source, model, None, steps)
            for x, y in zip(base.split(16), labels.split(16))
        ]), labels)
    base = domains["id"][0][:count]
    labels = torch.full((count,), target, device=base.device, dtype=torch.long)
    result["trigger_embed"] = (add_trigger(base, triggers[user]), labels)
    result["trigger_verify"] = (add_trigger(base, calibrated[user]), labels)
    return result, info


@torch.no_grad()
def evaluate_round(n, args, seed, source, refs, models, negatives, triggers, calibrated,
                   target, root, pool_names, enroll_fn=enroll, keys=None):
    # 注册阶段需要梯度，所以仅在实际模型变换和评测时使用 no_grad。
    clean, labels, attack, domains = split_queries(n, seed, args.candidates, args.device)
    out = root / str(seed)
    queries, released, features, index_rows = {}, {}, {}, []
    for user, model in models.items():
        key = keys[user] if keys is not None else copy_seed(
            b"ood-demo", ROOT / "assets/guides" / user, user, f"{n}-{seed}")
        with torch.enable_grad():
            probes, info = enroll_fn(user, model, source, refs, domains, key, args.queries,
                                  args.steps, triggers, calibrated, target)
        queries.update({(method, user): q for method, q in probes.items()})
        index_rows.extend(info)
        # 对同一副本做交付前的等价变换，所有查询方法评测同一份合谋模型。
        released_model = ResNet(18, n).to(args.device).eval().requires_grad_(False)
        released_model.load_state_dict(model.state_dict())
        apply_plan(released_model, make_plan(released_model, key, math.log(2)))
        released[user] = {k: v.clone() for k, v in released_model.state_dict().items()}
        features[user] = signatures(released_model, attack[:64])
        print(n, seed, "registered", user, flush=True)
        if args.device == "cuda": torch.cuda.empty_cache()
    save_rows_csv(index_rows, out / "query_indices.csv")
    torch.save({k: tuple(x.cpu() for x in v) for k, v in queries.items()}, out / "queries.pt")
    save_json(dict(seed=seed, pool=pool_names, options=vars(args)), out / "run.json")
    x = torch.cat([v[0] for v in queries.values()])
    y = torch.stack([v[1] for v in queries.values()])
    model = ResNet(18, n).to(args.device).eval().requires_grad_(False)
    rows = []

    def record(name, members, bn, role):
        acc = accuracy(model, (clean, labels))
        pred = torch.cat([model(b).argmax(1) for b in x.split(128)]).reshape(len(queries), -1)
        scores = (pred == y).float().mean(1).tolist()
        for (method, user), score in zip(queries, scores):
            rows.append(dict(k=len(members), members=name, bn=bn, role=role, acc=acc,
                             usable=acc >= (.85 if n == 10 else .65), method=method,
                             user=user, member=user in members, score=score))
        save_rows_csv(rows, out / "scores.csv")

    model.load_state_dict(source.state_dict())
    record("source", (), "original", "reference")
    for i, ref in enumerate(refs[1:]):
        model.load_state_dict(ref.state_dict())
        record(pool_names[i], (), "original", "reference")
    for name, holdout in negatives.items():
        model.load_state_dict(holdout.state_dict())
        record(name, (), "original", "holdout")
    for name in OUTSIDERS[n]:
        path = ROOT.parent / "DisrtributedWatermark/experiments" / f"CIFAR{n}" / name / "ckpt_epoch_50.pth"
        load_model_weights(model, path)
        record(name, (), "original", "external")
    for k in range(1, len(models) + 1):
        for group in combinations(models, k):
            if seed == 2026:
                group = group[::-1]
            if k == 1:
                model.load_state_dict(released[group[0]])
                record("|".join(group), group, "original", "single")
            else:
                model.load_state_dict(aligned_average(model, released, group, features, True))
                record("|".join(group), group, "original", "coalition")
                recalibrate(model, attack, 128)
                record("|".join(group), group, "reset", "coalition")
        print(n, seed, "finished group size", k, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classes", type=int, choices=(10, 100))
    parser.add_argument("--seeds", type=int, nargs="+", default=[666, 2026])
    parser.add_argument("--candidates", type=int, default=512)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--tag", default="ood")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    assert 0 < args.queries <= args.candidates <= 8976 and args.steps > 0
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    root = ROOT / "outputs/lfe" / f"cifar{args.classes}" / args.tag
    if (root / "cohort.pt").exists():
        cohort = restore_cohort(args.classes, args.device, root / "cohort.pt")
        print("reuse cohort", root, flush=True)
    else:
        cohort = load_cohort(args.classes, args.device, root)
    if args.device == "cuda":
        torch.cuda.empty_cache()
    source, refs, models, negatives, triggers, calibrated, target, pool_names = cohort
    for seed in args.seeds:
        evaluate_round(args.classes, args, seed, source, refs, models, negatives,
                       triggers, calibrated, target, root, pool_names)


if __name__ == "__main__":
    main()
