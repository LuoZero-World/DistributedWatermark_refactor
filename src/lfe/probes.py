"""注册时只优化私有查询图。交付权重不变，检查可疑模型时只读取分类标签。"""

import argparse
import math
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.checkpoint import load_state_dict_file
from distributed_watermark.utils.reporting import save_rows_csv, save_json
from distributed_watermark.watermark.trigger import add_trigger
from .fusion import match, recalibrate, signatures
from .run import ROOT, aligned_average, load_copies, samples
from .transform import apply_plan, make_plan


REFERENCE = {
    10: "CIFAR10_4_29/train_benign_CIFAR10_Blended_2025-04-29_13h25m/ckpt_epoch_80.pth",
    100: "CIFAR100_5_28/train/ckpt_epoch_80.pth",
}

# 这些旧实验的副本不在本次注册表中，用来检查“必选第一名”会不会诬指用户。
OUTSIDERS = {
    10: ["CIFAR10_9_10/train1", "CIFAR10_9_10/train2", "CIFAR10_9_10-t5/train"],
    100: ["CIFAR100_5_29/train1", "CIFAR100_5_29/train2", "CIFAR100_9_9-t5/train"],
}


def proxy_model(anchor, copy, images, fraction, align=True):
    """把副本对齐到参考模型，用插值模拟合谋者只贡献了一部分参数。"""
    aligned = ResNet(18, anchor.linear.out_features).to(images.device).eval()
    aligned.load_state_dict(copy.state_dict())
    if align:
        apply_plan(aligned, match(signatures(anchor, images), signatures(copy, images)))
    base = anchor.state_dict()
    for name, value in aligned.state_dict().items():
        if value.is_floating_point():
            value.copy_(torch.lerp(base[name], value, fraction))
    return aligned.requires_grad_(False)


def optimize(images, expected, anchor, copy, proxy, steps):
    # 同一张图，要求本人和模拟融合模型给出指定标签，参考模型保持原预测。
    initial = anchor(images).argmax(1)
    x = images.clone().requires_grad_()
    optimizer = torch.optim.Adam([x], lr=0.005)
    for _ in range(steps):
        optimizer.zero_grad()
        keep = F.cross_entropy(anchor(x), initial)
        positive = F.cross_entropy(copy(x), expected)
        if proxy is not None:
            positive = 0.25 * positive + 0.75 * F.cross_entropy(proxy(x), expected)
        (keep + positive).backward()
        optimizer.step()
        with torch.no_grad():
            x.copy_(images + (x - images).clamp(-16 / 255, 16 / 255))
            x.clamp_(0, 1)
    return x.detach()


def enroll(anchor, copy, images, calibration, seed, trigger, args):
    """注册不使用其他用户模型、合谋成员或测试结果。"""
    n = anchor.linear.out_features
    rng = torch.Generator().manual_seed(int.from_bytes(seed[:8], "big"))
    offset = torch.randint(1, n, (len(images),), generator=rng).to(images.device)
    expected = (anchor(images).argmax(1) + offset) % n
    pattern, target = trigger
    proxy = proxy_model(anchor, copy, calibration, args.fraction)
    result = {
        "original": (add_trigger(images, pattern), torch.full_like(expected, target)),
        "copy": (optimize(images, expected, anchor, copy, None, args.steps), expected),
        "proxy": (optimize(images, expected, anchor, copy, proxy, args.steps), expected),
    }
    if args.ablation:
        raw = proxy_model(anchor, copy, calibration, args.fraction, align=False)
        result["raw"] = (optimize(images, expected, anchor, copy, raw, args.steps), expected)
    return result


@torch.no_grad()
def measure(model, probes, clean, labels, batch):
    def predict(images):
        return torch.cat([model(x).argmax(1) for x in images.split(batch)])

    acc = (predict(clean) == labels).float().mean().item()
    return acc, {name: (predict(x) == y).float().mean().item() for name, (x, y) in probes.items()}


def run(args):
    config = yaml.safe_load(Path(__file__).with_name(args.dataset + ".yaml").read_text(encoding="utf8"))
    n = int(args.dataset[5:])
    out = ROOT / "outputs/lfe" / args.dataset / args.tag
    states, triggers, seeds = load_copies(config, n, args.device)
    # 留出私有查询底图，和主任务评估、攻击者对齐、注册对齐分别取不同的样本。
    clean, labels, _, train = samples(config["dataset"], args)
    images = clean[-args.queries:]
    clean, labels = clean[:-args.queries], labels[:-args.queries]
    anchor = ResNet(18, n).to(args.device).eval().requires_grad_(False)
    anchor.load_state_dict(load_state_dict_file(ROOT / config["root"] / REFERENCE[n]))
    model = ResNet(18, n).to(args.device).eval().requires_grad_(False)
    queries, features, released = {}, {}, {}
    for user, weights in states.items():
        print("register", user, flush=True)
        model.load_state_dict(weights)
        probes = enroll(anchor, model, images, train[256:320], seeds[user], triggers[user], args)
        queries.update({(name, user): pair for name, pair in probes.items()})
        apply_plan(model, make_plan(model, seeds[user], math.log(2)))
        features[user] = signatures(model, train[:64])
        released[user] = {k: v.clone() for k, v in model.state_dict().items()}

    rows = []
    def record(k, name, bn):
        acc, scores = measure(model, queries, clean, labels, args.batch)
        for (method, user), value in scores.items():
            rows.append(dict(k=k, members=name, bn=bn, acc=acc,
                             usable=acc >= config["min_acc"], method=method,
                             user=user, member=user in name.split("|"), score=value))

    save_json(dict(options=vars(args), reference=REFERENCE[n], config=config), out / "run.json")
    if args.ablation:
        for folder in OUTSIDERS[n]:
            path = ROOT / config["root"] / folder / "ckpt_epoch_50.pth"
            model.load_state_dict(load_state_dict_file(path))
            record(0, folder, "original")
    for k in range(len(states) + 1):
        for group in combinations(states, k):
            if args.reverse:
                group = group[::-1]
            if k == 0:
                model.load_state_dict(anchor.state_dict())
            elif k == 1:
                model.load_state_dict(released[group[0]])
            else:
                model.load_state_dict(aligned_average(model, released, group, features, True))
            for bn in (["original", "reset"] if k >= 2 else ["original"]):
                if bn == "reset":
                    recalibrate(model, train[:256], 128)
                record(k, "|".join(group), bn)
        save_rows_csv(rows, out / "scores.csv")
        print("finished k =", k, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["cifar10", "cifar100"])
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--fraction", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--tag", default="probes")
    parser.set_defaults(calibrate=320, batch=128, verify=256,
                        device="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 0 < args.queries <= 8976 or not 0 < args.fraction < 1 or args.steps < 1:
        parser.error("检查查询数、插值权重和优化步数")
    args.clean = 1024 + args.queries
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)
