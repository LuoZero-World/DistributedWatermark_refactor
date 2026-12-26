"""从项目根目录运行 python -m lfe.run。"""

import argparse
import math
import os
import random
from itertools import combinations
from pathlib import Path

import torch
import yaml

from distributed_watermark.data import build_datasets
from distributed_watermark.experiments.collusion import average_state_dicts, mix_basic_blocks
from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.checkpoint import load_state_dict_file
from distributed_watermark.utils.reporting import save_json, save_rows_csv
from distributed_watermark.watermark.trigger import add_trigger, load_trigger

from .fusion import match, recalibrate, signatures
from .metrics import score, summarize
from .transform import apply_plan, copy_seed, make_plan


ROOT = Path(__file__).resolve().parents[2]
MODES = ("plain", "perm", "scale", "both_D", "both_I")
ATTACKS = ("average", "aligned", "block")


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("cifar10.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=ATTACKS)
    parser.add_argument("--sizes", nargs="+", type=int, help="默认 2 到全部副本数")
    parser.add_argument("--trials", type=int, default=2, help="每种人数最多抽多少组，0 为穷举")
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--alpha", type=float, default=math.log(2))
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--screen-tau", type=float, default=0, help="0 表示不做粗筛")
    parser.add_argument("--clean", type=int, default=1024)
    parser.add_argument("--verify", type=int, default=256)
    parser.add_argument("--calibrate", type=int, default=256)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not (0 <= args.screen_tau <= 1 and 0 < args.tau <= 1 and 0 <= args.alpha < math.inf):
        parser.error("请检查粗筛阈值、检出阈值和缩放幅度")
    if not (0 < args.clean <= 10000 and 0 < args.verify <= 9990 and args.trials >= 0):
        parser.error("样本数或组合数超出范围")
    if not (0 < args.batch <= args.calibrate <= 50000 and args.calibrate % args.batch == 0):
        parser.error("BN 校准数应为 batch 的正整数倍，且不超过训练集大小")
    return args


def coalitions(users, args):
    rng = random.Random(args.seed)
    for k in args.sizes or range(2, len(users) + 1):
        if not 2 <= k <= len(users):
            raise ValueError(f"无法从 {len(users)} 个副本选出 {k} 名合谋者")
        count = math.comb(len(users), k)
        if not args.trials or args.trials >= count:
            yield from combinations(users, k)
        else:
            chosen = set()
            while len(chosen) < args.trials:
                group = tuple(sorted(rng.sample(users, k)))
                if group not in chosen:
                    chosen.add(group)
                    yield group


def samples(dataset, args):
    train, test = build_datasets(dataset, ROOT / "data_all", download=False)
    rng = torch.Generator().manual_seed(args.seed)

    def images(ds, indices):
        x = torch.as_tensor(ds.data)[indices].permute(0, 3, 1, 2)
        return x.to(args.device, torch.float32) / 255

    # 粗筛和复核不重叠。对齐和 BN 校准只用训练集，不看测试集标签。
    order = torch.randperm(len(test), generator=rng)
    clean = order[:args.clean]
    labels = torch.tensor(test.targets)[clean].to(args.device)
    train_ids = torch.randperm(len(train), generator=rng)[:args.calibrate]
    return images(test, clean), labels, images(test, order[:10 + args.verify]), images(train, train_ids)


def evaluate(model, data, triggers, batch):
    clean, labels, probes, _ = data

    def logits(x):
        return torch.cat([model(part) for part in x.split(batch)])

    outputs = [logits(clean)]
    acc = (outputs[0].argmax(1) == labels).sum().item() / len(labels)
    screen, wsr = {}, {}
    for user, (pattern, target) in triggers.items():
        output = logits(add_trigger(probes, pattern))
        hits = output.argmax(1) == target
        screen[user] = hits[:10].sum().item() / 10
        wsr[user] = hits[10:].sum().item() / (len(probes) - 10)
        outputs.append(output)
    return acc, wsr, screen, torch.cat(outputs)


def aligned_average(model, states, members, features, scale_conv):
    ref = members[0]
    aligned = [states[ref]]
    for user in members[1:]:
        model.load_state_dict(states[user])
        apply_plan(model, match(features[ref], features[user]), scale_conv)
        aligned.append({k: v.clone() for k, v in model.state_dict().items()})
    return average_state_dicts(aligned)


def load_copies(config, classes, device):
    root = ROOT / config["root"]
    original, triggers, seeds = {}, {}, {}
    # 公开演示值仅为了让实验能复跑。真正分发时应由分发方单独保管随机密钥。
    key = os.environ.get("LFE_KEY", "public-demo-only").encode()
    for user, path, trigger, guide, target in config["copies"]:
        if user in original or not 0 <= target < classes:
            raise ValueError(f"副本编号重复或目标类别错误：{user}")
        original[user] = load_state_dict_file(root / path)
        pattern = load_trigger(root / trigger, channels=3, image_size=32)
        triggers[user] = (pattern.to(device), target)
        seeds[user] = copy_seed(key, ROOT / guide, user, config["version"])

    if len(original) < 2 or not 0 < config["min_acc"] <= 1:
        raise ValueError("至少需要两份副本，可用准确率下限应在 (0,1] 内")
    return original, triggers, seeds


def merged_models(model, states, members, features, mode, attacks):
    selected = [states[u] for u in members]
    if "average" in attacks:
        yield "average", average_state_dicts(selected)
    if "aligned" in attacks:
        yield "aligned", aligned_average(model, states, members, features, mode != "both_I")
    if "block" in attacks and len(members) <= 8:
        yield "block", mix_basic_blocks(selected)


@torch.no_grad()
def run(args):
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    classes = {"CIFAR10": 10, "CIFAR100": 100}[dataset]
    out = args.out or ROOT / "outputs" / "lfe" / dataset.lower()
    original, triggers, seeds = load_copies(config, classes, args.device)
    groups = list(coalitions(list(original), args))
    if set(args.attacks) == {"block"} and any(len(group) > 8 for group in groups):
        raise ValueError("ResNet-18 只有 8 个残差块，拼接最多支持 8 人")
    data = samples(dataset, args)
    calibration = data[-1]
    model = ResNet(18, classes).to(args.device).eval()
    save_json(dict(config=config, options=vars(args), groups=groups,
                   demo_key="LFE_KEY" not in os.environ, torch=str(torch.__version__)), out / "run.json")
    checks, trials, baseline = [], [], {}
    for mode in dict.fromkeys(("plain", *args.modes)):
        print(f"{dataset} {mode}", flush=True)
        states, features = {}, {}
        scale_conv = mode != "both_I"
        for user, weights in original.items():
            model.load_state_dict(weights)
            if mode != "plain":
                alpha = 0 if mode == "perm" else args.alpha
                plan = make_plan(model, seeds[user], alpha, permute=mode != "scale")
                apply_plan(model, plan, scale_conv)
            acc, wsr, _, logits = evaluate(model, data, {user: triggers[user]}, args.batch)
            if mode == "plain":
                baseline[user] = logits
            ref = baseline[user]
            error = (logits - ref).abs().max().item()
            flips = (logits.argmax(1) != ref.argmax(1)).sum().item()
            checks.append(dict(mode=mode, user=user, acc=acc, wsr=wsr[user],
                               max_logit_error=error, changed_predictions=flips))
            save_rows_csv(checks, out / "copies.csv")
            if not torch.allclose(logits, ref, atol=1e-3, rtol=1e-5):
                raise RuntimeError(f"{mode} {user} 等价性检查失败，最大误差 {error}")
            if mode in args.modes:
                states[user] = {k: v.clone() for k, v in model.state_dict().items()}
                if "aligned" in args.attacks:
                    features[user] = signatures(model, calibration[:min(64, args.batch)])

        if mode not in args.modes:
            continue
        for members in groups:
            print(" + ".join(members), flush=True)
            for attack, merged in merged_models(model, states, members, features, mode, args.attacks):
                model.load_state_dict(merged)
                for bn in ("original", "recalibrated"):
                    if bn == "recalibrated":
                        recalibrate(model, calibration, args.batch)
                    acc, wsr, screen, _ = evaluate(model, data, triggers, args.batch)
                    metrics = score(acc, wsr, members, config["min_acc"], args.tau, screen, args.screen_tau)
                    trials.append(dict(mode=mode, attack=attack, bn=bn, k=len(members),
                                       members="|".join(members), **metrics,
                                       **{f"wsr_{u}": v for u, v in wsr.items()},
                                       **{f"screen_{u}": v for u, v in screen.items()}))
            save_rows_csv(trials, out / "trials.csv")
            save_rows_csv(summarize(trials), out / "summary.csv")
    print(f"完成 {len(trials)} 次评估，结果保存在 {out}")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(options())
