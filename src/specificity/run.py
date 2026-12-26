"""从项目根目录运行 python -m specificity.run cifar10。"""

import argparse
from statistics import mean

import torch
import yaml

from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.checkpoint import load_state_dict_file
from distributed_watermark.utils.reporting import save_json, save_rows_csv
from distributed_watermark.watermark.trigger import add_trigger
from lfe.probes import REFERENCE, OUTSIDERS
from lfe.run import ROOT, load_copies, samples
from .calibrate import refine


@torch.no_grad()
def wsr(model, x, delta, target):
    hits = [model(add_trigger(b, delta)).argmax(1).eq(target) for b in x.split(128)]
    return torch.cat(hits).float().mean().item()


def choose_strength(owner, validation, pattern, target):
    # 同一用户先在独立校准图上试强度。逐档检查，不假设 WSR 严格单调。
    for i in range(2, 21):
        scale = i / 20
        if wsr(owner, validation, pattern * scale, target) >= 0.95:
            return scale
    return None


def summarize(rows, threshold):
    own = [r["wsr"] for r in rows if r["role"] == "owner"]
    cross = [r for r in rows if r["role"] == "peer"]
    outside = [r["wsr"] for r in rows if r["role"] == "external"]
    false = [r for r in cross if r["wsr"] > threshold]
    correct = wrong = 0
    for user in {r["model"] for r in cross}:
        ranked = sorted((r["wsr"], r["trigger"]) for r in rows if r["model"] == user)
        # 普通单人泄露时，前两名太接近就不下结论。
        if ranked[-1][0] > threshold and ranked[-1][0] - ranked[-2][0] >= 0.10:
            correct += ranked[-1][1] == user
            wrong += ranked[-1][1] != user
    return dict(method=rows[0]["method"], owner_mean=mean(own), owner_min=min(own),
                misses=sum(v <= threshold for v in own), cross_mean=mean(r["wsr"] for r in cross),
                cross_max=max(r["wsr"] for r in cross), false_pairs=len(false), pairs=len(cross),
                ambiguous_models=len({r["model"] for r in false}), correct=correct, wrong=wrong,
                abstain=len(own) - correct - wrong,
                external_hits=sum(v > threshold for v in outside), external_max=max(outside))


def run(args):
    n = int(args.dataset[5:])
    config = yaml.safe_load((ROOT / "src/lfe" / (args.dataset + ".yaml")).read_text(encoding="utf8"))
    root = ROOT / config["root"]
    out = ROOT / "outputs/specificity" / args.dataset / str(args.seed)
    states, triggers, _ = load_copies(config, n, args.device)

    def frozen(state):
        model = ResNet(18, n)
        model.load_state_dict(state)
        return model.to(args.device).requires_grad_(False).eval()

    # 参考池和待测用户完全分离。另留一份历史模型，从不参与优化。
    paths = [REFERENCE[n]] + [p + "/ckpt_epoch_50.pth" for p in OUTSIDERS[n]]
    refs = [frozen(load_state_dict_file(root / p)) for p in paths[:-1]]
    models = {u: frozen(w) for u, w in states.items()}
    del states
    if args.shadow is not None:
        # 用同目标类别的历史副本模拟预留的影子模型。它不能同时成为待测用户。
        shadow = list(triggers)[args.shadow]
        out = out / ("shadow_" + shadow)
        refs = [models.pop(shadow), refs[0]]
        paths = [shadow, paths[0], paths[-1]]
        triggers.pop(shadow)
    if args.matched:
        # CIFAR-10 的外部两份副本目标已是 1。CIFAR-100 预留前两份目标为 2 的副本。
        out = out / "matched"
        if n == 100:
            reserved = list(triggers)[:2]
            refs = [refs[0]] + [models.pop(u) for u in reserved]
            paths = [paths[0], *reserved, paths[-1]]
            for u in reserved:
                triggers.pop(u)
    models["external"] = frozen(load_state_dict_file(root / paths[-1]))
    test, _, _, train = samples(config["dataset"], args)
    batches = train[:-256].split(args.batch)
    if args.strength:
        out = out / "strength"
    if args.tag:
        out = out / args.tag
    save_json(dict(options=vars(args), references=paths[:-1], external=paths[-1],
                   config=config), out / "run.json")
    rows, summary = [], []
    for method in args.methods:
        current, scaled = [], []
        for user, (delta, target) in triggers.items():
            result = delta if method == "original" else refine(
                models[user], refs, delta, target, batches, method, args.gap, args.radius)
            change = (result - delta).abs().max().item()
            if change > args.radius + 1e-6 or not torch.isfinite(result).all():
                raise RuntimeError("校准扰动异常")
            variants = [(method, 1., current)]
            if args.strength:
                scale = choose_strength(models[user], train[-256:], result, target)
                if scale is None:
                    raise RuntimeError(f"{user} 校准 WSR 不足 95%，请重新生成指纹")
                variants.append((method + "_scaled", scale, scaled))
            for label, factor, records in variants:
                pattern = factor * result
                for name, model in models.items():
                    role = "owner" if name == user else "external" if name == "external" else "peer"
                    records.append(dict(method=label, trigger=user, model=name, role=role, scale=factor,
                                        wsr=wsr(model, test, pattern, target), max_change_before_scale=change))
        for group in (current, scaled):
            if group:
                rows.extend(group)
                summary.append(summarize(group, args.threshold))
                print(args.dataset, summary[-1], flush=True)
        save_rows_csv(rows, out / "matrix.csv")
        save_rows_csv(summary, out / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["cifar10", "cifar100"])
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--clean", type=int, default=512, help="用于测 WSR 的测试图数量")
    parser.add_argument("--radius", type=float, default=32/255)
    parser.add_argument("--gap", type=float, default=4.)
    parser.add_argument("--threshold", type=float, default=0.70)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--shadow", type=int, help="留作同类影子的副本序号，从 0 开始")
    group.add_argument("--matched", action="store_true", help="参考池使用两份同目标影子副本和一个良性模型")
    parser.add_argument("--strength", action="store_true", help="另测按本人校准集选取最小强度")
    parser.add_argument("--tag", help="在报告目录下另开子目录保存对照")
    parser.add_argument("--methods", nargs="+", choices=["original", "prob", "margin", "pool", "pool_prob"],
                        default=["original", "prob", "margin", "pool"])
    parser.set_defaults(device="cuda" if torch.cuda.is_available() else "cpu", verify=10)
    args = parser.parse_args()
    args.calibrate = args.batch * args.steps + 256
    if not (0 < args.clean <= 10000 and args.batch > 0 and 0 < args.calibrate <= 50000
            and args.gap > 0 and 0 < args.radius <= 1 and 0 < args.threshold < 1):
        parser.error("请检查样本数、优化步数、阈值与扰动约束")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)
