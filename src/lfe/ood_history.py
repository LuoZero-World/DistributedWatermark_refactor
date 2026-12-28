"""在此前历史副本上单独复核更换底图的作用，使用原私有查询优化损失。"""

import argparse
from pathlib import Path

import torch
import yaml

from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.checkpoint import load_model_weights
from distributed_watermark.watermark.trigger import add_trigger
from .ood_queries import ROOT, evaluate_round, optimize_legacy
from .probes import REFERENCE
from .run import load_copies


def enroll_history(user, model, source, refs, domains, seed, count, steps,
                   triggers, calibrated, target):
    result, info = {}, []
    for name, (images, indices) in domains.items():
        base = images[:count]
        rng = torch.Generator().manual_seed(int.from_bytes(seed[:8], "big"))
        offset = torch.randint(1, source.linear.out_features, (count,), generator=rng).to(base.device)
        labels = (source(base).argmax(1) + offset) % source.linear.out_features
        optimized = torch.cat([
            optimize_legacy(x, y, source, model, None, steps)
            for x, y in zip(base.split(16), labels.split(16))
        ])
        result[name + "_legacy"] = (optimized, labels)
        for j in range(count):
            info.append(dict(user=user, domain=name, order=j, dataset_index=int(indices[j]),
                             target=int(labels[j])))
    base = domains["id"][0][:count]
    pattern, label = triggers[user]
    result["trigger_embed"] = (add_trigger(base, pattern),
                               torch.full((count,), label, device=base.device, dtype=torch.long))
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
    n = args.classes
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    config = yaml.safe_load(Path(__file__).with_name(f"cifar{n}.yaml").read_text(encoding="utf8"))
    states, triggers, keys = load_copies(config, n, args.device)
    source = ResNet(18, n).to(args.device).eval().requires_grad_(False)
    load_model_weights(source, ROOT / config["root"] / REFERENCE[n])
    models = {}
    for user, weights in states.items():
        model = ResNet(18, n).to(args.device).eval().requires_grad_(False)
        model.load_state_dict(weights)
        models[user] = model
    for seed in args.seeds:
        evaluate_round(n, args, seed, source, [source], models, {}, triggers, {}, 0,
                       ROOT / "outputs/lfe" / f"cifar{n}" / "ood_history", [],
                       enroll_fn=enroll_history, keys=keys)
