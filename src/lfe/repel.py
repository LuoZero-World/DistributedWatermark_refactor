"""检验降低与参考模型的通道相似度，能否阻止不同用户之间重新对齐。"""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.checkpoint import load_state_dict_file
from distributed_watermark.utils.reporting import save_rows_csv
from distributed_watermark.watermark.trigger import add_trigger
from .fusion import recalibrate, signatures, match
from .probes import REFERENCE
from .run import ROOT, aligned_average, evaluate, load_copies, samples
from .transform import apply_plan, make_plan


def observe(model, x):
    # 同时观察最后两个 stage 的残差输出和块内 BN。保留梯度用于更新当前副本。
    outputs = []
    def capture(module, inputs, y):
        outputs.append(y[:, :, ::y.size(2)//4, ::y.size(3)//4].transpose(0, 1).flatten(1).clone())

    hooks = [m.register_forward_hook(capture) for stage in (model.layer3, model.layer4)
             for m in (stage[0].bn1, stage[1].bn1, stage)]
    try:
        logits = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return logits, outputs


def fine_tune(model, teacher, anchor, images, pattern, steps, strength):
    model.requires_grad_(False)
    params = [p for stage in (model.layer3, model.layer4) for p in stage.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.0001)
    for x in images.split(32)[:steps]:
        # 只用训练图片，BN 沿用交付统计量。旧副本给出干净图和触发图的软标签。
        batch = torch.cat([x, add_trigger(x[:8], pattern)])
        with torch.no_grad():
            expected = teacher(batch)
            _, reference = observe(anchor, batch)
        actual, current = observe(model, batch)
        # 每步重新找最相似的通道，允许通道下标改变。此处是局部近似，不对匈牙利算法求导。
        similarities = [F.normalize(a) @ F.normalize(b).T for a, b in zip(current, reference)]
        penalty = torch.stack([s.max(dim=1).values.mean() for s in similarities]).mean()
        loss = F.mse_loss(actual, expected) + strength * penalty
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.requires_grad_(False)


def paired_cosine(left, right):
    # 在未参与微调的干净图上按实际攻击方式重新做一对一匹配。
    plan = match(left, right)
    values = [F.cosine_similarity(x, right[g][plan[g].order]).mean()
              for g, x in left.items() if g.startswith(("stage3", "stage4", "layer3", "layer4"))]
    return torch.stack(values).mean().item()


def run(args):
    config = yaml.safe_load(Path(__file__).with_name(args.dataset + ".yaml").read_text(encoding="utf8"))
    n = int(args.dataset[5:])
    states, triggers, seeds = load_copies(config, n, args.device)
    data = samples(config["dataset"], args)
    train = data[-1]
    model, teacher, anchor = [ResNet(18, n).to(args.device).eval().requires_grad_(False) for _ in range(3)]
    anchor.load_state_dict(load_state_dict_file(ROOT / config["root"] / REFERENCE[n]))
    anchor_features = signatures(anchor, train[:64])
    rows = []
    ref = next(iter(states))
    for strength in [0, *args.strength]:
        features, released = {}, {}
        for user, state in states.items():
            teacher.load_state_dict(state)
            model.load_state_dict(state)
            if strength:
                fine_tune(model, teacher, anchor, train[256:], triggers[user][0], args.steps, strength)
            apply_plan(model, make_plan(model, seeds[user], math.log(2)))
            features[user] = signatures(model, train[:64])
            released[user] = {k: v.clone() for k, v in model.state_dict().items()}
            acc, wsr, _, _ = evaluate(model, data, {user: triggers[user]}, 128)
            rows.append(dict(strength=strength, user=user, acc=acc, wsr=wsr[user],
                             anchor_cos=paired_cosine(anchor_features, features[user]),
                             peer_cos=paired_cosine(features[ref], features[user]) if user != ref else None))
            print(rows[-1], flush=True)
        model.load_state_dict(aligned_average(model, released, list(states), features, True))
        for bn in ("original", "reset"):
            if bn == "reset":
                recalibrate(model, train[:256], 128)
            acc, wsr, _, _ = evaluate(model, data, triggers, 128)
            rows.append(dict(strength=strength, user="aligned_" + bn, acc=acc,
                             wsr=max(wsr.values()), anchor_cos=None, peer_cos=None))
            print(rows[-1], flush=True)
        save_rows_csv(rows, ROOT / "outputs/lfe" / args.dataset / f"repel_{args.steps}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["cifar10", "cifar100"])
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--strength", type=float, nargs="+", default=[10, 50])
    parser.set_defaults(device="cuda" if torch.cuda.is_available() else "cpu",
                        seed=666, clean=1024, verify=256)
    args = parser.parse_args()
    args.calibrate = 256 + 32 * args.steps
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)
