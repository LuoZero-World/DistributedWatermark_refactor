"""保守的合谋增强及同一验证触发器的正负合谋校准。"""

import argparse
import csv
import random
from copy import deepcopy

import torch

from distributed_watermark.experiments.collusion import average_state_dicts
from distributed_watermark.watermark.trigger import image_to_pattern, add_trigger
from specificity.stages import data_split
from .fusion import recalibrate
from .merge_aware import (
    ROOT, restore_cohort, training_data, background_states, enhance, evaluate, target_margin,
)
from distributed_watermark.utils.reporting import save_json, save_rows_csv


@torch.no_grad()
def fill_virtual(model, current, backgrounds, alpha, clean, reset):
    state = average_state_dicts(backgrounds)
    if current is not None:
        state = {k: alpha * current[k] + (1 - alpha) * v if v.is_floating_point() else current[k]
                 for k, v in state.items()}
    model.load_state_dict(state)
    if reset:
        recalibrate(model, clean, 32)


def robust_calibrate(user, refs, guide, original, radius, target, batches, alignment):
    """校准仍以原引导图为中心；只更新原验证触发器，模型权重冻结。"""
    native, aligned = background_states(user, refs, alignment)
    positive, negative = deepcopy(user), deepcopy(user)
    for m in (positive, negative):
        m.eval().requires_grad_(False)
    current = user.state_dict()
    delta = original.clone().requires_grad_()
    optimizer = torch.optim.Adam([delta], lr=.003)
    rng = random.Random(190)
    low, high = (guide-radius).clamp(min=0), (guide+radius).clamp(max=1)
    logs = []
    for step, images in enumerate(batches):
        states = aligned if step % 2 == 0 else native
        alpha = rng.choice((.25, 1/3, .5))
        partners = rng.sample(range(len(refs)), rng.choice((1, 2)))
        absent = rng.sample(range(1, len(refs)), 2)
        reset = step % 4 < 2
        fill_virtual(positive, current, [states[i] for i in partners], alpha, alignment, reset)
        fill_virtual(negative, None, [states[i] for i in absent], 0., alignment, reset)
        q = add_trigger(images, delta)
        optimizer.zero_grad()
        # 正合谋包含当前用户；负合谋由影子副本形成，当前用户不参与。
        pos = torch.minimum(target_margin(user(q), target), target_margin(positive(q), target))
        neg = torch.stack([target_margin(refs[0](q), target),
                           target_margin(refs[rng.randrange(1, len(refs))](q), target),
                           target_margin(negative(q), target)]).amax(0)
        loss = (.5-pos).relu().mean() + (.5+neg).relu().mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(low, high)
        logs.append(dict(step=step+1, loss=loss.item(), pos_margin=pos.mean().item(),
                         neg_margin=neg.mean().item()))
    assert (delta - guide).abs().max() <= radius + 1e-6
    return delta.detach(), logs


def main(args):
    n, device = args.classes, args.device
    root = ROOT / "outputs/lfe" / f"cifar{n}"
    out = root / "merge_aware_refine"
    out.mkdir(parents=True, exist_ok=True)
    source, refs, users, negatives, _, original, target, pool_names = restore_cohort(
        n, device, root / "ood/cohort.pt")
    patterns = [p.to(device) for p in torch.load(root / "merge_aware/shadow_patterns.pt", weights_only=True)]
    _, _, cal, _, _, _ = data_split(n, 2026, device)
    batches = [b for batch in cal for b in batch.split(16)]
    data = training_data(n, device, args.steps)
    radii = {r["name"]: int(r["radius"])/255 for r in csv.DictReader(
        (root / "ood/cohort.csv").open(encoding="utf-8-sig"))}
    tail = {}
    for name, initial in users.items():
        path = out / "tail" / (name + ".pt")
        if path.exists():
            model = deepcopy(initial)
            model.load_state_dict(torch.load(path, weights_only=True))
        else:
            model, history = enhance(initial, refs, original[name], patterns, data,
                                     target, "merge_specific", args.steps, args.lr,
                                     args.strength, tail=True)
            save_rows_csv(history, path.with_suffix(".csv"))
            torch.save({k:v.cpu() for k,v in model.state_dict().items()}, path)
        tail[name] = model
        print(n, "tail", name, "done", flush=True)
    for method, models in {"tail_fixed": tail, "query_only": users, "tail_joint": tail}.items():
        patterns = {}
        for name, model in models.items():
            if method == "tail_fixed":
                patterns[name] = original[name]
                continue
            path = out / method / (name + ".pt")
            if path.exists():
                patterns[name] = torch.load(path, weights_only=True).to(device)
                continue
            guide = image_to_pattern(ROOT / "assets/guides" / name,
                                     channels=3, image_size=32).to(device)
            pattern, history = robust_calibrate(model, refs, guide, original[name],
                                                radii[name], target, batches, data[-1])
            patterns[name] = pattern
            save_rows_csv(history, path.with_suffix(".csv"))
            torch.save(pattern.cpu(), path)
            print(n, method, name, history[-1], flush=True)
        for seed in args.seeds:
            if args.resume and (out / str(seed) / (method + ".csv")).exists():
                continue
            evaluate(n, method, models, negatives, patterns, target, seed, args.steps, device, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classes", type=int, choices=(10,100))
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--strength", type=float, default=.5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[666,2026])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    main(args)
