"""同训练预算的后段微调消融，区分虚拟合谋损失和普通嵌入。"""

import argparse
from copy import deepcopy

import torch

from distributed_watermark.utils.reporting import save_rows_csv
from .merge_aware import ROOT, restore_cohort, training_data, enhance, evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classes", type=int, choices=(10,100))
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--strength", type=float, default=.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[666,2026])
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    n, device = args.classes, args.device
    root = ROOT / "outputs/lfe" / f"cifar{n}"
    out = root / "merge_aware_ablation"
    _, refs, users, negatives, _, calibrated, target, _ = restore_cohort(n, device, root / "ood/cohort.pt")
    patterns = [p.to(device) for p in torch.load(root / "merge_aware/shadow_patterns.pt", weights_only=True)]
    data = training_data(n, device, args.steps)
    for name, method in (("tail_solo", "solo_specific"), ("tail_merge_only", "merge")):
        models = {}
        for user, initial in users.items():
            path = out / name / (user + ".pt")
            if path.exists():
                model = deepcopy(initial)
                model.load_state_dict(torch.load(path, weights_only=True))
            else:
                model, losses = enhance(initial, refs, calibrated[user], patterns, data, target,
                                        method, args.steps, args.lr, args.strength, tail=True)
                save_rows_csv(losses, path.with_suffix(".csv"))
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
            models[user] = model
            print(n, name, user, "done", flush=True)
        for seed in args.seeds:
            evaluate(n, name, models, negatives, calibrated, target, seed, args.steps, device, out)
        del models
