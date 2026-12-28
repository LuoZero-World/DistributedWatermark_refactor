"""匹配消融：不在权重训练中模拟合谋，仅在同一触发器的最终校准中模拟。"""

import argparse
import csv
from copy import deepcopy

import torch

from distributed_watermark.utils.reporting import save_rows_csv
from distributed_watermark.watermark.trigger import image_to_pattern
from specificity.stages import data_split
from .merge_aware import ROOT, restore_cohort, training_data, evaluate
from .merge_aware_refine import robust_calibrate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classes", type=int, choices=(10,100))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    n, device = args.classes, args.device
    root = ROOT / "outputs/lfe" / f"cifar{n}"
    out = root / "merge_aware_refine"
    _, refs, users, negatives, _, original, target, _ = restore_cohort(n, device, root/"ood/cohort.pt")
    _, _, cal, _, _, _ = data_split(n, 2026, device)
    batches = [b for batch in cal for b in batch.split(16)]
    alignment = training_data(n, device, 64)[-1]
    radii = {r["name"]: int(r["radius"])/255 for r in csv.DictReader(
        (root/"ood/cohort.csv").open(encoding="utf-8-sig"))}
    models, patterns = {}, {}
    for name, initial in users.items():
        model = deepcopy(initial)
        model.load_state_dict(torch.load(root/"merge_aware_ablation/tail_solo"/(name+".pt"), weights_only=True))
        models[name] = model
        path = out/"solo_joint"/(name+".pt")
        if path.exists():
            patterns[name] = torch.load(path, weights_only=True).to(device)
        else:
            guide = image_to_pattern(ROOT/"assets/guides"/name, channels=3, image_size=32).to(device)
            pattern, history = robust_calibrate(model, refs, guide, original[name], radii[name],
                                                target, batches, alignment)
            patterns[name] = pattern
            save_rows_csv(history, path.with_suffix(".csv"))
            torch.save(pattern.cpu(), path)
        print(n, "solo_joint", name, "done", flush=True)
    for seed in (666,2026):
        evaluate(n, "solo_joint", models, negatives, patterns, target, seed, 64, device, out)
