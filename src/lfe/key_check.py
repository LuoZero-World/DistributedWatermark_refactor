"""对每组独立抽取随机密钥。匹配时只给模型和干净图，事后再用排列核对。"""

import math
import secrets
from pathlib import Path

import torch
import yaml

from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.reporting import save_rows_csv
from .fusion import match, signatures
from .run import ROOT, aligned_average, average_state_dicts, evaluate, load_copies, samples
from .transform import apply_plan, channels, connections


def independent_plan(model):
    sizes = {out: bn.num_features for _, bn, _, out in connections(model)}
    return {g: channels(secrets.token_bytes(32), g, n, math.log(2)) for g, n in sizes.items()}


@torch.no_grad()
def run(dataset, args):
    config = yaml.safe_load(Path(__file__).with_name(dataset + ".yaml").read_text(encoding="utf8"))
    n = int(dataset[5:])
    original, triggers, _ = load_copies(config, n, args.device)
    data = samples(config["dataset"], args)
    model = ResNet(18, n).to(args.device).eval()
    ref = next(iter(original))
    results = []
    for trial in range(args.repeats + 1):
        states, features, plans = {}, {}, {}
        for user, state in original.items():
            model.load_state_dict(state)
            if trial:
                plans[user] = independent_plan(model)
                apply_plan(model, plans[user])
            states[user] = {k: v.clone() for k, v in model.state_dict().items()}
            features[user] = signatures(model, data[-1][:64])
        mappings = {u: match(features[ref], features[u]) for u in original if u != ref}
        if not trial:
            baseline = mappings
        same, total = 0, 0
        for u, groups in mappings.items():
            for g, (order, _) in groups.items():
                # 把匹配两侧的下标转回各自原副本，比较有无变换时的配对。
                if trial:
                    left = plans[ref][g].order
                    right = plans[u][g].order[order.cpu()]
                    same += (baseline[u][g].order.cpu()[left] == right).sum().item()
                total += len(order)
        for method in ("average", "aligned"):
            merged = (average_state_dicts(list(states.values())) if method == "average"
                      else aligned_average(model, states, list(original), features, True))
            model.load_state_dict(merged)
            acc, wsr, _, _ = evaluate(model, data, triggers, 128)
            row = dict(trial=trial, method=method, acc=acc, max_wsr=max(wsr.values()),
                       same_pairs=same if trial else None, total_pairs=total, **wsr)
            print(row, flush=True)
            results.append(row)
        save_rows_csv(results, ROOT / "outputs/lfe" / dataset / "independent.csv")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.set_defaults(device="cuda" if torch.cuda.is_available() else "cpu",
                        seed=666, clean=1024, verify=256, calibrate=256)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for name in ("cifar10", "cifar100"):
        run(name, args)
