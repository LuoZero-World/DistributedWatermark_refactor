"""额外验证 1:3 非均匀合谋，以及同源未注册模型的融合。"""

import argparse
from copy import deepcopy
from itertools import combinations
import math

import torch

from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.reporting import save_rows_csv
from distributed_watermark.watermark.trigger import add_trigger
from specificity.stages import accuracy
from .fusion import match, signatures, recalibrate
from .merge_aware import ROOT, restore_cohort, test_data, MIN_ACC
from .transform import apply_plan, copy_seed, make_plan


@torch.no_grad()
def evaluate_weighted(n, models, holdouts, triggers, target, args, method, out):
    clean, query, attack = test_data(n, 666, args.device, 64)
    model = ResNet(18, n).to(args.device).eval().requires_grad_(False)
    users = list(models)
    states, feats = {}, {}
    for u, m in {**models, **holdouts}.items():
        model.load_state_dict(m.state_dict())
        seed = copy_seed(b"merge-aware-demo", ROOT / "assets/guides" / u, u, "666")
        apply_plan(model, make_plan(model, seed, math.log(2)))
        states[u] = {k: v.clone() for k, v in model.state_dict().items()}
        feats[u] = signatures(model, attack[:64])
    images = torch.cat([add_trigger(query, triggers[u]) for u in users])
    rows = []
    for role, pairs in (("weighted", combinations(users, 2)), ("outside", combinations(holdouts, 2))):
        for a, b in pairs:
            model.load_state_dict(states[b])
            apply_plan(model, match(feats[a], feats[b]))
            aligned = {k: v.clone() for k,v in model.state_dict().items()}
            for alpha in (.25,.75):
                state = {k: alpha*v + (1-alpha)*aligned[k] if v.is_floating_point() else v
                         for k,v in states[a].items()}
                model.load_state_dict(state)
                for bn in ("original","reset"):
                    if bn == "reset":
                        recalibrate(model, attack, 128)
                    acc = accuracy(model, clean)
                    scores = (torch.cat([model(x).argmax(1) for x in images.split(128)])
                              .reshape(len(users), -1) == target).float().mean(1).tolist()
                    for u, score in zip(users, scores):
                        rows.append(dict(method=method, role=role, a=a, b=b, alpha=alpha, bn=bn,
                                         acc=acc, usable=acc>=MIN_ACC[n], user=u, member=u in (a,b),
                                         weak=u==(a if alpha<.5 else b), score=score))
    save_rows_csv(rows, out / (method+".csv"))
    print(n, method, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classes", type=int, choices=(10,100))
    parser.add_argument("--methods", nargs="+", default=["baseline","tail_solo","tail_fixed","tail_joint","solo_joint"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    n = args.classes
    root = ROOT / "outputs/lfe" / f"cifar{n}"
    # 大检查点按需映射到内存，只加载本实验需要的用户副本和阴性副本。
    state = torch.load(root/"ood/cohort.pt", map_location="cpu", weights_only=True, mmap=True)
    target = state["target"]
    test_data(n, 666, args.device, 64)
    def restore(weights):
        model = ResNet(18, n).to(args.device).eval().requires_grad_(False)
        model.load_state_dict(weights)
        return model
    negatives = {u: restore(w) for u,w in state["negatives"].items()}
    for method in args.methods:
        models, patterns = {}, {}
        for u, weights in state["models"].items():
            if method in ("tail_solo", "solo_joint"):
                weights = torch.load(root/"merge_aware_ablation/tail_solo"/(u+".pt"), weights_only=True, mmap=True)
            elif method != "baseline":
                weights = torch.load(root/"merge_aware_refine/tail"/(u+".pt"), weights_only=True, mmap=True)
            models[u] = restore(weights)
            patterns[u] = (torch.load(root/"merge_aware_refine"/method/(u+".pt"), weights_only=True).to(args.device)
                           if method in ("tail_joint","solo_joint") else state["calibrated"][u].to(args.device))
        evaluate_weighted(n, models, negatives, patterns, target, args, method, root/"merge_aware_weighted")
        del models
        if args.device=="cuda":
            torch.cuda.empty_cache()