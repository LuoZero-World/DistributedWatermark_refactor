"""统一触发器实验的召回、误报和准确率汇总。"""

import argparse
from collections import defaultdict
from statistics import mean

from .ood_summary import group_rows, save_rows_csv, ROOT


def summarize(groups):
    rows = []
    for method in sorted({k[0] for k in groups}):
        all_cases = {k: g for k, g in groups.items() if k[0] == method}
        single = [g for k, g in all_cases.items() if k[1] == "single"]
        attack = [g for k, g in all_cases.items() if k[1] == "coalition" and g[0]["usable"]]
        usable = [g for g in attack if any(not r["member"] for r in g)]
        owners = [r["score"] for g in single for r in g if r["member"]]
        peers = [r["score"] for g in single for r in g if not r["member"]]
        pos = [r["score"] for g in usable for r in g if r["member"]]
        neg = [r["score"] for g in usable for r in g if not r["member"]]
        if not pos or not neg:
            continue

        def detected(g, tau):
            return any(r["member"] and r["score"] >= tau for r in g)

        def best_recall(fpr):
            # 只描述同一批实测结果的权衡。正式溯源阈值须另做独立校准。
            ts = sorted(set([0., 1. + 1/256] + [x + 1/256 for x in neg]))
            tau = next(t for t in ts if mean(x >= t for x in neg) <= fpr)
            return sum(detected(g, tau) for g in usable), tau

        result = dict(method=method,
                      single_acc=mean(float(g[0]["acc"]) for g in single),
                      single_count=len(single), single_min_acc=min(float(g[0]["acc"]) for g in single),
                      owner_mean=mean(owners), peer_mean=mean(peers),
                      owner70=sum(x > .7 for x in owners), owners=len(owners),
                      peer70=sum(x > .7 for x in peers), peers=len(peers),
                      coalition_acc=mean(float(g[0]["acc"]) for k,g in all_cases.items() if k[1]=="coalition"),
                      usable_total=len(attack), coalition_total=sum(k[1]=="coalition" for k in all_cases),
                      ranking=sum(max(r["score"] for r in g if r["member"]) >
                                  max(r["score"] for r in g if not r["member"]) for g in usable),
                      groups=len(usable),
                      true_mean=mean(pos), false_mean=mean(neg),
                      auc=mean((p > q) + .5 * (p == q) for p in pos for q in neg))
        for tau in (.5, .7):
            tag = str(round(tau*100))
            result["hit"+tag] = sum(detected(g, tau) for g in usable)
            result["member"+tag] = sum(x >= tau for x in pos)
            result["members"] = len(pos)
            result["fp"+tag] = sum(x >= tau for x in neg)
            result["nonmembers"] = len(neg)
        for fpr in (.05, .1):
            hit, tau = best_recall(fpr)
            result[f"hit_at_{int(fpr*100)}fpr"] = hit
            result[f"tau_at_{int(fpr*100)}fpr"] = tau
        holdout = [g for k, g in all_cases.items() if k[1] == "holdout"]
        result.update(holdout70=sum(max(r["score"] for r in g)>.7 for g in holdout),
                      holdouts=len(holdout))
        rows.append(result)
    return rows


def run(n, tag):
    root = ROOT / "outputs/lfe" / f"cifar{n}" / tag
    all_groups = {}
    for directory in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        groups = {}
        for p in directory.glob("*.csv"):
            if p.name.startswith("summary"):
                continue
            groups.update(group_rows(p))
        rows = summarize(groups)
        if rows:
            save_rows_csv(rows, directory / "summary.csv")
        all_groups.update({(m, role, bn, f"{directory.name}:{name}"): g
                           for (m, role, bn, name), g in groups.items()})
    rows = summarize(all_groups)
    if rows:
        save_rows_csv(rows, root / "summary.csv")
    for r in rows:
        print(n, r["method"], f"acc {r['single_acc']:.3f}",
              f"single owner/FP {r['owner70']}/{r['owners']} {r['peer70']}/{r['peers']}",
              f"rank {r['ranking']}/{r['groups']} AUC {r['auc']:.3f}",
              f"coalition hit/FP@70 {r['hit70']}/{r['groups']} {r['fp70']}/{r['nonmembers']}",
              f"hit@5%FPR {r['hit_at_5fpr']}/{r['groups']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("classes", type=int, nargs="+", choices=(10,100))
    parser.add_argument("--tag", default="merge_aware")
    args = parser.parse_args()
    for n in args.classes:
        run(n, args.tag)
