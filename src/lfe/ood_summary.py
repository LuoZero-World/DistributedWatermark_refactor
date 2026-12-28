"""从私有查询实验的逐用户得分计算误报、排序及不同阈值下的检出。"""

import argparse
import csv
from collections import defaultdict
from statistics import mean

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def save_rows_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group_rows(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row["score"] = float(row["score"])
            row["member"] = row["member"] == "True"
            row["usable"] = row["usable"] == "True"
            key = (row["method"], row["role"], row["bn"], row["members"])
            groups[key].append(row)
    return groups


def summarize(groups):
    methods = sorted({key[0] for key in groups})
    rows, curves = [], []
    for method in methods:
        # 过滤不具主任务可用性的模型；单份副本与合谋对照分开计算。
        cases = {key: g for key, g in groups.items() if key[0] == method and g[0]["usable"]}
        owner, peer, positives, negatives = [], [], [], []
        single_top = coalition_top = single_cases = coalition_cases = 0
        gap = []
        for (_, role, _, _), g in cases.items():
            pos = [r["score"] for r in g if r["member"]]
            neg = [r["score"] for r in g if not r["member"]]
            if role == "single":
                owner.extend(pos)
                peer.extend(neg)
                single_cases += 1
                single_top += max(pos) > max(neg)
            elif role == "coalition" and pos and neg:
                positives.extend(pos)
                negatives.extend(neg)
                coalition_cases += 1
                coalition_top += max(pos) > max(neg)
                gap.append(max(pos) - max(neg))
        if not positives:
            continue
        # AUC 等于随机正例比随机负例得分更高的概率，并列计半。
        auc = mean((p > q) + 0.5 * (p == q) for p in positives for q in negatives)

        def outsider(role):
            return [max(r["score"] for r in g) for (_, kind, _, _), g in cases.items() if kind == role]

        held, external = outsider("holdout"), outsider("external")
        coalitions = [g for (_, role, _, _), g in cases.items()
                      if role == "coalition" and any(r["member"] for r in g)
                      and any(not r["member"] for r in g)]
        at_half = sum(any(r["member"] and r["score"] >= .5 for r in g) for g in coalitions)
        rows.append(dict(method=method, owner_mean=mean(owner), peer_mean=mean(peer),
                         owner_at_half=sum(v >= .5 for v in owner), owners=len(owner),
                         peer_at_half=sum(v >= .5 for v in peer), peers=len(peer),
                         single_top=single_top, single_cases=single_cases,
                         coalition_top=coalition_top, coalition_cases=coalition_cases,
                         top_gap=mean(gap), auc=auc,
                         member_mean=mean(positives), nonmember_mean=mean(negatives),
                         member_at_half=sum(v >= .5 for v in positives), members=len(positives),
                         detected_at_half=at_half, false_at_half=sum(v >= .5 for v in negatives),
                         nonmembers=len(negatives),
                         holdout_at_half=sum(v >= .5 for v in held), holdout_models=len(held),
                         outsider_at_half=sum(v >= .5 for v in external), outsider_models=len(external)))
        # 阈值扫描仅描述这批样本的权衡，不能当作在新模型上已校准的阈值。
        for j in range(1, 66):
            tau = j / 64
            curves.append(dict(method=method, threshold=tau,
                               fpr=mean(v >= tau for v in negatives),
                               coverage=mean(v >= tau for v in positives),
                               hits=mean(any(r["member"] and r["score"] >= tau for r in g)
                                         for g in coalitions),
                               holdout_fpr=mean(v >= tau for v in held) if held else None,
                               outsider_fpr=mean(v >= tau for v in external) if external else None))
    return rows, curves


def run(n, tag):
    root = ROOT / "outputs/lfe" / f"cifar{n}" / tag
    combined = {}
    for path in sorted(root.glob("*/scores.csv")):
        groups = group_rows(path)
        rows, curves = summarize(groups)
        if rows:
            save_rows_csv(rows, path.with_name("summary.csv"))
            save_rows_csv(curves, path.with_name("thresholds.csv"))
        # 把种子纳入模型编号，保留同一模型的不同测量条件。
        for (method, role, bn, name), g in groups.items():
            combined[method, role, bn, f"{path.parent.name}/{name}"] = g
    rows, curves = summarize(combined)
    if rows:
        save_rows_csv(rows, root / "summary.csv")
        save_rows_csv(curves, root / "thresholds.csv")
    for r in rows:
        print(n, r["method"],
              f"single {r['single_top']}/{r['single_cases']}, "
              f"peer FP {r['peer_at_half']}/{r['peers']}, "
              f"rank {r['coalition_top']}/{r['coalition_cases']}, "
              f"hit {r['detected_at_half']}/{r['coalition_cases']}, "
              f"FP {r['false_at_half']}/{r['nonmembers']}, "
              f"AUC {r['auc']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("classes", type=int, nargs="+", choices=(10, 100))
    parser.add_argument("--tag", default="ood")
    args = parser.parse_args()
    for n in args.classes:
        run(n, args.tag)
