"""读取 probes.py 的输出，区分候选排序、按阈值判定和注册表外的误报。"""

import csv
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["usable"] == "True":
            groups[row["method"], row["bn"], row["members"]].append(row)
    stats = {}
    for (method, bn, name), group in groups.items():
        inside = [float(r["score"]) for r in group if r["member"] == "True"]
        outside = [float(r["score"]) for r in group if r["member"] == "False"]
        if not inside and not name:
            continue  # 生成查询时用过参考模型，不能把它算成独立阴性样本。
        if len(inside) == 1 or not outside:
            continue  # 单人副本和全员合谋不参与排名比较。
        key = method, bn
        if key not in stats:
            stats[key] = dict(method=method, bn=bn, groups=0, strict_top=0, tied=0,
                              detected_at_half=0, false_at_half=0, negatives=0,
                              external_hits=0, external_models=0)
        counts = stats[key]
        if not inside:
            counts["external_models"] += 1
            counts["external_hits"] += max(outside) >= 0.5
            continue
        counts["groups"] += 1
        counts["strict_top"] += max(inside) > max(outside)
        counts["tied"] += max(inside) == max(outside)
        counts["detected_at_half"] += max(inside) >= 0.5
        counts["false_at_half"] += sum(x >= 0.5 for x in outside)
        counts["negatives"] += len(outside)
    return list(stats.values())


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "outputs/lfe"
    for path in sorted(root.glob("cifar*/*/scores.csv")):
        with path.open(encoding="utf-8-sig") as f:
            rows = summarize(csv.DictReader(f))
        if rows:
            print(path.relative_to(root))
            with path.with_name("ranking.csv").open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
                for r in rows:
                    print(*r.values())
