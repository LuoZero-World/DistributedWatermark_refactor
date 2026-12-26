"""所有比例都取 0 到 1。没有分母时留空。"""

from collections import defaultdict
from statistics import mean


def score(acc, wsr, members, min_acc, tau, screen=None, screen_tau=0):
    detected = {u for u, value in wsr.items()
                if value >= tau and (screen is None or screen[u] >= screen_tau)}
    colluders = set(members)
    hits = len(detected & colluders)
    usable = acc >= min_acc
    return dict(
        acc=acc, usable=usable, attack_success=usable and hits == 0,
        hits=hits, max_wsr=max(wsr[u] for u in members),
        false_hits=len(detected - colluders), innocent_count=len(wsr) - len(colluders),
    )


def summarize(rows):
    groups = defaultdict(list)
    keys = ("mode", "attack", "bn", "k")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    for key, trials in groups.items():
        usable = [r for r in trials if r["usable"]]
        innocent = sum(r["innocent_count"] for r in trials)
        yield dict(
            zip(keys, key), trials=len(trials), mean_acc=mean(r["acc"] for r in trials),
            usable_rate=mean(r["usable"] for r in trials),
            attack_success_rate=mean(r["attack_success"] for r in trials),
            trace_if_usable=mean(r["hits"] > 0 for r in usable) if usable else None,
            coverage_if_usable=mean(r["hits"] / r["k"] for r in usable) if usable else None,
            innocent_fpr=sum(r["false_hits"] for r in trials) / innocent if innocent else None,
        )
