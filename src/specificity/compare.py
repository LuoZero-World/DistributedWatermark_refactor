"""从四阶段实验保存的张量绘制触发器对照图并汇总各阶段响应。"""

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from distributed_watermark.utils.reporting import save_rows_csv
from distributed_watermark.watermark.trigger import add_trigger


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot(folder, rows, stage="pool_scale", filename="comparison.png"):
    owners = [r for r in rows if r["stage"] == stage and r["role"] == "owner"]
    original = torch.load(folder / "input.pt", weights_only=True)
    fig, axes = plt.subplots(len(owners), 7, figsize=(11, 6.9), layout="constrained")
    titles = ["Guide", "No radius", "Bounded", "Calibrated", "Clean input",
              "Full overlay", "Scaled overlay"]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=11)
    for row, cells in zip(owners, axes):
        tensors = torch.load(folder / (row["user"] + ".pt"), weights_only=True)
        delta = tensors["calibrated"]
        samples = [tensors[k] for k in ("guide", "free", "bounded", "calibrated")]
        samples.extend([original, add_trigger(original, delta)])
        if row["scale"]:
            alpha = float(row["scale"])
            samples.append(add_trigger(original, alpha * delta))
            cells[-1].set_xlabel(f"α = {alpha:.2f}")
        else:
            cells[-1].set_xlabel("No valid scale")
        cells[0].set_ylabel(Path(row["user"]).stem)
        for ax in cells:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
        for ax, image in zip(cells, samples):
            ax.imshow(image.permute(1, 2, 0).numpy(), interpolation="nearest")
    fig.savefig(folder / filename, dpi=140)
    plt.close(fig)


def summarize(folder):
    visual = read(folder / "visual.csv")
    scores = read(folder / "matrix.csv")
    phases = read(folder / "summary.csv")
    accuracy = json.loads((folder / "accuracy.json").read_text(encoding="utf8"))
    user_acc = [v for k, v in accuracy.items() if k not in ("source", "clean_ft")]
    plot(folder, scores)
    for row in phases:
        phase = row["stage"]
        kind = "calibrated" if phase.startswith("pool") else "bounded"
        relevant = [r for r in scores if r["stage"] == phase and r["wsr"]]
        own = [r for r in relevant if r["role"] == "owner"]
        assert sum(float(r["wsr"]) <= .7 for r in own) == int(row["misses"])
        assert int(row["false_pairs"]) == sum(r["role"] == "peer" and float(r["wsr"]) > .7
                                             for r in relevant)
        selected = [r for r in visual if r["kind"] == kind]
        assert len(selected) == len(user_acc)
        assert len(own) + int(row["failed"]) == len(selected)
        assert len(own) * (len(selected) - 1) == int(row["pairs"])
        # 每个可疑副本只计一次，无论它误触了几个人的指纹。
        false_hits = {r["model"] for r in relevant
                      if r["role"] == "peer" and float(r["wsr"]) > .7}
        yield dict(dataset=folder.parent.name, experiment=folder.name, **row,
                   models_with_false_hits=len(false_hits), clean_acc=mean(user_acc),
                   source_acc=accuracy["source"], clean_ft_acc=accuracy["clean_ft"],
                   ssim=mean(float(r["ssim"]) for r in selected),
                   max_change=max(float(r["linf"]) for r in selected))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2] / "outputs/stages"
    results = []
    for file in sorted(root.glob("cifar*/*/summary.csv")):
        results.extend(summarize(file.parent))
    save_rows_csv(results, root / "comparison.csv")
