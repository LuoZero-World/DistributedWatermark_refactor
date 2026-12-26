"""重放通过准入筛选的副本。同时测 90% 和 95%，先选强度再读测试集。"""

import json

import torch

from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.checkpoint import load_model_weights
from distributed_watermark.utils.reporting import save_rows_csv
from .compare import plot, read
from .stages import ROOT, data_split, embed, verify, wsr


def run(folder):
    info = json.loads((folder / "run.json").read_text(encoding="utf8"))
    options = info["options"]
    n, seed = options["classes"], options["seed"]
    target, device = info["target"], info["device"]
    torch.manual_seed(seed)
    source = ResNet(18, n)
    load_model_weights(source, info["source"])
    source.to(device).eval().requires_grad_(False)
    _, train, _, val, _, test = data_split(n, seed, device)
    curves, models = [], {}
    cases = {"full": {}, "cal90": {}, "cal95": {}}
    for user in info["users"]:
        saved = torch.load(folder / (user + ".pt"), weights_only=True, map_location=device)
        # 同一份重新嵌入的模型用于所有强度，对比过程中不更新权重。
        model = embed(source, train, saved["bounded"], target)
        models[user] = model
        delta = saved["calibrated"]
        scores = {}
        for i in range(2, 21):
            scale = i / 20
            scores[scale] = wsr(model, val, delta * scale, target)
            curves.append(dict(user=user, scale=scale, calibration_wsr=scores[scale]))
        cases["full"][user] = (delta, 1.)
        for threshold in (90, 95):
            chosen = next((a for a, v in scores.items() if v >= threshold / 100), None)
            cases[f"cal{threshold}"][user] = (delta, chosen)
        print(n, user, max(scores.values()), cases["cal90"][user][1], cases["cal95"][user][1],
              flush=True)

    out = folder / "thresholds"
    save_rows_csv(curves, out / "calibration.csv")
    rows, results = verify(models, cases, {}, target, test[0][:options["verify"]])
    original = {(r["user"], r["model"]): float(r["wsr"]) for r in read(folder / "matrix.csv")
                if r["stage"] == "pool" and r["role"] != "control"}
    drift = max(abs(r["wsr"] - original[r["user"], r["model"]]) for r in rows if r["stage"] == "full")
    print("max replay WSR difference", drift, flush=True)
    save_rows_csv(rows, out / "matrix.csv")
    save_rows_csv(results, out / "summary.csv")
    plot(folder, rows, "cal90", "thresholds/90.png")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for classes in (10, 100):
        run(ROOT / "outputs/stages" / f"cifar{classes}" / "screen32_seed2026")
