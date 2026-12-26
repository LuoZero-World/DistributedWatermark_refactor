"""在同一源模型上重新生成触发器、嵌入、校准并逐阶段验证。"""

import argparse
from copy import deepcopy
from statistics import mean

import torch
import torch.nn.functional as F

from distributed_watermark.data import build_datasets
from distributed_watermark.models.resnet import ResNet
from distributed_watermark.utils.checkpoint import load_model_weights
from distributed_watermark.utils.reporting import save_json, save_rows_csv
from distributed_watermark.watermark.trigger import add_trigger, image_to_pattern
from lfe.run import ROOT
from .run import choose_strength, wsr


SOURCES = {
    10: "CIFAR10_5_7/train/ckpt_epoch_80.pth",
    100: "CIFAR100_5_28/train/ckpt_epoch_80.pth",
}
USERS = ("flower.png", "lena.png", "dog.jpg", "hellokitty.png")
SHADOWS = ("book.png", "tower.jpg")
BACKUPS = ("baby.jpg", "people1.jpg", "people2.jpg", "people3.jpg",
           "scenary1.jpg", "scenary2.jpg", "strawberry.png", "trophy.png")


def data_split(n, seed, device):
    train, test = build_datasets(f"CIFAR{n}", ROOT / "data_all", download=False)
    rng = torch.Generator().manual_seed(seed)

    def sample(dataset, size):
        ids = torch.randperm(len(dataset), generator=rng)[:size]
        x = torch.as_tensor(dataset.data)[ids].permute(0, 3, 1, 2)
        return x.to(device, torch.float32) / 255, torch.tensor(dataset.targets)[ids].to(device)

    # 生成、嵌入、专属性校准和强度选择用四段互不重叠的训练图片。
    x, y = sample(train, 1024 + 4096 + 1024 + 256 + 512)
    generation, training, calibration, validation, screening = x.split([1024, 4096, 1024, 256, 512])
    return (generation.split(32), (training, y[1024:5120]), calibration.split(32),
            validation, screening, sample(test, 1024))


def optimize(model, guide, initial, target, batches, radius, references=()):
    """第一阶段只优化目标类别。第三阶段再压低参考池中最容易误触的模型的概率。"""
    delta = initial.clone().requires_grad_()
    optimizer = torch.optim.Adam([delta], lr=0.01)
    low = (guide - radius).clamp(min=0)
    high = (guide + radius).clamp(max=1)
    for x in batches:
        q = add_trigger(x, delta)
        labels = torch.full((len(x),), target, device=x.device, dtype=torch.long)
        loss = F.cross_entropy(model(q), labels)
        if references:
            probs = [ref(q).softmax(1)[:, target] for ref in references]
            loss = loss + torch.stack(probs).amax(0).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            # 两阶段共用原引导图作为边界中心，防止连续优化累积偏移。
            delta.clamp_(low, high)
    assert torch.isfinite(delta).all() and (delta - guide).abs().max() <= radius + 1e-6
    return delta.detach()


def embed(source, training, delta, target):
    """独立微调 64 步。纯净对照和每个用户看到相同的底图与顺序。"""
    model = deepcopy(source).train().requires_grad_(True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    x, y = training
    for images, labels in zip(x.split(64), y.split(64)):
        if delta is not None:
            images, labels = images.clone(), labels.clone()
            images[:4] = add_trigger(images[:4], delta)
            labels[:4] = target
        optimizer.zero_grad()
        F.cross_entropy(model(images), labels).backward()
        optimizer.step()
    return model.eval().requires_grad_(False)


@torch.no_grad()
def accuracy(model, test):
    x, y = test
    predictions = torch.cat([model(b).argmax(1) for b in x.split(128)])
    return (predictions == y).float().mean().item()


def similarity(x, guide):
    """RGB 各通道在 7×7 邻域计算 SSIM，最后取均值。像素范围为 0 到 1。"""
    def avg(t):
        return F.avg_pool2d(t, 7, stride=1)

    a, b = avg(x), avg(guide)
    cov = avg(x * guide) - a * b
    var = avg(x.square() + guide.square()) - a.square() - b.square()
    luminance = (2 * a * b + 0.01**2) / (a.square() + b.square() + 0.01**2)
    return (luminance * (2 * cov + 0.03**2) / (var + 0.03**2)).mean().item()


def verify(models, variants, controls, target, test):
    rows, summary = [], []
    for name, patterns in variants.items():
        current = []
        for user, (delta, scale) in patterns.items():
            for label, model in {**models, **controls}.items():
                role = "owner" if label == user else "peer" if label in models else "control"
                value = wsr(model, test, delta * scale, target) if scale is not None else None
                current.append(dict(stage=name, user=user, model=label, role=role, scale=scale, wsr=value))
        rows.extend(current)
        own = [r["wsr"] for r in current if r["role"] == "owner" and r["wsr"] is not None]
        peers = [r["wsr"] for r in current if r["role"] == "peer" and r["wsr"] is not None]
        failed = len(models) - len(own)
        scores = {}
        for label in controls:
            values = [r["wsr"] for r in current if r["model"] == label and r["wsr"] is not None]
            scores[label] = mean(values) if values else None
        summary.append(dict(stage=name, failed=failed, owner=mean(own) if own else None,
                            misses=sum(v <= 0.7 for v in own), cross=mean(peers) if peers else None,
                            false_pairs=sum(v > 0.7 for v in peers), pairs=len(peers), **scores))
        print(summary[-1], flush=True)
    return rows, summary


def screen_guides(source, names, gen, screening, target, radius, out):
    """先尝试较小扰动。判定只用额外留出的 512 张训练图，测试集不参与挑选。"""
    accepted, records = {}, []
    for name in names:
        guide = image_to_pattern(ROOT / "assets/guides" / name, channels=3, image_size=32)
        guide = guide.to(screening.device)
        for limit in sorted({16 / 255, radius}):
            delta = optimize(source, guide, guide, target, gen, limit)
            response = wsr(source, screening, delta, target)
            records.append(dict(user=name, radius=round(limit * 255), wsr=response,
                                passed=response >= .70, ssim=similarity(delta, guide)))
            if response >= .70:
                accepted[name] = (guide, delta, limit)
                break
        save_rows_csv(records, out / "screen.csv")
        if len(accepted) == len(USERS) + len(SHADOWS):
            break
    if len(accepted) < len(USERS) + len(SHADOWS):
        raise RuntimeError("通过筛选的引导图不足，详见 screen.csv")
    return accepted


def run(args):
    n = args.classes
    target = 1 if n == 10 else 2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prefix = "screen" if args.screen else "eps"
    out = ROOT / "outputs/stages" / f"cifar{n}" / f"{prefix}{args.epsilon}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    source = ResNet(18, n)
    path = ROOT.parent / "DisrtributedWatermark" / "experiments" / f"CIFAR{n}" / SOURCES[n]
    load_model_weights(source, path)
    source.to(device).eval().requires_grad_(False)
    gen, train, cal, val, screening, test = data_split(n, args.seed, device)
    clean = embed(source, train, None, target)
    controls = {"source": source, "clean_ft": clean}
    acc = {k: accuracy(v, test) for k, v in controls.items()}
    test_x = test[0][:args.verify]
    radius = args.epsilon / 255
    names = SHADOWS + USERS
    if args.screen:
        accepted = screen_guides(source, names + BACKUPS, gen, screening, target, radius, out)
        names = tuple(accepted)
    # 按预先给定的候选顺序，前两份作为固定影子，其余作为用户。
    shadows = names[:len(SHADOWS)]
    save_json(dict(options=vars(args), source=path, target=target, shadow=shadows, users=names[len(shadows):],
                   device=device, torch_version=str(torch.__version__)), out / "run.json")
    print(out, acc, flush=True)

    refs = [source]
    models, generated, calibrated = {}, {}, {}
    visual = []
    for name in names:
        if args.screen:
            guide, delta, limit = accepted[name]
        else:
            guide = image_to_pattern(ROOT / "assets/guides" / name, channels=3, image_size=32).to(device)
            limit = radius
            delta = optimize(source, guide, guide, target, gen, limit)
        model = embed(source, train, delta, target)
        if name in shadows:
            refs.append(model)
            print("shadow", name, wsr(model, val, delta, target), flush=True)
            continue
        models[name] = model
        acc[name] = accuracy(model, test)
        adjusted = optimize(model, guide, delta, target, cal, limit, refs)
        s2 = choose_strength(model, val, delta, target)
        s3 = choose_strength(model, val, adjusted, target)
        generated[name] = (delta, s2)
        calibrated[name] = (adjusted, s3)
        print(name, acc[name], s2, s3, flush=True)
        variants = {"guide": guide, "free": optimize(source, guide, guide, target, gen, 1.),
                    "bounded": delta, "calibrated": adjusted}
        for kind, tensor in variants.items():
            visual.append(dict(user=name, kind=kind, ssim=similarity(tensor, guide),
                               linf=(tensor - guide).abs().max().item(),
                               source_wsr=wsr(source, test_x, tensor, target)))
        torch.save({k: v.cpu() for k, v in variants.items()}, out / (name + ".pt"))
        save_rows_csv(visual, out / "visual.csv")
    save_json(acc, out / "accuracy.json")
    torch.save(test_x[0].cpu(), out / "input.pt")
    cases = {"embedded": {u: (p, 1.) for u, (p, _) in generated.items()},
             "scale_only": generated,
             "pool": {u: (p, 1.) for u, (p, _) in calibrated.items()},
             "pool_scale": calibrated}
    rows, summary = verify(models, cases, controls, target, test_x)
    save_rows_csv(rows, out / "matrix.csv")
    save_rows_csv(summary, out / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("classes", type=int, choices=[10, 100])
    parser.add_argument("--epsilon", type=int, choices=[16, 32], default=16)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--screen", action="store_true", help="嵌入前在源模型上筛选 WSR 至少 70%% 的候选")
    parser.add_argument("--verify", type=int, default=512, choices=range(1, 1025), metavar="N")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)
