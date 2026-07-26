"""通过少量中毒样本微调嵌入水印。"""

from __future__ import annotations

from pathlib import Path

from ..config import ExperimentConfig
from ..data import PoisonedTrainingDataset, build_datasets, get_dataset_spec, make_loader
from ..engine import evaluate_watermark, train_classifier
from ..models import build_model
from ..utils.checkpoint import load_model_weights
from ..utils.device import select_device
from ..utils.reporting import save_json
from ..utils.reproducibility import seed_everything
from .trigger import load_trigger


def run_embed(
    config: ExperimentConfig,
    *,
    pretrain_override: str | Path | None = None,
    trigger_override: str | Path | None = None,
) -> Path:
    """载入良性模型，在中毒训练集上继续训练并保存水印模型。"""

    seed = int(config.get("runtime.seed", 666))
    seed_everything(seed, bool(config.get("runtime.deterministic", True)))
    device = select_device(str(config.get("runtime.device", "auto")))
    name = str(config.require("dataset.name")).upper()
    spec = get_dataset_spec(name)
    train_dataset, test_dataset = build_datasets(
        name,
        config.path("dataset.root", "data_all"),
        download=bool(config.get("dataset.download", True)),
    )

    trigger_path = (
        Path(trigger_override)
        if trigger_override is not None
        else config.path("embedding.trigger_path", must_exist=True)
    )
    pattern = load_trigger(
        trigger_path,
        channels=spec.channels,
        image_size=spec.image_size,
    )
    poisoned_dataset = PoisonedTrainingDataset(
        train_dataset,
        pattern,
        target_label=int(config.require("watermark.target_label")),
        poisoned_rate=float(config.require("embedding.poisoned_rate")),
        seed=seed,
    )
    batch_size = int(config.get("runtime.batch_size", 128))
    workers = int(config.get("runtime.num_workers", 0))
    train_loader = make_loader(
        poisoned_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        seed=seed,
    )
    test_loader = make_loader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        seed=seed,
    )

    model = build_model(
        name,
        spec.num_classes,
        resnet_depth=int(config.get("model.depth", 18)),
    )
    pretrain_path = (
        Path(pretrain_override)
        if pretrain_override is not None
        else config.path("embedding.pretrain", must_exist=True)
    )
    load_model_weights(model, pretrain_path, strict=True)
    output_dir = config.path(
        "embedding.output_dir", f"outputs/{name.lower()}/embedded"
    )
    last_path, history = train_classifier(
        model,
        train_loader,
        test_loader,
        device,
        output_dir=output_dir,
        epochs=int(config.get("embedding.epochs", 20)),
        learning_rate=float(config.get("embedding.learning_rate", 0.01)),
        momentum=float(config.get("embedding.momentum", 0.9)),
        weight_decay=float(config.get("embedding.weight_decay", 5e-4)),
        milestones=config.get("embedding.milestones", [5, 15]),
        gamma=float(config.get("embedding.gamma", 0.1)),
        test_interval=int(config.get("embedding.test_interval", 4)),
        save_interval=int(config.get("embedding.save_interval", 4)),
        stage_name="水印嵌入",
    )
    watermark_metrics = evaluate_watermark(
        model,
        test_loader,
        pattern,
        int(config.require("watermark.target_label")),
        device,
    )
    save_json(
        {
            "checkpoint": last_path,
            "pretrain": pretrain_path,
            "trigger": trigger_path,
            "history": history,
            "watermark": watermark_metrics,
        },
        output_dir / "metrics.json",
    )
    return last_path
