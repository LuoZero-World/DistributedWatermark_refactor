"""良性模型训练入口。"""

from __future__ import annotations

from pathlib import Path

from ..config import ExperimentConfig
from ..data import build_datasets, make_loader
from ..engine import train_classifier
from ..models import build_model
from ..utils.checkpoint import load_model_weights
from ..utils.device import select_device
from ..utils.reporting import save_json
from ..utils.reproducibility import seed_everything


def run_train(config: ExperimentConfig) -> Path:
    """训练良性模型并返回 ``last.pth`` 路径。"""

    seed = int(config.get("runtime.seed", 666))
    seed_everything(seed, bool(config.get("runtime.deterministic", True)))
    device = select_device(str(config.get("runtime.device", "auto")))
    name = str(config.require("dataset.name")).upper()
    num_classes = int(config.require("dataset.num_classes"))
    train_dataset, test_dataset = build_datasets(
        name,
        config.path("dataset.root", "data_all"),
        download=bool(config.get("dataset.download", True)),
    )
    batch_size = int(config.get("runtime.batch_size", 128))
    workers = int(config.get("runtime.num_workers", 0))
    train_loader = make_loader(
        train_dataset,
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
        num_classes,
        resnet_depth=int(config.get("model.depth", 18)),
    )
    pretrain = str(config.get("train.pretrain", "")).strip()
    if pretrain:
        pretrain_path = Path(pretrain)
        if not pretrain_path.is_absolute():
            pretrain_path = config.project_root / pretrain_path
        load_model_weights(model, pretrain_path, strict=True)

    output_dir = config.path(
        "train.output_dir", f"outputs/{name.lower()}/benign"
    )
    last_path, history = train_classifier(
        model,
        train_loader,
        test_loader,
        device,
        output_dir=output_dir,
        epochs=int(config.get("train.epochs", 50)),
        learning_rate=float(config.get("train.learning_rate", 0.1)),
        momentum=float(config.get("train.momentum", 0.9)),
        weight_decay=float(config.get("train.weight_decay", 5e-4)),
        milestones=config.get("train.milestones", [15, 30, 45]),
        gamma=float(config.get("train.gamma", 0.1)),
        test_interval=int(config.get("train.test_interval", 10)),
        save_interval=int(config.get("train.save_interval", 10)),
        stage_name="良性训练",
    )
    save_json({"checkpoint": last_path, "history": history}, output_dir / "metrics.json")
    return last_path
