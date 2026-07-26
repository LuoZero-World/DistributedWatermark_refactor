"""知识蒸馏/模型窃取实验。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as functional
from torch import nn

from ..config import ExperimentConfig
from ..data import build_datasets, get_dataset_spec, make_loader
from ..engine import evaluate_clean
from ..models import build_model
from ..utils.checkpoint import load_model_weights, save_model_weights
from ..utils.device import select_device
from ..utils.reporting import save_json
from ..utils.reproducibility import seed_everything


def run_distillation(
    config: ExperimentConfig,
    *,
    teacher_override: str | Path | None = None,
) -> Path:
    """使用教师软标签与真实硬标签共同训练同结构学生模型。"""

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
    batch_size = int(config.get("distillation.batch_size", 128))
    workers = int(config.get("runtime.num_workers", 0))
    train_loader = make_loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        seed=seed,
        drop_last=True,
    )
    test_loader = make_loader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        seed=seed,
    )

    teacher_path = (
        Path(teacher_override)
        if teacher_override is not None
        else config.path("distillation.teacher_path", must_exist=True)
    )
    model_depth = int(config.get("model.depth", 18))
    teacher = build_model(
        name, spec.num_classes, resnet_depth=model_depth
    ).to(device)
    student = build_model(
        name, spec.num_classes, resnet_depth=model_depth
    ).to(device)
    load_model_weights(teacher, teacher_path, strict=True)
    teacher.eval()

    temperature = float(config.get("distillation.temperature", 7.0))
    alpha = float(config.get("distillation.alpha", 0.7))
    epochs = int(config.get("distillation.epochs", 50))
    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=float(config.get("distillation.learning_rate", 1e-3)),
    )
    divergence = nn.KLDivLoss(reduction="batchmean")
    output_dir = config.path(
        "distillation.output_dir", f"outputs/{name.lower()}/distillation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, float]] = []
    best_accuracy = -1.0

    for epoch in range(1, epochs + 1):
        student.train()
        loss_sum = 0.0
        sample_count = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad():
                teacher_logits = teacher(images)
            student_logits = student(images)
            soft_loss = divergence(
                functional.log_softmax(student_logits / temperature, dim=1),
                functional.softmax(teacher_logits / temperature, dim=1),
            )
            hard_loss = functional.cross_entropy(student_logits, labels)
            loss = (
                alpha * soft_loss * (temperature**2)
                + (1.0 - alpha) * hard_loss
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            sample_count += labels.size(0)

        metrics = evaluate_clean(student, test_loader, device)
        row = {
            "epoch": float(epoch),
            "train_loss": loss_sum / sample_count,
            **metrics,
        }
        history.append(row)
        print(
            f"[知识蒸馏] epoch {epoch}/{epochs} "
            f"loss={row['train_loss']:.4f} test_acc={metrics['clean_accuracy']:.4f}"
        )

        # 按用户要求不使用验证集，最佳模型沿用测试准确率口径。
        if metrics["clean_accuracy"] > best_accuracy:
            best_accuracy = metrics["clean_accuracy"]
            save_model_weights(
                student,
                output_dir / "best.pth",
                {"epoch": epoch, "test_accuracy": best_accuracy},
            )
        save_interval = int(config.get("distillation.save_interval", 10))
        if epoch % save_interval == 0:
            save_model_weights(
                student,
                output_dir / f"ckpt_epoch_{epoch}.pth",
                {"epoch": epoch, "test_accuracy": metrics["clean_accuracy"]},
            )

    last_path = save_model_weights(
        student,
        output_dir / "last.pth",
        {"epoch": epochs, "test_accuracy": history[-1]["clean_accuracy"]},
    )
    save_json(
        {
            "teacher_path": str(Path(teacher_path).resolve()),
            "last_checkpoint": last_path,
            "best_checkpoint": output_dir / "best.pth",
            "history": history,
        },
        output_dir / "metrics.json",
    )
    return last_path
