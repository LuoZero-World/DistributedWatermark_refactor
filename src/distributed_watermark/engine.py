"""训练循环与统一评估指标。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader

from .utils.checkpoint import save_model_weights
from .watermark.trigger import add_trigger


def evaluate_clean(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """计算干净测试集 Top-1、Top-5 与平均交叉熵。"""

    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total = 0
    correct1 = 0
    correct5 = 0
    loss_sum = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss_sum += criterion(logits, labels).item()
            total += labels.size(0)
            correct1 += logits.argmax(dim=1).eq(labels).sum().item()
            top_count = min(5, logits.size(1))
            correct5 += (
                logits.topk(top_count, dim=1).indices.eq(labels[:, None]).any(dim=1).sum().item()
            )
    if total == 0:
        raise ValueError("测试 DataLoader 为空")
    return {
        "clean_accuracy": correct1 / total,
        "clean_top5": correct5 / total,
        "clean_loss": loss_sum / total,
        "sample_count": float(total),
    }


def evaluate_watermark(
    model: nn.Module,
    loader: DataLoader,
    pattern: torch.Tensor,
    target_label: int,
    device: torch.device,
) -> Dict[str, float]:
    """同时计算旧 WSR 与排除目标类样本的严格 ASR。"""

    model.eval()
    legacy_correct = 0
    legacy_total = 0
    strict_correct = 0
    strict_total = 0
    with torch.no_grad():
        for images, original_labels in loader:
            images = add_trigger(images.to(device, non_blocking=True), pattern)
            original_labels = original_labels.to(device, non_blocking=True)
            predictions = model(images).argmax(dim=1)
            is_target = predictions.eq(target_label)
            legacy_correct += is_target.sum().item()
            legacy_total += predictions.numel()

            strict_mask = original_labels.ne(target_label)
            strict_correct += (is_target & strict_mask).sum().item()
            strict_total += strict_mask.sum().item()
    if legacy_total == 0 or strict_total == 0:
        raise ValueError("无法计算水印指标：测试样本为空或没有非目标类样本")
    return {
        "legacy_wsr": legacy_correct / legacy_total,
        "strict_asr": strict_correct / strict_total,
        "triggered_sample_count": float(legacy_total),
        "strict_sample_count": float(strict_total),
    }


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    *,
    output_dir: str | Path,
    epochs: int,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
    milestones: Iterable[int],
    gamma: float,
    test_interval: int,
    save_interval: int,
    stage_name: str,
) -> tuple[Path, List[Dict[str, float]]]:
    """训练分类器；不划分验证集，按约定直接记录测试集表现。"""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    scheduler = MultiStepLR(optimizer, milestones=list(milestones), gamma=gamma)
    criterion = nn.CrossEntropyLoss()
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        started_at = time.time()
        model.train()
        total = 0
        correct = 0
        loss_sum = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total += labels.size(0)
            correct += logits.argmax(dim=1).eq(labels).sum().item()
            loss_sum += loss.item() * labels.size(0)
        scheduler.step()

        row: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": loss_sum / total,
            "train_accuracy": correct / total,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started_at,
        }
        if epoch % test_interval == 0 or epoch == epochs:
            row.update(evaluate_clean(model, test_loader, device))
        history.append(row)
        print(
            f"[{stage_name}] epoch {epoch}/{epochs} "
            f"loss={row['train_loss']:.4f} acc={row['train_accuracy']:.4f}"
        )

        if epoch % save_interval == 0:
            save_model_weights(
                model,
                destination / f"ckpt_epoch_{epoch}.pth",
                {"stage": stage_name, "epoch": epoch},
            )

    last_path = save_model_weights(
        model,
        destination / "last.pth",
        {"stage": stage_name, "epoch": epochs},
    )
    return last_path, history

