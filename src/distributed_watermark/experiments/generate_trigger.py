"""触发器生成命令。"""

from __future__ import annotations

from pathlib import Path
from typing import List

import torch

from ..config import ExperimentConfig
from ..data import build_datasets, get_dataset_spec, make_loader
from ..models import build_model
from ..utils.checkpoint import load_model_weights
from ..utils.device import select_device
from ..utils.reporting import save_json
from ..utils.reproducibility import seed_everything
from ..watermark.inversion import PixelBackdoor
from ..watermark.trigger import image_to_pattern, save_trigger


def _collect_samples(
    loader,
    *,
    source: int,
    target: int,
    num_classes: int,
    attack_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按源类别收集足够反演样本，避免一次性把整个数据集放入显存。"""

    images: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    collected = 0
    for batch_images, batch_labels in loader:
        mask = batch_labels.eq(source) if source < num_classes else batch_labels.ne(target)
        if mask.any():
            selected_images = batch_images[mask]
            selected_labels = batch_labels[mask]
            images.append(selected_images)
            labels.append(selected_labels)
            collected += selected_images.shape[0]
        if collected >= attack_size:
            break
    if not images:
        raise ValueError(f"数据集中没有 source={source} 的可用反演样本")
    return torch.cat(images, dim=0), torch.cat(labels, dim=0)


def run_generate_trigger(
    config: ExperimentConfig,
    *,
    model_override: str | Path | None = None,
) -> Path:
    """从良性/已加水印模型中反演触发器。"""

    seed = int(config.get("runtime.seed", 666))
    seed_everything(seed, bool(config.get("runtime.deterministic", True)))
    device = select_device(str(config.get("runtime.device", "auto")))
    name = str(config.require("dataset.name")).upper()
    spec = get_dataset_spec(name)
    train_dataset, _ = build_datasets(
        name,
        config.path("dataset.root", "data_all"),
        download=bool(config.get("dataset.download", True)),
    )
    loader = make_loader(
        train_dataset,
        batch_size=int(config.get("trigger.collection_batch_size", 512)),
        shuffle=True,
        num_workers=int(config.get("runtime.num_workers", 0)),
        seed=seed,
    )

    model_path = (
        Path(model_override)
        if model_override is not None
        else config.path("trigger.model_path", must_exist=True)
    )
    model_depth = int(config.get("model.depth", 18))
    model = build_model(
        name, spec.num_classes, resnet_depth=model_depth
    ).to(device)
    load_model_weights(model, model_path, strict=True)

    other_model = None
    other_model_raw = str(config.get("trigger.other_model_path", "")).strip()
    if other_model_raw:
        other_path = Path(other_model_raw)
        if not other_path.is_absolute():
            other_path = config.project_root / other_path
        other_model = build_model(
            name, spec.num_classes, resnet_depth=model_depth
        ).to(device)
        load_model_weights(other_model, other_path, strict=True)

    guide = image_to_pattern(
        config.path("trigger.guide_image", must_exist=True),
        channels=spec.channels,
        image_size=spec.image_size,
        scale=float(config.get("trigger.guide_scale", 0.5)),
    ).to(device)
    source = int(config.get("watermark.source_label", 999))
    target = int(config.require("watermark.target_label"))
    attack_size = int(config.get("trigger.attack_size", 100))
    inputs, labels = _collect_samples(
        loader,
        source=source,
        target=target,
        num_classes=spec.num_classes,
        attack_size=attack_size,
    )

    inverter = PixelBackdoor(
        model,
        other_model,
        shape=(spec.channels, spec.image_size, spec.image_size),
        device=device,
        num_classes=spec.num_classes,
        steps=int(config.get("trigger.steps", 1000)),
        batch_size=int(config.get("trigger.batch_size", 64)),
        asr_bound=float(config.get("trigger.asr_bound", 0.7)),
        init_cost=float(config.get("trigger.init_cost", 1e-6)),
        learning_rate=float(config.get("trigger.learning_rate", 0.05)),
        guide_pattern=guide,
        guide_pattern_weight_init=float(
            config.get("trigger.guide_pattern_weight_init", 1.0)
        ),
        guide_pattern_weight_final=float(
            config.get("trigger.guide_pattern_weight_final", 10.0)
        ),
        min_learning_rate=float(config.get("trigger.min_learning_rate", 1e-3)),
        augment=bool(config.get("trigger.augment", False)),
    )
    pattern, history = inverter.generate(
        (source, target),
        inputs,
        labels,
        attack_size=attack_size,
        has_other_model=bool(config.get("trigger.has_other_model", False)),
    )
    output_dir = config.path(
        "trigger.output_dir", f"outputs/{name.lower()}/trigger"
    )
    tensor_path, preview_path = save_trigger(pattern, output_dir)
    pixel_count = int(torch.count_nonzero(pattern.abs().sum(dim=0)).item())
    save_json(
        {
            "model_path": str(Path(model_path).resolve()),
            "trigger_path": tensor_path,
            "preview_path": preview_path,
            "pixel_count": pixel_count,
            "history": history,
        },
        output_dir / "metrics.json",
    )
    return tensor_path
