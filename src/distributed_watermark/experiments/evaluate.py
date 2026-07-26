"""模型干净准确率、水印成功率与误触率评估。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from ..config import ExperimentConfig
from ..data import build_datasets, get_dataset_spec, make_loader
from ..engine import evaluate_clean, evaluate_watermark
from ..models import build_model
from ..utils.checkpoint import load_model_weights
from ..utils.device import select_device
from ..utils.reporting import save_json, save_rows_csv
from ..utils.reproducibility import seed_everything
from ..watermark.trigger import load_trigger


def evaluate_checkpoint(
    config: ExperimentConfig,
    model_path: str | Path,
    trigger_path: str | Path,
) -> Dict[str, float]:
    """评估单个模型和单个触发器。"""

    seed = int(config.get("runtime.seed", 666))
    device = select_device(str(config.get("runtime.device", "auto")))
    name = str(config.require("dataset.name")).upper()
    spec = get_dataset_spec(name)
    _, test_dataset = build_datasets(
        name,
        config.path("dataset.root", "data_all"),
        download=bool(config.get("dataset.download", True)),
    )
    loader = make_loader(
        test_dataset,
        batch_size=int(config.get("runtime.batch_size", 128)),
        shuffle=False,
        num_workers=int(config.get("runtime.num_workers", 0)),
        seed=seed,
    )
    model = build_model(
        name,
        spec.num_classes,
        resnet_depth=int(config.get("model.depth", 18)),
    )
    load_model_weights(model, model_path, strict=True)
    model.to(device)
    pattern = load_trigger(
        trigger_path,
        channels=spec.channels,
        image_size=spec.image_size,
    )
    metrics = evaluate_clean(model, loader, device)
    metrics.update(
        evaluate_watermark(
            model,
            loader,
            pattern,
            int(config.require("watermark.target_label")),
            device,
        )
    )
    return metrics


def run_evaluate(
    config: ExperimentConfig,
    *,
    model_override: str | Path | None = None,
    trigger_override: str | Path | None = None,
) -> Dict[str, object]:
    """执行主模型评估，并可选测试触发器在其他模型上的误触。"""

    seed_everything(
        int(config.get("runtime.seed", 666)),
        bool(config.get("runtime.deterministic", True)),
    )
    model_path = (
        Path(model_override)
        if model_override is not None
        else config.path("evaluation.model_path", must_exist=True)
    )
    trigger_path = (
        Path(trigger_override)
        if trigger_override is not None
        else config.path("evaluation.trigger_path", must_exist=True)
    )
    main_metrics = evaluate_checkpoint(config, model_path, trigger_path)
    false_trigger_rows: List[Dict[str, object]] = []
    for raw_path in config.get("evaluation.false_trigger_model_paths", []):
        other_path = Path(str(raw_path))
        if not other_path.is_absolute():
            other_path = config.project_root / other_path
        metrics = evaluate_checkpoint(config, other_path, trigger_path)
        false_trigger_rows.append(
            {
                "model_path": str(other_path.resolve()),
                "false_trigger_rate": metrics["strict_asr"],
                "legacy_false_trigger_rate": metrics["legacy_wsr"],
            }
        )

    output_dir = config.path(
        "evaluation.output_dir",
        f"outputs/{str(config.require('dataset.name')).lower()}/evaluation",
    )
    report: Dict[str, object] = {
        "model_path": str(Path(model_path).resolve()),
        "trigger_path": str(Path(trigger_path).resolve()),
        "metrics": main_metrics,
        "false_trigger_models": false_trigger_rows,
    }
    save_json(report, output_dir / "metrics.json")
    if false_trigger_rows:
        save_rows_csv(false_trigger_rows, output_dir / "false_trigger_rates.csv")
    print(
        f"clean={main_metrics['clean_accuracy']:.4f} "
        f"legacy_wsr={main_metrics['legacy_wsr']:.4f} "
        f"strict_asr={main_metrics['strict_asr']:.4f}"
    )
    return report
