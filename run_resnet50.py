"""直接运行 CIFAR-10/CIFAR-100 的 ResNet-50 实验。

示例：
    python run_resnet50.py --dataset cifar10 --command train
    python run_resnet50.py --dataset cifar10 --command pipeline
    python run_resnet50.py --dataset cifar100 --command pipeline
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from distributed_watermark.cli import dispatch  # noqa: E402
from distributed_watermark.config import load_config  # noqa: E402


COMMANDS = (
    "train",
    "generate-trigger",
    "embed",
    "distill",
    "evaluate",
    "collusion",
    "compression",
    "pipeline",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行 CIFAR-10/CIFAR-100 ResNet-50 水印实验"
    )
    parser.add_argument(
        "--dataset",
        choices=("cifar10", "cifar100"),
        default="cifar10",
        help="实验数据集，默认 cifar10",
    )
    parser.add_argument(
        "--command",
        choices=COMMANDS,
        default="pipeline",
        help="实验阶段，默认执行完整 pipeline",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = PROJECT_ROOT / "configs" / f"{args.dataset}_resnet50.yaml"
    config = load_config(config_path)

    print(f"项目目录：{PROJECT_ROOT}")
    print(f"配置文件：{config_path}")
    print(f"数据集：{config.require('dataset.name')}")
    print(f"模型：ResNet-{config.require('model.depth')}")
    print(f"命令：{args.command}")

    result = dispatch(args.command, config)
    if result is not None:
        print(f"完成：{result}")


if __name__ == "__main__":
    main()
