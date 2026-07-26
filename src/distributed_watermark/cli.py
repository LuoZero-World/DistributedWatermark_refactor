"""统一命令行入口。"""

from __future__ import annotations

import argparse
import traceback
from pathlib import Path
from typing import Callable, Optional

from .config import ExperimentConfig, load_config
from .experiments.collusion import run_collusion
from .experiments.compression import run_compression
from .experiments.distillation import run_distillation
from .experiments.evaluate import evaluate_checkpoint, run_evaluate
from .experiments.generate_trigger import run_generate_trigger
from .experiments.train import run_train
from .utils.reporting import save_json
from .watermark.embedding import run_embed


COMMAND_HELP = {
    "train": "训练良性基线模型",
    "generate-trigger": "反演并保存触发器",
    "embed": "微调嵌入水印",
    "distill": "执行知识蒸馏/模型窃取",
    "evaluate": "评估干净准确率、WSR、ASR 与误触",
    "collusion": "执行参数平均或 BasicBlock 拼接合谋",
    "compression": "执行剪枝与均匀量化实验",
    "pipeline": "依次执行单模型端到端主流程",
}


def build_parser() -> argparse.ArgumentParser:
    """构造子命令解析器。"""

    parser = argparse.ArgumentParser(
        prog="distributed-watermark",
        description="模型水印训练、攻击与验证统一入口",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="发生错误时打印完整堆栈",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMAND_HELP.items():
        command_parser = subparsers.add_parser(name, help=help_text)
        command_parser.add_argument(
            "--config",
            required=True,
            help="YAML 配置文件路径",
        )
    return parser


def run_pipeline(config: ExperimentConfig) -> Path:
    """执行基线训练→触发器→嵌入→蒸馏→双模型评估。"""

    print("==> 1/5 训练良性模型")
    benign_path = run_train(config)
    print("==> 2/5 生成触发器")
    trigger_path = run_generate_trigger(config, model_override=benign_path)
    print("==> 3/5 微调嵌入水印")
    embedded_path = run_embed(
        config,
        pretrain_override=benign_path,
        trigger_override=trigger_path,
    )
    print("==> 4/5 蒸馏水印模型")
    student_path = run_distillation(config, teacher_override=embedded_path)
    print("==> 5/5 评估教师模型和学生模型")
    benign_metrics = evaluate_checkpoint(config, benign_path, trigger_path)
    teacher_metrics = evaluate_checkpoint(config, embedded_path, trigger_path)
    student_metrics = evaluate_checkpoint(config, student_path, trigger_path)

    name = str(config.require("dataset.name")).lower()
    output_path = config.path(
        "pipeline.report_path",
        f"outputs/{name}/pipeline/report.json",
    )
    save_json(
        {
            "benign_checkpoint": benign_path,
            "trigger_path": trigger_path,
            "embedded_checkpoint": embedded_path,
            "student_checkpoint": student_path,
            "benign_metrics": benign_metrics,
            "embedded_metrics": teacher_metrics,
            "student_metrics": student_metrics,
        },
        output_path,
    )
    return output_path


def dispatch(command: str, config: ExperimentConfig):
    """把命令映射到对应实验函数。"""

    handlers: dict[str, Callable[[ExperimentConfig], object]] = {
        "train": run_train,
        "generate-trigger": run_generate_trigger,
        "embed": run_embed,
        "distill": run_distillation,
        "evaluate": run_evaluate,
        "collusion": run_collusion,
        "compression": run_compression,
        "pipeline": run_pipeline,
    }
    return handlers[command](config)


def main(argv: Optional[list[str]] = None) -> None:
    """命令行主函数，默认只显示简洁中文错误。"""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        result = dispatch(args.command, config)
        if result is not None:
            print(f"完成：{result}")
    except Exception as error:
        if args.debug:
            traceback.print_exc()
        parser.exit(1, f"错误：{error}\n")
