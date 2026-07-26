"""YAML 配置读取、字段校验与路径解析。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml


SUPPORTED_DATASETS = {"FMNIST", "CIFAR10", "CIFAR100"}
SUPPORTED_RESNET_DEPTHS = {18, 34, 50, 101, 152}


def _lookup(data: Dict[str, Any], dotted_key: str) -> Any:
    """按 ``a.b.c`` 形式读取嵌套字典；字段不存在时抛出 KeyError。"""

    value: Any = data
    for key in dotted_key.split("."):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(f"配置缺少字段：{dotted_key}")
        value = value[key]
    return value


@dataclass(frozen=True)
class ExperimentConfig:
    """保存原始配置及项目根目录，统一处理所有相对路径。"""

    data: Dict[str, Any]
    file_path: Path
    project_root: Path

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """读取可选字段。"""

        try:
            return _lookup(self.data, dotted_key)
        except KeyError:
            return default

    def require(self, dotted_key: str) -> Any:
        """读取必填字段。"""

        return _lookup(self.data, dotted_key)

    def path(
        self,
        dotted_key: str,
        default: Optional[str] = None,
        *,
        must_exist: bool = False,
    ) -> Path:
        """把配置路径解析为绝对路径。

        相对路径统一以项目根目录为基准，不受当前 PowerShell 目录影响。
        """

        raw = self.get(dotted_key, default)
        if raw is None or str(raw).strip() == "":
            raise ValueError(f"配置路径为空：{dotted_key}")
        result = Path(str(raw)).expanduser()
        if not result.is_absolute():
            result = self.project_root / result
        result = result.resolve()
        if must_exist and not result.exists():
            raise FileNotFoundError(f"路径不存在（{dotted_key}）：{result}")
        return result


def _validate(config: ExperimentConfig) -> None:
    """执行所有命令共享的基础校验。"""

    dataset_name = str(config.require("dataset.name")).upper()
    if dataset_name not in SUPPORTED_DATASETS:
        choices = ", ".join(sorted(SUPPORTED_DATASETS))
        raise ValueError(f"dataset.name 必须是 {choices} 之一")

    if dataset_name in {"CIFAR10", "CIFAR100"}:
        depth = int(config.get("model.depth", 18))
        if depth not in SUPPORTED_RESNET_DEPTHS:
            choices = ", ".join(str(value) for value in sorted(SUPPORTED_RESNET_DEPTHS))
            raise ValueError(f"model.depth 必须是 {choices} 之一")

    target_label = int(config.require("watermark.target_label"))
    num_classes = int(config.require("dataset.num_classes"))
    if not 0 <= target_label < num_classes:
        raise ValueError(
            f"watermark.target_label={target_label} 超出类别范围 [0, {num_classes})"
        )

    poisoned_rate = float(config.require("embedding.poisoned_rate"))
    if not 0.0 <= poisoned_rate <= 1.0:
        raise ValueError("embedding.poisoned_rate 必须位于 [0, 1]")


def load_config(path: str | Path) -> ExperimentConfig:
    """读取 YAML；默认认为配置文件位于项目 ``configs`` 目录。"""

    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"配置文件不存在：{file_path}")

    with file_path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是映射：{file_path}")

    configured_root = data.get("project", {}).get("root")
    if configured_root:
        project_root = Path(str(configured_root)).expanduser()
        if not project_root.is_absolute():
            project_root = file_path.parent / project_root
        project_root = project_root.resolve()
    else:
        project_root = file_path.parent.parent.resolve()

    config = ExperimentConfig(data=data, file_path=file_path, project_root=project_root)
    _validate(config)
    return config


def require_list(value: Any, field_name: str, *, minimum: int = 1) -> Iterable[Any]:
    """校验列表型实验字段，并给出明确错误。"""

    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError(f"{field_name} 至少需要 {minimum} 个列表元素")
    return value
