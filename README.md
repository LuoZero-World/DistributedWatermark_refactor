# DistributedWatermark Refactor

这是对原模型水印实验项目的最小化重写。新项目保留真正参与论文主流程的功能，并删除原
`core/`、`utils/` 中没有被该流程调用的大量攻击、模型和数据混合代码。

## 实验流程

```text
良性模型训练
    ↓
像素触发器反演
    ↓
少量中毒样本微调嵌入水印
    ├── 干净准确率 / legacy WSR / strict ASR / 误触率
    ├── 知识蒸馏（模型窃取）
    ├── 参数平均 / BasicBlock 拼接合谋
    └── 全局幅值剪枝 / 均匀量化
```

支持 FashionMNIST、CIFAR-10 和 CIFAR-100。FashionMNIST 使用旧
`FMNISTNetwork`，CIFAR 使用旧 ResNet-18，参数层级名保持不变，可严格加载原项目纯
`state_dict` 格式的 `.pth` 文件。

## 目录结构

```text
DistributedWatermark_refactor/
├── assets/                       # 引导图和旧触发器小型素材
├── configs/                      # 三个数据集的完整 YAML 配置
├── data_all/                     # 数据集（已被 .gitignore 排除）
├── outputs/                      # 新实验产物（运行后生成）
├── scripts/run_pipeline.ps1      # 一键主流程
├── src/distributed_watermark/
│   ├── models/                   # 兼容旧权重的模型
│   ├── watermark/                # 触发器反演、保存与水印嵌入
│   ├── experiments/              # 训练、蒸馏、评估、合谋、压缩
│   ├── utils/                    # 检查点、随机种子、报告等
│   ├── cli.py                    # 统一命令行入口
│   ├── config.py                 # YAML 与路径校验
│   ├── data.py                   # 数据集和中毒训练集
│   └── engine.py                 # 通用训练、评估循环
└── tests/                        # 无需下载数据集的单元测试
```

## 安装

建议继续使用原项目的 PyTorch Conda 环境：

```powershell
conda activate pytorch
cd D:\Python\VScode_proj_python\DistributedWatermark_refactor
python -m pip install -e .[dev]
```

`requirements.txt` 不固定 CUDA 构建号；如果需要重装 PyTorch，请按机器 CUDA 版本选择
对应安装包。

## 统一命令

以下以 FashionMNIST 为例：

```powershell
python -m distributed_watermark train --config configs/fmnist.yaml
python -m distributed_watermark generate-trigger --config configs/fmnist.yaml
python -m distributed_watermark embed --config configs/fmnist.yaml
python -m distributed_watermark distill --config configs/fmnist.yaml
python -m distributed_watermark evaluate --config configs/fmnist.yaml
python -m distributed_watermark collusion --config configs/fmnist.yaml
python -m distributed_watermark compression --config configs/fmnist.yaml
```

一键执行“良性训练→触发器→嵌入→蒸馏→教师/学生评估”：

```powershell
.\scripts\run_pipeline.ps1 -Dataset fmnist
```

合谋实验需要先在 YAML 的 `collusion.model_paths` 和
`collusion.trigger_paths` 中按相同顺序填写至少两位参与者。`average` 对三个数据集均
可用；`block` 依赖 ResNet 的 `layer1.0.*` 等键，只适用于 CIFAR-10/100。

## 指标口径

- `clean_accuracy`：无触发器测试集 Top-1 准确率。
- `legacy_wsr`：对整个测试集加触发器并以目标类别计算成功率，与旧项目直接可比。
- `strict_asr`：排除原标签本来就是目标类别的样本后计算成功率。
- `false_trigger_rate`：在指定其他模型上测得的 `strict_asr`。
- 合谋检测率：参与者触发器中 `legacy_wsr` 达到配置阈值的比例。

所有评估写出 UTF-8 JSON；需要对比多组配置的实验同时写出 CSV。

## 与旧代码的对应关系

| 旧入口 | 新模块/命令 |
| --- | --- |
| `exp3.py` 中的良性训练 | `train` |
| `inversion.py` + `trigger_generation.py` | `generate-trigger` |
| `attack_blended.py` | `embed` |
| `model_distillation.py` | `distill` |
| `exp2.py` | `evaluate` |
| `exp4.py` / `exp4_1.py` | `collusion` |
| `exp5.py` | `compression` |

## 历史兼容说明

触发器反演的总损失按用户要求保留旧实现：

```text
loss = 10 * cross_entropy + 256 * guide_mse + pixel_regularization
```

旧代码会计算并记录动态 `cost`、其他模型误触损失和递增引导权重，但没有把它们加入总
损失；新代码保留这一事实并加了中文注释。学习率调度器仍按每个 batch 更新，不改成按外层
step 更新。这样不会把未经重新验证的“修复”混入已有实验口径。

新触发器同时保存：

- `trigger.pt`：实验使用的精确张量，可保留负像素；
- `trigger_preview.png`：仅供观察，负像素会被截断。

旧 PNG 触发器仍能直接加载。新模型检查点保存为纯 `state_dict`，旧项目也能读取。

## 复用历史权重

历史 `experiments/` 没有复制到新项目。可在 YAML 中填写绝对路径，例如：

```yaml
evaluation:
  model_path: D:\Python\VScode_proj_python\DisrtributedWatermark\experiments\...\ckpt_epoch_40.pth
  trigger_path: assets\triggers\pattern.png
```

所有相对路径均以项目根目录为基准，而不是 PowerShell 当前目录。

## 测试

```powershell
python -m pytest
```

单元测试覆盖模型键名与前向形状、触发器叠加、中毒样本选择、检查点加载、合谋和压缩。
完整训练需要 GPU，未纳入快速测试。

