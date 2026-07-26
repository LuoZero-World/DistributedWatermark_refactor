"""像素触发器反演。

总损失严格保留原项目当前实际执行的公式，未擅自接入实验性损失项。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms

from ..utils.scheduler import GradualWarmupScheduler


class PixelBackdoor:
    """通过正负像素扰动反演目标类别触发器。"""

    def __init__(
        self,
        model: nn.Module,
        other_model: Optional[nn.Module],
        *,
        shape: Tuple[int, int, int],
        device: torch.device,
        num_classes: int,
        steps: int = 1000,
        batch_size: int = 32,
        asr_bound: float = 0.7,
        init_cost: float = 1e-6,
        learning_rate: float = 0.01,
        guide_pattern: torch.Tensor,
        guide_pattern_weight_init: float = 0.0,
        guide_pattern_weight_final: float = 10.0,
        min_learning_rate: float = 1e-3,
        clip_max: float = 1.0,
        augment: bool = False,
    ) -> None:
        self.model = model
        self.other_model = other_model
        self.input_shape = shape
        self.device = device
        self.num_classes = num_classes
        self.steps = steps
        self.batch_size = batch_size
        self.asr_bound = asr_bound
        self.init_cost = init_cost
        self.learning_rate = learning_rate
        self.guide_pattern = guide_pattern.to(device) * clip_max
        self.warmup_steps = steps // 10
        self.min_learning_rate = min_learning_rate
        self.clip_max = clip_max
        self.augment = augment
        self.guide_pattern_weight_init = guide_pattern_weight_init
        self.guide_pattern_weight_step = (
            guide_pattern_weight_final - guide_pattern_weight_init
        ) / steps

        self.epsilon = 1e-7
        self.patience = 10
        self.cost_multiplier_up = 1.3
        self.cost_multiplier_down = 1.3**1.3
        if augment:
            self.transform = transforms.Compose(
                [
                    transforms.RandomRotation(1),
                    transforms.RandomResizedCrop(
                        self.input_shape[1], scale=(0.99, 1.0)
                    ),
                ]
            )

    def generate(
        self,
        pair: Tuple[int, int],
        inputs: torch.Tensor,
        labels: torch.Tensor,
        *,
        attack_size: int = 100,
        has_other_model: bool = False,
    ) -> tuple[torch.Tensor, List[Dict[str, float]]]:
        """运行旧公式反演并返回最佳触发器及训练历史。"""

        source, target = pair
        pattern_best = torch.zeros(self.input_shape, device=self.device)
        reg_best = float("inf")
        pixel_best = float("inf")
        cost = self.init_cost
        cost_up_counter = 0
        cost_down_counter = 0

        positive_init = np.random.random(self.input_shape) * self.clip_max
        negative_init = np.random.random(self.input_shape) * self.clip_max
        pattern_pos_tensor = torch.tensor(
            np.clip(positive_init, 0.0, self.clip_max) / self.clip_max,
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        pattern_neg_tensor = torch.tensor(
            np.clip(negative_init, 0.0, self.clip_max) / self.clip_max,
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )

        if source < self.num_classes:
            selected = torch.where(labels == source)[0]
        else:
            selected = torch.where(labels != target)[0]
        if selected.numel() == 0:
            raise ValueError(f"找不到 source={source} 对应的反演样本")
        if selected.numel() > attack_size:
            order = torch.randperm(selected.numel())[:attack_size]
            selected = selected[order]
        inputs = inputs[selected].to(self.device)
        target_labels = torch.full(
            (inputs.shape[0],), target, dtype=torch.long, device=self.device
        )
        batch_size = min(self.batch_size, inputs.shape[0])

        criterion = nn.CrossEntropyLoss(reduction="none")
        optimizer = torch.optim.Adam(
            [pattern_pos_tensor, pattern_neg_tensor],
            lr=self.learning_rate,
            betas=(0.5, 0.9),
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.steps - self.warmup_steps),
            eta_min=self.min_learning_rate,
        )
        scheduler = GradualWarmupScheduler(
            optimizer,
            multiplier=2.0,
            warm_epoch=self.warmup_steps,
            after_scheduler=cosine,
        )

        self.model.eval()
        if self.other_model is not None:
            self.other_model.eval()
        guide_pattern_weight = self.guide_pattern_weight_init
        history: List[Dict[str, float]] = []

        for step in range(self.steps):
            # 历史兼容：该权重仍递增并记录，但旧总损失没有乘它。
            guide_pattern_weight += self.guide_pattern_weight_step
            permutation = torch.randperm(inputs.shape[0], device=self.device)
            inputs = inputs[permutation]
            target_labels = target_labels[permutation]

            loss_ce_values: List[float] = []
            loss_reg_values: List[float] = []
            loss_diff_values: List[float] = []
            loss_other_values: List[float] = []
            loss_values: List[float] = []
            accuracy_values: List[float] = []

            batch_count = inputs.shape[0] // batch_size
            for batch_index in range(batch_count):
                start = batch_index * batch_size
                end = start + batch_size
                image_batch = inputs[start:end]
                label_batch = target_labels[start:end]

                pattern_pos = torch.clamp(
                    pattern_pos_tensor * self.clip_max, 0.0, self.clip_max
                )
                pattern_neg = -torch.clamp(
                    pattern_neg_tensor * self.clip_max, 0.0, self.clip_max
                )
                adversarial = torch.clamp(
                    image_batch + pattern_pos + pattern_neg,
                    0.0,
                    self.clip_max,
                )
                guide_target = torch.clamp(
                    image_batch + self.guide_pattern, 0.0, self.clip_max
                )
                loss_diff = (
                    functional.mse_loss(adversarial, guide_target) * 256
                )
                if self.augment:
                    adversarial = self.transform(adversarial)

                optimizer.zero_grad()
                output = self.model(adversarial)
                prediction = output.argmax(dim=1)
                accuracy = prediction.eq(label_batch).float().mean().item()
                loss_ce = criterion(output, label_batch)

                if has_other_model and self.other_model is not None:
                    other_output = self.other_model(adversarial)
                    probabilities = torch.softmax(other_output, dim=1)
                    loss_other = probabilities.gather(
                        1, label_batch.unsqueeze(1)
                    ).sum()
                else:
                    loss_other = torch.tensor(0.0, device=self.device)

                reg_pos = torch.max(
                    torch.tanh(pattern_pos_tensor / 10) / (2 - self.epsilon) + 0.5,
                    dim=0,
                )[0]
                reg_neg = torch.max(
                    torch.tanh(pattern_neg_tensor / 10) / (2 - self.epsilon) + 0.5,
                    dim=0,
                )[0]
                loss_reg = torch.sum(reg_pos) + torch.sum(reg_neg)

                # 历史兼容公式：cost、loss_other、guide_pattern_weight 不进入总损失。
                loss = loss_ce.mean() * 10 + loss_diff + loss_reg
                loss.backward()
                optimizer.step()
                # 历史兼容：按 batch 更新，而不是按外层 step 更新。
                scheduler.step()

                loss_ce_values.extend(loss_ce.detach().cpu().tolist())
                loss_reg_values.append(loss_reg.item())
                loss_diff_values.append(loss_diff.item())
                loss_other_values.append(loss_other.item())
                loss_values.append(loss.item())
                accuracy_values.append(accuracy)

            avg_ce = float(np.mean(loss_ce_values))
            avg_reg = float(np.mean(loss_reg_values))
            avg_diff = float(np.mean(loss_diff_values))
            avg_other = float(np.mean(loss_other_values))
            avg_loss = float(np.mean(loss_values))
            avg_accuracy = float(np.mean(accuracy_values))

            threshold = self.clip_max / 255.0
            pattern_pos_current = pattern_pos.detach().clone()
            pattern_neg_current = pattern_neg.detach().clone()
            pattern_pos_current[
                (pattern_pos_current < threshold)
                & (pattern_pos_current > -threshold)
            ] = 0
            pattern_neg_current[
                (pattern_neg_current < threshold)
                & (pattern_neg_current > -threshold)
            ] = 0
            pattern_current = pattern_pos_current + pattern_neg_current
            pixel_current = int(
                np.count_nonzero(
                    np.sum(np.abs(pattern_current.cpu().numpy()), axis=0)
                )
            )

            if (
                avg_accuracy >= self.asr_bound
                and avg_reg < reg_best
                and pixel_current < pixel_best
            ):
                reg_best = avg_reg
                pixel_best = pixel_current
                pattern_pos_best = pattern_pos.detach().clone()
                pattern_pos_best[pattern_pos_best < threshold] = 0
                with torch.no_grad():
                    pattern_pos_tensor.copy_(pattern_pos_best / self.clip_max)
                pattern_neg_best = pattern_neg.detach().clone()
                pattern_neg_best[pattern_neg_best > -threshold] = 0
                with torch.no_grad():
                    pattern_neg_tensor.copy_(-pattern_neg_best / self.clip_max)
                pattern_best = pattern_pos_best + pattern_neg_best

            if avg_accuracy >= self.asr_bound:
                cost_up_counter += 1
                cost_down_counter = 0
            else:
                cost_up_counter = 0
                cost_down_counter += 1
            if cost_up_counter >= self.patience:
                cost_up_counter = 0
                cost = self.init_cost if cost == 0 else cost * self.cost_multiplier_up
            elif cost_down_counter >= self.patience:
                cost_down_counter = 0
                cost /= self.cost_multiplier_down

            row = {
                "step": float(step),
                "attack_success_rate": avg_accuracy,
                "loss": avg_loss,
                "loss_ce": avg_ce,
                "loss_reg": avg_reg,
                "loss_diff": avg_diff,
                "loss_other": avg_other,
                "cost": cost,
                "guide_pattern_weight": guide_pattern_weight,
                "best_pixel_count": pixel_best,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history.append(row)
            if step % 10 == 0:
                print(
                    f"[触发器反演] step={step}/{self.steps} "
                    f"asr={avg_accuracy:.4f} loss={avg_loss:.4f} "
                    f"best_pixels={pixel_best}"
                )

        return pattern_best.detach(), history

