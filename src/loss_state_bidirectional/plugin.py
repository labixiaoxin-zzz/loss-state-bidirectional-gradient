"""
Loss 状态触发的非对称双向梯度调节插件
====================================
核心流程：
1. Stage 1：正常使用 BCE，监测 Epoch 平均 Loss。
2. Stage 2：根据上一 Epoch 的平均 Loss 生成动态阈值，
   对 Batch 内每个样本分别计算双向梯度调节权重。
3. Stage 3：关闭插件，恢复标准 BCE。

使用方式：
- 每个 Batch：loss = plugin(logits, labels)
- 反向传播后直接 optimizer.step()，不再调用梯度裁剪接口
- 每个 Epoch 结束：plugin.end_epoch()

注意：这里统计的始终是原始 BCE，而不是加权后的代理 Loss。

Stage 2 的代理 Loss 构造：
- 低于阈值（L_i < T_e）：
    w_low = (T_e - L_i) / T_e
    代理项 = w_low * (T_e - L_i)
    梯度方向为 -w_low * ∂L_i/∂θ，即逐样本梯度反转。
- 高于阈值（L_i > T_e）：
    x = (L_i - T_e) / T_e
    w_high = 2 * (1 - exp(-k * x))
    代理项 = w_high * L_i
    梯度方向保持正常优化方向。

阈值下限：
- T_e = max(mean_loss / 2.0, min_threshold)，默认 min_threshold=0.1。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LossStateBidirectionalPlugin(nn.Module):
    """Three-stage, epoch-state-driven, per-sample BCE gradient plugin."""

    STAGE1 = "stage1"
    STAGE2 = "stage2"
    STAGE3 = "stage3"

    def __init__(
        self,
        *,
        l_on: float,
        delta_on: float,
        k_on: int = 1,
        l_off: float,
        v_off: float,
        k_off: int = 1,
        k: float = 5.0,
        pos_weight: Optional[torch.Tensor] = None,
        eps: float = 1e-12,
        min_threshold: float = 0.1,   # <-- 新增：阈值下限，默认 0.1
    ) -> None:
        super().__init__()

        if k_on < 1 or k_off < 1:
            raise ValueError("k_on and k_off must be >= 1.")
        if k <= 0:
            raise ValueError("k must be > 0.")
        if min_threshold <= 0:
            raise ValueError("min_threshold must be > 0.")

        self.l_on = float(l_on)
        self.delta_on = float(delta_on)
        self.k_on = int(k_on)
        self.l_off = float(l_off)
        self.v_off = float(v_off)
        self.k_off = int(k_off)
        self.k = float(k)
        self.eps = float(eps)
        self.min_threshold = float(min_threshold)   # <-- 新增

        if pos_weight is None:
            self.register_buffer("pos_weight", None)
        else:
            self.register_buffer("pos_weight", pos_weight.detach().clone())

        # -------------------- 需要随 checkpoint 保存的训练状态 --------------------
        self.stage = self.STAGE1
        self.epoch_index = 0
        self.previous_epoch_mean: Optional[float] = None
        self.threshold: Optional[float] = None
        self.on_streak = 0
        self.off_streak = 0

        # -------------------- 当前 Epoch 的临时统计量 --------------------
        self._epoch_loss_sum = 0.0
        self._epoch_loss_sq_sum = 0.0
        self._epoch_sample_count = 0
        self._epoch_batch_count = 0

        # 最近一个 Stage 2 Batch 的诊断信息。
        self.last_weight_min: Optional[float] = None
        self.last_weight_max: Optional[float] = None
        self.last_weight_mean: Optional[float] = None
        self.last_low_ratio: Optional[float] = None
        self.last_high_ratio: Optional[float] = None

    # <-- 新增：统一阈值计算，保证 >= min_threshold
    def _compute_threshold(self, mean_loss: float) -> float:
        return max(mean_loss / 2.0, self.min_threshold)

    def _per_sample_bce(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        if logits.ndim == 0:
            raise ValueError("Expected a batch dimension; got scalar logits.")

        if logits.shape != targets.shape:
            if logits.numel() == targets.numel():
                targets = targets.reshape_as(logits)
            else:
                raise ValueError(
                    "logits and targets must have identical shapes or the "
                    "same number of elements. "
                    f"Got logits={tuple(logits.shape)}, "
                    f"targets={tuple(targets.shape)}. For multi-frame/Patch "
                    "outputs, first aggregate predictions/losses according "
                    "to your video-level labeling rule."
                )

        targets = targets.to(device=logits.device, dtype=logits.dtype)
        elementwise = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=self.pos_weight,
        )

        if elementwise.ndim == 1:
            return elementwise
        return elementwise.reshape(elementwise.shape[0], -1).mean(dim=1)

    def _record_raw_losses(self, per_sample_loss: torch.Tensor) -> None:
        values = per_sample_loss.detach().to(dtype=torch.float64)
        self._epoch_loss_sum += float(values.sum().item())
        self._epoch_loss_sq_sum += float((values * values).sum().item())
        self._epoch_sample_count += int(values.numel())
        self._epoch_batch_count += 1

    def _stage2_weights(
        self, per_sample_loss: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.threshold is None:
            raise RuntimeError(
                "Stage 2 has no threshold. Call end_epoch() after every "
                "epoch and do not manually force stage='stage2'."
            )

        threshold = per_sample_loss.new_tensor(self.threshold)
        denominator = threshold.clamp_min(self.eps)
        distance = per_sample_loss - threshold

        low_mask = distance < 0
        high_mask = distance > 0

        low_weight = (-distance).clamp_min(0.0) / denominator

        x = distance.clamp_min(0.0) / denominator
        high_weight = 2.0 * (1.0 - torch.exp(-self.k * x))

        raw_weight = torch.zeros_like(per_sample_loss)
        raw_weight = torch.where(low_mask, low_weight, raw_weight)
        raw_weight = torch.where(high_mask, high_weight, raw_weight)

        weights = raw_weight.detach()

        with torch.no_grad():
            self.last_weight_min = float(weights.min().item())
            self.last_weight_max = float(weights.max().item())
            self.last_weight_mean = float(weights.mean().item())
            self.last_low_ratio = float(low_mask.float().mean().item())
            self.last_high_ratio = float(high_mask.float().mean().item())

        return weights, low_mask, high_mask

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        per_sample_loss = self._per_sample_bce(logits, targets)
        if per_sample_loss.numel() == 0:
            raise ValueError("Empty batch is not supported.")

        self._record_raw_losses(per_sample_loss)

        if self.stage == self.STAGE2:
            weights, low_mask, _high_mask = self._stage2_weights(
                per_sample_loss
            )
            threshold = per_sample_loss.new_tensor(self.threshold)

            low_term = weights * (threshold - per_sample_loss)
            high_term = weights * per_sample_loss

            per_sample_proxy = torch.where(low_mask, low_term, high_term)
            return per_sample_proxy.mean()

        self.last_weight_min = None
        self.last_weight_max = None
        self.last_weight_mean = None
        self.last_low_ratio = None
        self.last_high_ratio = None
        return per_sample_loss.mean()

    @torch.no_grad()
    def end_epoch(self) -> Dict[str, Any]:
        if self._epoch_sample_count == 0:
            raise RuntimeError(
                "No samples were recorded this epoch. Did you call the "
                "plugin for every training batch?"
            )

        count = self._epoch_sample_count
        mean_loss = self._epoch_loss_sum / count
        variance = max(
            self._epoch_loss_sq_sum / count - mean_loss * mean_loss, 0.0
        )

        old_stage = self.stage
        transition = None

        if self.stage == self.STAGE1:
            stable = (
                    self.previous_epoch_mean is None
                    or abs(mean_loss - self.previous_epoch_mean)
                    <= self.delta_on
            )
            condition = mean_loss <= self.l_on and stable
            self.on_streak = self.on_streak + 1 if condition else 0

            if self.on_streak >= self.k_on:
                self.stage = self.STAGE2
                # <-- 修改：阈值下限
                self.threshold = self._compute_threshold(mean_loss)
                self.off_streak = 0
                transition = "stage1_to_stage2"

        elif self.stage == self.STAGE2:
            condition = (
                mean_loss <= self.l_off and variance <= self.v_off
            )
            self.off_streak = self.off_streak + 1 if condition else 0

            if self.off_streak >= self.k_off:
                self.stage = self.STAGE3
                self.threshold = None
                transition = "stage2_to_stage3"
            else:
                # <-- 修改：阈值下限
                self.threshold = self._compute_threshold(mean_loss)

        self.previous_epoch_mean = mean_loss
        self.epoch_index += 1

        stats: Dict[str, Any] = {
            "epoch": self.epoch_index,
            "stage_used_during_epoch": old_stage,
            "stage_for_next_epoch": self.stage,
            "transition": transition,
            "raw_bce_mean": mean_loss,
            "raw_bce_variance": variance,
            "next_epoch_threshold": self.threshold,
            "on_streak": self.on_streak,
            "off_streak": self.off_streak,
            "sample_count": count,
            "batch_count": self._epoch_batch_count,
        }

        self._reset_epoch_accumulators()
        return stats

    def _reset_epoch_accumulators(self) -> None:
        self._epoch_loss_sum = 0.0
        self._epoch_loss_sq_sum = 0.0
        self._epoch_sample_count = 0
        self._epoch_batch_count = 0

    def get_extra_state(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "epoch_index": self.epoch_index,
            "previous_epoch_mean": self.previous_epoch_mean,
            "threshold": self.threshold,
            "on_streak": self.on_streak,
            "off_streak": self.off_streak,
        }

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        self.stage = state.get("stage", self.STAGE1)
        self.epoch_index = int(state.get("epoch_index", 0))
        self.previous_epoch_mean = state.get("previous_epoch_mean")
        self.threshold = state.get("threshold")
        self.on_streak = int(state.get("on_streak", 0))
        self.off_streak = int(state.get("off_streak", 0))
        self._reset_epoch_accumulators()
