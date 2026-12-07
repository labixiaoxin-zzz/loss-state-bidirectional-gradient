"""
Loss-Variance Adaptive Learning Rate Controller
================================================

A standalone learning-rate controller for the three-stage
LossStateBidirectionalPlugin training workflow.

Policy
------
Stage 1:
    Start at 1e-4; multiply LR by 0.9 after each completed epoch.

Stage 2:
    On transition into Stage 2, reset LR to 3e-5.
    Afterwards, adapt LR using smoothed relative changes in epoch mean loss
    and epoch loss variance:
        both decrease       -> gamma = 1.00
        loss decreases,
        variance increases  -> gamma = 0.95
        loss increases,
        variance decreases  -> gamma = 0.90
        both increase       -> gamma = 0.80
    Apply a lower bound of 3e-7.

Stage 3:
    On transition into Stage 3, reset LR to 1e-5 and keep it fixed.

The controller does not calculate losses or change models gradients. It only
updates optimizer.param_groups[*]["lr"] after each epoch.

Typical use:
    from loss_state_bidirectional import LossVarianceLRScheduler

    lr_scheduler = LossVarianceLRScheduler(optimizer)

    # At the end of each epoch, AFTER plugin.end_epoch():
    stats = plugin.end_epoch()
    lr_info = lr_scheduler.step(
        optimizer=optimizer,
        stage=stats["stage_for_next_epoch"],
        transition=stats["transition"],
        mean_loss=stats["raw_bce_mean"],
        variance=stats["raw_bce_variance"],
    )

    # Save lr_scheduler.state_dict() in your checkpoint.
    # Restore with lr_scheduler.load_state_dict(checkpoint["lr_scheduler"]).

Important:
    Pass stage_for_next_epoch and transition from plugin.end_epoch(), not
    stage_used_during_epoch. The returned LR is for the NEXT epoch.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class LossVarianceLRScheduler:
    """Three-stage learning-rate controller driven by epoch loss statistics."""

    STAGE1 = "stage1"
    STAGE2 = "stage2"
    STAGE3 = "stage3"

    def __init__(
        self,
        optimizer,
        *,
        initial_lr: float = 1e-4,
        stage1_decay: float = 0.9,
        stage1_min_lr: float = 1e-6,
        stage2_initial_lr: float = 3e-5,
        stage2_min_lr: float = 3e-7,
        stage3_lr: float = 1e-5,
        ema_beta: float = 0.8,
        epsilon: float = 1e-12,
    ) -> None:
        if initial_lr <= 0 or stage2_initial_lr <= 0 or stage3_lr <= 0:
            raise ValueError("Learning rates must be positive.")
        if not (0 < stage1_decay <= 1):
            raise ValueError("stage1_decay must be in (0, 1].")
        if stage1_min_lr <= 0 or stage2_min_lr <= 0:
            raise ValueError("Minimum learning rates must be positive.")
        if not (0 <= ema_beta < 1):
            raise ValueError("ema_beta must be in [0, 1).")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")

        self.initial_lr = float(initial_lr)
        self.stage1_decay = float(stage1_decay)
        self.stage1_min_lr = float(stage1_min_lr)
        self.stage2_initial_lr = float(stage2_initial_lr)
        self.stage2_min_lr = float(stage2_min_lr)
        self.stage3_lr = float(stage3_lr)
        self.ema_beta = float(ema_beta)
        self.epsilon = float(epsilon)

        self.current_stage = self.STAGE1
        self.current_lr = self.initial_lr

        self.previous_mean_loss: Optional[float] = None
        self.previous_variance: Optional[float] = None
        self.smoothed_loss_change: Optional[float] = None
        self.smoothed_variance_change: Optional[float] = None

        self.last_gamma: Optional[float] = None
        self.epoch_steps = 0

        self._set_optimizer_lr(optimizer, self.current_lr)

    @staticmethod
    def _validate_stage(stage: str) -> None:
        if stage not in {
            LossVarianceLRScheduler.STAGE1,
            LossVarianceLRScheduler.STAGE2,
            LossVarianceLRScheduler.STAGE3,
        }:
            raise ValueError(
                f"Unknown stage: {stage!r}. Expected 'stage1', 'stage2', or 'stage3'."
            )

    @staticmethod
    def _set_optimizer_lr(optimizer, lr: float) -> None:
        for param_group in optimizer.param_groups:
            param_group["lr"] = float(lr)

    def _update_smoothed_changes(
        self, mean_loss: float, variance: float
    ) -> None:
        # The first observation establishes a baseline; no relative change
        # can be calculated until a previous epoch is available.
        if self.previous_mean_loss is not None:
            loss_change = (
                mean_loss - self.previous_mean_loss
            ) / max(abs(self.previous_mean_loss), self.epsilon)

            variance_change = (
                variance - self.previous_variance
            ) / max(abs(self.previous_variance), self.epsilon)

            if self.smoothed_loss_change is None:
                self.smoothed_loss_change = loss_change
                self.smoothed_variance_change = variance_change
            else:
                beta = self.ema_beta
                self.smoothed_loss_change = (
                    beta * self.smoothed_loss_change
                    + (1.0 - beta) * loss_change
                )
                self.smoothed_variance_change = (
                    beta * self.smoothed_variance_change
                    + (1.0 - beta) * variance_change
                )

        self.previous_mean_loss = float(mean_loss)
        self.previous_variance = float(variance)

    def _select_gamma(self) -> float:
        # If no two-epoch comparison is available, use a conservative
        # 0.95 decay rather than assuming that training is improving.
        if (
            self.smoothed_loss_change is None
            or self.smoothed_variance_change is None
        ):
            return 0.95

        loss_decreasing = self.smoothed_loss_change < 0.0
        variance_decreasing = self.smoothed_variance_change < 0.0

        if loss_decreasing and variance_decreasing:
            return 1.00
        if loss_decreasing and not variance_decreasing:
            return 0.95
        if not loss_decreasing and variance_decreasing:
            return 0.90
        return 0.80

    def step(
        self,
        *,
        optimizer,
        stage: str,
        transition: Optional[str],
        mean_loss: float,
        variance: float,
    ) -> Dict[str, Any]:
        """
        Update optimizer LR for the next epoch.

        Args:
            optimizer: The same optimizer used for models training.
            stage: plugin.end_epoch()["stage_for_next_epoch"].
            transition: plugin.end_epoch()["transition"].
            mean_loss: plugin.end_epoch()["raw_bce_mean"].
            variance: plugin.end_epoch()["raw_bce_variance"].

        Returns:
            A dictionary containing the selected LR, gamma, stage and
            smoothed change indicators.
        """
        self._validate_stage(stage)

        mean_loss = float(mean_loss)
        variance = float(variance)
        if mean_loss < 0 or variance < 0:
            raise ValueError("mean_loss and variance must be non-negative.")

        # Update the statistics baseline once per completed epoch.
        self._update_smoothed_changes(mean_loss, variance)

        gamma: Optional[float] = None

        # Stage transitions take precedence over ordinary epoch decay.
        if transition == "stage1_to_stage2":
            self.current_lr = self.stage2_initial_lr
            self.current_stage = self.STAGE2
            self.last_gamma = None

        elif transition == "stage2_to_stage3":
            self.current_lr = self.stage3_lr
            self.current_stage = self.STAGE3
            self.last_gamma = None

        elif stage == self.STAGE1:
            self.current_lr = max(
                self.stage1_min_lr,
                self.current_lr * self.stage1_decay,
            )
            self.current_stage = self.STAGE1
            self.last_gamma = None

        elif stage == self.STAGE2:
            gamma = self._select_gamma()
            self.current_lr = max(
                self.stage2_min_lr,
                self.current_lr * gamma,
            )
            self.current_stage = self.STAGE2
            self.last_gamma = gamma

        else:  # Stage 3
            self.current_lr = self.stage3_lr
            self.current_stage = self.STAGE3
            self.last_gamma = None

        self._set_optimizer_lr(optimizer, self.current_lr)
        self.epoch_steps += 1

        return {
            "lr": self.current_lr,
            "stage": self.current_stage,
            "gamma": gamma,
            "smoothed_loss_change": self.smoothed_loss_change,
            "smoothed_variance_change": self.smoothed_variance_change,
            "epoch_steps": self.epoch_steps,
        }

    def state_dict(self) -> Dict[str, Any]:
        """Return all controller state needed for checkpoint resumption."""
        return {
            "initial_lr": self.initial_lr,
            "stage1_decay": self.stage1_decay,
            "stage1_min_lr": self.stage1_min_lr,
            "stage2_initial_lr": self.stage2_initial_lr,
            "stage2_min_lr": self.stage2_min_lr,
            "stage3_lr": self.stage3_lr,
            "ema_beta": self.ema_beta,
            "epsilon": self.epsilon,
            "current_stage": self.current_stage,
            "current_lr": self.current_lr,
            "previous_mean_loss": self.previous_mean_loss,
            "previous_variance": self.previous_variance,
            "smoothed_loss_change": self.smoothed_loss_change,
            "smoothed_variance_change": self.smoothed_variance_change,
            "last_gamma": self.last_gamma,
            "epoch_steps": self.epoch_steps,
        }

    def load_state_dict(self, state: Dict[str, Any], optimizer=None) -> None:
        """Restore controller state and optionally synchronize optimizer LR."""
        for key in (
            "initial_lr",
            "stage1_decay",
            "stage1_min_lr",
            "stage2_initial_lr",
            "stage2_min_lr",
            "stage3_lr",
            "ema_beta",
            "epsilon",
            "current_stage",
            "current_lr",
            "previous_mean_loss",
            "previous_variance",
            "smoothed_loss_change",
            "smoothed_variance_change",
            "last_gamma",
            "epoch_steps",
        ):
            if key in state:
                setattr(self, key, state[key])

        self._validate_stage(self.current_stage)
        if optimizer is not None:
            self._set_optimizer_lr(optimizer, self.current_lr)
