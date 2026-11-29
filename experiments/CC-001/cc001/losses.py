"""Stage 3: the frozen distillation objective and the direct-training control loss.

    L = (1 - alpha) * CE + alpha * T^2 * KL

CE is cross-entropy between the student's raw logits and the ground-truth labels.
KL is KL(teacher || student) between the temperature-scaled distributions, with
``batchmean`` reduction: ``sum over classes of p_t * (log p_t - log p_s)``, averaged
over the batch. The ``T^2`` factor keeps gradient magnitudes comparable across
temperatures.

The functions here are pure. They never update a model, and they never touch a
teacher's parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F

from .config import Stage1Config
from .models import is_frozen


class LossError(ValueError):
    """Raised for invalid loss inputs or hyperparameters."""


@dataclass(frozen=True)
class LossComponents:
    """The distillation loss and its parts.

    ``total`` keeps its autograd graph so it can be back-propagated. Every other
    tensor is detached, so logging them cannot keep a graph alive.
    """

    total: torch.Tensor
    ce: torch.Tensor
    kl: torch.Tensor
    scaled_kl: torch.Tensor
    weighted_ce: torch.Tensor
    weighted_kl: torch.Tensor
    temperature: float
    alpha: float

    def as_floats(self) -> Dict[str, float]:
        """Python floats for logging. The values carry no graph."""
        return {
            "total": float(self.total.detach()),
            "ce": float(self.ce),
            "kl": float(self.kl),
            "scaled_kl": float(self.scaled_kl),
            "weighted_ce": float(self.weighted_ce),
            "weighted_kl": float(self.weighted_kl),
            "temperature": self.temperature,
            "alpha": self.alpha,
        }


def _real_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LossError(f"{name} must be a real number, found {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise LossError(f"{name} must be finite, found {value!r}")
    return number


def validate_hyperparameters(temperature, alpha) -> tuple:
    """Check T > 0 and 0 <= alpha <= 1, both finite. Returns them as floats."""
    t = _real_number(temperature, "temperature")
    if t <= 0.0:
        raise LossError(f"temperature must be greater than 0, found {temperature!r}")
    a = _real_number(alpha, "alpha")
    if not 0.0 <= a <= 1.0:
        raise LossError(f"alpha must be in the closed interval [0, 1], found {alpha!r}")
    return t, a


def _check_logits(logits, name: str) -> None:
    if not isinstance(logits, torch.Tensor):
        raise LossError(f"{name} must be a tensor, found {type(logits).__name__}")
    if logits.dim() != 2:
        raise LossError(f"{name} must have shape (batch, classes), found {tuple(logits.shape)}")
    if logits.shape[0] < 1 or logits.shape[1] < 2:
        raise LossError(f"{name} needs at least one example and two classes, found {tuple(logits.shape)}")
    if not torch.is_floating_point(logits):
        raise LossError(f"{name} must be a floating-point tensor, found {logits.dtype}")
    if not bool(torch.isfinite(logits).all()):
        raise LossError(f"{name} contains NaN or infinite values")


def _check_targets(targets, batch: int, classes: int) -> None:
    if not isinstance(targets, torch.Tensor):
        raise LossError(f"targets must be a tensor, found {type(targets).__name__}")
    if targets.dtype != torch.int64:
        raise LossError(f"targets must hold class indices of dtype torch.int64, found {targets.dtype}")
    if targets.dim() != 1 or targets.shape[0] != batch:
        raise LossError(f"targets must have shape ({batch},), found {tuple(targets.shape)}")
    if int(targets.min()) < 0 or int(targets.max()) >= classes:
        raise LossError(f"targets must lie in [0, {classes - 1}], found range {int(targets.min())} to {int(targets.max())}")


def cross_entropy_loss(student_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Supervised cross-entropy on raw logits, mean over the batch.

    This is the whole loss of the directly trained student (model C), and of every
    model during adaptation. It has no auxiliary term.
    """
    _check_logits(student_logits, "student_logits")
    _check_targets(targets, student_logits.shape[0], student_logits.shape[1])
    return F.cross_entropy(student_logits, targets)


def infer_teacher_logits(teacher: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """Raw teacher logits for a batch, computed without building an autograd graph.

    The teacher must already be frozen. This function does not freeze it.
    """
    if not is_frozen(teacher):
        raise LossError("the teacher must be frozen before distillation (use freeze)")
    if teacher.training:
        raise LossError("the teacher must be in evaluation mode (use freeze)")
    with torch.no_grad():
        return teacher(inputs)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float,
    alpha: float,
) -> LossComponents:
    """The frozen objective ``(1 - alpha) * CE + alpha * T^2 * KL(teacher || student)``.

    ``teacher_logits`` must come from a frozen teacher, for example from
    :func:`infer_teacher_logits`, so that it carries no autograd graph. The
    temperature and alpha have no defaults.
    """
    t, a = validate_hyperparameters(temperature, alpha)
    _check_logits(student_logits, "student_logits")
    _check_logits(teacher_logits, "teacher_logits")
    if student_logits.shape != teacher_logits.shape:
        raise LossError(
            f"student and teacher logits must have the same shape, found {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    if teacher_logits.requires_grad:
        raise LossError(
            "teacher_logits carries an autograd graph. Compute it from a frozen teacher with infer_teacher_logits()."
        )
    _check_targets(targets, student_logits.shape[0], student_logits.shape[1])

    ce = F.cross_entropy(student_logits, targets)
    student_log_probs = F.log_softmax(student_logits / t, dim=1)
    teacher_probs = F.softmax(teacher_logits / t, dim=1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    scaled_kl = (t * t) * kl
    weighted_ce = (1.0 - a) * ce
    weighted_kl = a * scaled_kl
    total = weighted_ce + weighted_kl
    return LossComponents(
        total=total,
        ce=ce.detach(),
        kl=kl.detach(),
        scaled_kl=scaled_kl.detach(),
        weighted_ce=weighted_ce.detach(),
        weighted_kl=weighted_kl.detach(),
        temperature=t,
        alpha=a,
    )


def configured_distillation_loss(
    cfg: Stage1Config,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
) -> LossComponents:
    """The distillation loss with the temperature and alpha of the frozen protocol."""
    return distillation_loss(
        student_logits,
        teacher_logits,
        targets,
        temperature=cfg.distillation.temperature,
        alpha=cfg.distillation.alpha,
    )
