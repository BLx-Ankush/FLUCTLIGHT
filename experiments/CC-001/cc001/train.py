"""One optimizer update, update budgets, and model unfreezing.

``training_step`` is the only place where a model's parameters change during
training. It checks the logits, the loss, and every gradient before the optimizer
steps, and it stops on any non-finite value without stepping.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .config import Stage1Config
from .failures import (
    BatchValidationError, ConfigurationInconsistencyError, NonFiniteGradientError, NonFiniteLossError,
)
from .losses import LossError

LossFunction = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, Dict[str, float]]]


@dataclass(frozen=True)
class StepResult:
    loss: float
    grad_norm: float
    extras: Mapping[str, float]


def batch_digest(indices) -> str:
    """A short SHA-256 of a batch's indices, to compare minibatches across models."""
    canonical = np.ascontiguousarray(np.asarray(indices), dtype="<i4").tobytes()
    return hashlib.sha256(canonical).hexdigest()[:16]


def gradient_norm(model: nn.Module, context: Optional[Mapping[str, object]] = None) -> float:
    """Global L2 norm of all parameter gradients. A missing or non-finite gradient is a failure."""
    total = 0.0
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            raise NonFiniteGradientError(f"parameter {name} has no gradient", context)
        if not bool(torch.isfinite(gradient).all()):
            raise NonFiniteGradientError(f"non-finite gradient in {name}", context)
        total += float(gradient.double().pow(2).sum())
    return math.sqrt(total)


def training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    loss_function: LossFunction,
    context: Optional[Mapping[str, object]] = None,
) -> StepResult:
    """Forward pass, loss, backward pass, finite checks, and one optimizer step.

    Nothing is clipped. If the logits, the loss, or any gradient is not finite, the
    optimizer does not step and the error is raised with the given context.
    """
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    if not bool(torch.isfinite(logits).all()):
        raise NonFiniteLossError("non-finite logits", context)
    try:
        loss, extras = loss_function(logits, labels)
    except LossError as error:
        raise BatchValidationError(f"loss inputs were rejected: {error}", context) from error
    if loss.dim() != 0:
        raise BatchValidationError("the loss must be a scalar", {**(context or {}), "loss_shape": tuple(loss.shape)})
    if not bool(torch.isfinite(loss)):
        raise NonFiniteLossError("non-finite loss", {**(context or {}), "loss": float(loss.detach())})
    loss.backward()
    norm = gradient_norm(model, {**(context or {}), "loss": float(loss.detach())})
    optimizer.step()
    return StepResult(loss=float(loss.detach()), grad_norm=norm, extras=dict(extras))


def unfreeze_model(model: nn.Module) -> nn.Module:
    """Make every parameter trainable again and switch to training mode. Parameter values are unchanged."""
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.train()
    return model


@dataclass(frozen=True)
class PipelineBudget:
    """Update budgets and the evaluation schedule for one run.

    ``protocol`` is True only for the budget read from the frozen configuration.
    A reduced budget exists for synthetic tests and marks the run as not protocol.
    """

    source_updates_per_task: int
    adaptation_updates_per_task: int
    curve_updates: Tuple[int, ...]
    source_tasks: int
    adaptation_tasks: int
    protocol: bool

    def __post_init__(self) -> None:
        for name in ("source_updates_per_task", "adaptation_updates_per_task", "source_tasks", "adaptation_tasks"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ConfigurationInconsistencyError(f"{name} must be a positive integer, found {value!r}")
        curve = tuple(self.curve_updates)
        object.__setattr__(self, "curve_updates", curve)
        if not curve or curve[0] != 0 or any(b <= a for a, b in zip(curve, curve[1:])) or curve[-1] != self.adaptation_updates_per_task:
            raise ConfigurationInconsistencyError(
                "the evaluation schedule must start at 0, increase strictly, and end at the adaptation updates per task",
                {"curve": curve, "adaptation_updates_per_task": self.adaptation_updates_per_task},
            )

    @classmethod
    def from_config(cls, cfg: Stage1Config) -> "PipelineBudget":
        return cls(cfg.source_updates_per_task, cfg.adaptation_updates_per_task, cfg.curve_updates,
                   cfg.source_count, cfg.adaptation_count, True)

    @classmethod
    def reduced(cls, cfg: Stage1Config, source_updates_per_task: int, adaptation_updates_per_task: int,
                curve_updates: Tuple[int, ...]) -> "PipelineBudget":
        """A small budget for synthetic tests. It does not follow the protocol and is marked as such."""
        return cls(source_updates_per_task, adaptation_updates_per_task, tuple(curve_updates),
                   cfg.source_count, cfg.adaptation_count, False)

    def check_against(self, cfg: Stage1Config) -> None:
        """A protocol budget must equal the configuration."""
        if self.protocol and self != PipelineBudget.from_config(cfg):
            raise ConfigurationInconsistencyError("a protocol budget must equal the frozen configuration")
        if (self.source_tasks, self.adaptation_tasks) != (cfg.source_count, cfg.adaptation_count):
            raise ConfigurationInconsistencyError("the budget's task counts differ from the configuration")

    def expected_updates(self) -> Dict[str, int]:
        """Optimizer updates per model for one seed."""
        source = self.source_tasks * self.source_updates_per_task
        adaptation = self.adaptation_tasks * self.adaptation_updates_per_task
        return {"A": source + adaptation, "B": source + adaptation, "C": source + adaptation, "D": adaptation}

    def expected_seed_total(self) -> int:
        return sum(self.expected_updates().values())

    def to_dict(self) -> Dict[str, object]:
        return {
            "source_updates_per_task": self.source_updates_per_task,
            "adaptation_updates_per_task": self.adaptation_updates_per_task,
            "curve_updates": list(self.curve_updates),
            "source_tasks": self.source_tasks,
            "adaptation_tasks": self.adaptation_tasks,
            "protocol": self.protocol,
        }
