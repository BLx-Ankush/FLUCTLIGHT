"""Lightweight validation evaluation.

``evaluate_accuracy`` counts correct predictions on one task's validation subset.
It returns counts and the denominator, not a metric. It runs without autograd,
leaves parameters, buffers, optimizer state, and every random stream untouched,
and restores each module's previous training flag. It only ever reads the
validation subset of a ``DataContext``, which cannot hold test data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn

from .datacontext import EVALUATION_CHUNK, DataContext
from .failures import ConfigurationInconsistencyError, NonFiniteLossError


@dataclass(frozen=True)
class AccuracyCounts:
    correct: int
    total: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else float("nan")


def evaluate_accuracy(model: nn.Module, data: DataContext, task_index: int, *, chunk_size: int = EVALUATION_CHUNK) -> AccuracyCounts:
    """Correct predictions and the denominator on a task's validation subset.

    The prediction is the index of the largest raw logit.
    """
    modes: Dict[nn.Module, bool] = {module: module.training for module in model.modules()}
    correct = 0
    total = 0
    try:
        model.eval()
        with torch.no_grad():
            for inputs, labels in data.validation_chunks(task_index, chunk_size):
                logits = model(inputs)
                if not bool(torch.isfinite(logits).all()):
                    raise NonFiniteLossError(
                        "non-finite logits during evaluation", {"task_index": task_index, "seed": data.seed}
                    )
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                total += int(labels.shape[0])
    finally:
        for module, was_training in modes.items():
            module.training = was_training
    if total != data.validation_size:
        raise ConfigurationInconsistencyError(
            "evaluation did not cover the whole validation subset", {"covered": total, "expected": data.validation_size}
        )
    return AccuracyCounts(correct=correct, total=total)
