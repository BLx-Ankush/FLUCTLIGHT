"""Dead-unit fraction and activation effective rank, computed on NumPy arrays.

These functions take post-ReLU activations of one hidden layer as arrays. They do not import
PyTorch and they hold no model, so they cannot change one. ``metrics.md`` defines both measures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from .metrics import MetricError


def _activation_matrix(activations: Any, name: str) -> np.ndarray:
    array = np.asarray(activations)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise MetricError(f"{name} must be a non-empty (examples, units) matrix, found shape {array.shape}")
    if not np.issubdtype(array.dtype, np.floating) and not np.issubdtype(array.dtype, np.integer):
        raise MetricError(f"{name} must be numeric, found dtype {array.dtype}")
    if np.issubdtype(array.dtype, np.floating) and not bool(np.isfinite(array).all()):
        raise MetricError(f"{name} holds NaN or infinite values")
    return array


class DeadUnitAccumulator:
    """Counts the units of one hidden layer that never activate on any example.

    A unit is dead when its post-ReLU activation is exactly zero for every example of the probe.
    Examples may arrive in several minibatches. A unit counts as active as soon as any
    minibatch activates it, so the result does not depend on the minibatch size. Negative
    values cannot be post-ReLU activations and are rejected.
    """

    def __init__(self, width: int) -> None:
        if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width < 1:
            raise MetricError(f"the layer width must be a positive integer, found {width!r}")
        self.width = int(width)
        self.examples = 0
        self._ever_active = np.zeros(self.width, dtype=bool)

    def update(self, activations: Any) -> None:
        array = _activation_matrix(activations, "activations")
        if array.shape[1] != self.width:
            raise MetricError(f"activations have {array.shape[1]} units, expected {self.width}")
        if bool((array < 0).any()):
            raise MetricError("post-ReLU activations cannot be negative")
        self._ever_active |= (array != 0).any(axis=0)
        self.examples += int(array.shape[0])

    @property
    def dead_units(self) -> int:
        if self.examples < 1:
            raise MetricError("no activations were accumulated")
        return int(self.width - int(self._ever_active.sum()))

    @property
    def dead_fraction(self) -> float:
        return self.dead_units / self.width


@dataclass(frozen=True)
class EffectiveRank:
    """Effective rank of one activation matrix.

    ``effective_rank`` is the raw value. ``normalized`` is the raw value divided by the layer width.
    ``zero_matrix`` is True when the centered matrix has no spread (its singular values sum to no
    more than the tolerance), and then the raw value is the configured zero value.
    """

    effective_rank: float
    width: int
    examples: int
    normalized: float
    zero_matrix: bool
    singular_value_sum: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "effective_rank": self.effective_rank, "width": self.width, "examples": self.examples,
            "normalized_effective_rank": self.normalized, "zero_matrix": self.zero_matrix,
            "singular_value_sum": self.singular_value_sum,
        }


def effective_rank(activations: Any, *, zero_tolerance: float, zero_value: float = 0.0) -> EffectiveRank:
    """The entropy-based effective rank of an activation matrix, in float64.

    The columns are centered, the singular values are taken and divided by their sum, and the
    result is ``exp(-sum p ln p)`` over the positive entries (so ``0 ln 0`` is 0 and no ``log(0)``
    is evaluated). A matrix whose singular values sum to ``zero_tolerance`` or less has no
    distribution to measure and is reported as ``zero_value`` with ``zero_matrix`` set.
    """
    if not (isinstance(zero_tolerance, (int, float)) and math.isfinite(zero_tolerance) and zero_tolerance > 0):
        raise MetricError(f"the zero tolerance must be a positive finite number, found {zero_tolerance!r}")
    if not (isinstance(zero_value, (int, float)) and math.isfinite(zero_value)):
        raise MetricError(f"the zero value must be finite, found {zero_value!r}")
    matrix = _activation_matrix(activations, "activations").astype(np.float64)
    examples, width = matrix.shape
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    total = float(singular_values.sum())
    if not math.isfinite(total):
        raise MetricError("the singular values are not finite")
    if total <= zero_tolerance:
        return EffectiveRank(float(zero_value), width, examples, float(zero_value) / width, True, total)
    probabilities = singular_values / total
    positive = probabilities[probabilities > 0.0]
    entropy = float(-(positive * np.log(positive)).sum())
    value = float(math.exp(entropy))
    if not math.isfinite(value):
        raise MetricError("the effective rank is not finite")
    return EffectiveRank(value, width, examples, value / width, False, total)
