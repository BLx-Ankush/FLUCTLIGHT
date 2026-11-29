"""Failure types for the training pipeline.

Every failure carries a small, JSON-ready context (seed, model, phase, task, update
counts, and similar values). The context never holds a tensor or an array: values
that are not simple scalars are replaced by a short description. A failure stops
the run. Nothing here retries, restarts, or changes a hyperparameter.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

MAX_TEXT = 300
MAX_ITEMS = 32


class PipelineError(RuntimeError):
    """Base class. ``context`` holds sanitized, reproducible debugging information."""

    def __init__(self, message: str, context: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(message)
        self.context: Dict[str, Any] = sanitize_context(context or {})

    def with_context(self, **values: Any) -> "PipelineError":
        """Add context values that are not already present. Returns the same error."""
        for key, value in sanitize_context(values).items():
            self.context.setdefault(key, value)
        return self


class NonFiniteLossError(PipelineError):
    """The logits or the loss were NaN or infinite."""


class NonFiniteGradientError(PipelineError):
    """A gradient was NaN or infinite, or missing."""


class BatchValidationError(PipelineError):
    """A batch had an invalid shape, dtype, index, or label."""


class UpdateCountError(PipelineError):
    """An update counter or an optimizer step count differed from the budget."""


class ConfigurationInconsistencyError(PipelineError):
    """The configuration, the budget, or the data context disagree with each other."""


class TeacherMutationError(PipelineError):
    """The frozen teacher changed, or received a gradient, during student training."""


class DatasetIsolationError(PipelineError):
    """A training batch touched validation, probe, or test data."""


class ResourceFailure(PipelineError):
    """A resource limit or a required runtime setting could not be met."""


class PhaseOrderError(PipelineError):
    """A pipeline phase was requested out of order, or after a failure."""


class ObserverMutationError(PipelineError):
    """An observer changed a model."""


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + "..."
    if isinstance(value, (tuple, list)) and len(value) <= 16:
        return [_plain(item) for item in value if item is None or isinstance(item, (bool, int, float, str))]
    shape = getattr(value, "shape", None)
    if shape is not None:
        return f"<array shape={tuple(shape)} dtype={getattr(value, 'dtype', None)}>"
    return f"<{type(value).__name__}>"


def sanitize_context(context: Mapping[str, Any]) -> Dict[str, Any]:
    """Reduce a context to short, JSON-ready values. Arrays and tensors become descriptions."""
    cleaned: Dict[str, Any] = {}
    for key, value in list(context.items())[:MAX_ITEMS]:
        cleaned[str(key)] = _plain(value)
    return cleaned


def failure_report(error: BaseException) -> Dict[str, Any]:
    """A short JSON-ready report of a failure. It never includes tensors or tracebacks."""
    return {
        "type": type(error).__name__,
        "message": str(error)[:MAX_TEXT],
        "context": sanitize_context(getattr(error, "context", {}) or {}),
    }
