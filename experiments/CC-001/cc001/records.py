"""Raw record types and the trained-task ledger.

Records are plain data: they hold numbers and short strings, never tensors. They
are the raw measurements that the Stage 5 metrics layer will read. This module
computes no metric. It has no knowledge of LAUC, forgetting, or diagnostics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

SOURCE_STYLES = ("sequential", "round_robin", "none")
PHASES = ("source", "adaptation")


@dataclass(frozen=True)
class UpdateRecord:
    """One optimizer update."""

    event: int
    seed: int
    model: str
    phase: str
    task_index: int
    task_update: int
    total_update: int
    loss: float
    grad_norm: float
    batch_sha256: str
    ce: Optional[float] = None
    kl: Optional[float] = None
    scaled_kl: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationRecord:
    """One validation accuracy measurement, with its denominator."""

    event: int
    seed: int
    model: str
    phase: str
    kind: str
    boundary: Optional[str]
    task_index: int
    correct: int
    total: int
    accuracy: float
    training_task_index: Optional[int]
    task_update: Optional[int]
    total_update: int
    trained_before: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoundaryRecord:
    """An evaluation boundary: the state of a model at a task boundary."""

    event: int
    seed: int
    model: str
    phase: str
    boundary: str
    kind: str
    after_task: Optional[int]
    total_update: int
    state_sha256: str
    tasks_evaluated: Tuple[int, ...]
    trained_tasks: Tuple[int, ...]
    source_style: str
    optimizer_generation: int
    optimizer_steps: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["tasks_evaluated"] = list(self.tasks_evaluated)
        data["trained_tasks"] = list(self.trained_tasks)
        return data


@dataclass
class TrainedTask:
    task_index: int
    phase: str
    first_boundary: Optional[str] = None
    updates: int = 0
    completed: bool = False


class LedgerError(ValueError):
    """Raised for an inconsistent ledger operation."""


class TrainingLedger:
    """Which tasks a model has actually finished training on, and at which boundary.

    A task counts as trained only after it is completed at a boundary. A task that
    is in progress does not count. A model that never trained on a task, such as the
    fresh student on a source task, never has it in its ledger, so that task cannot
    enter a forgetting calculation.
    """

    def __init__(self, model: str, source_style: str) -> None:
        if source_style not in SOURCE_STYLES:
            raise LedgerError(f"source_style must be one of {SOURCE_STYLES}, found {source_style!r}")
        self.model = model
        self.source_style = source_style
        self._tasks: Dict[int, TrainedTask] = {}
        self._completion_order: List[int] = []

    def begin(self, task_index: int, phase: str) -> None:
        if phase not in PHASES:
            raise LedgerError(f"phase must be one of {PHASES}, found {phase!r}")
        if task_index in self._tasks:
            raise LedgerError(f"model {self.model}: task {task_index} was already started")
        if self.source_style == "none" and phase == "source":
            raise LedgerError(f"model {self.model} has no source training")
        self._tasks[task_index] = TrainedTask(task_index=task_index, phase=phase)

    def add_updates(self, task_index: int, count: int = 1) -> None:
        entry = self._entry(task_index)
        if entry.completed:
            raise LedgerError(f"model {self.model}: task {task_index} is already completed")
        entry.updates += count

    def complete(self, task_index: int, boundary: str) -> None:
        entry = self._entry(task_index)
        if entry.completed:
            raise LedgerError(f"model {self.model}: task {task_index} is already completed")
        if entry.updates < 1:
            raise LedgerError(f"model {self.model}: task {task_index} cannot be completed without any update")
        entry.completed = True
        entry.first_boundary = boundary
        self._completion_order.append(task_index)

    def _entry(self, task_index: int) -> TrainedTask:
        if task_index not in self._tasks:
            raise LedgerError(f"model {self.model}: task {task_index} was never started")
        return self._tasks[task_index]

    def has_trained(self, task_index: int) -> bool:
        entry = self._tasks.get(task_index)
        return bool(entry and entry.completed)

    def trained_tasks(self) -> Tuple[int, ...]:
        """Completed tasks, in the order they were completed."""
        return tuple(self._completion_order)

    def in_progress(self) -> Tuple[int, ...]:
        return tuple(sorted(t for t, e in self._tasks.items() if not e.completed))

    def first_boundary(self, task_index: int) -> Optional[str]:
        entry = self._tasks.get(task_index)
        return entry.first_boundary if entry and entry.completed else None

    def updates_on(self, task_index: int) -> int:
        entry = self._tasks.get(task_index)
        return entry.updates if entry else 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "source_style": self.source_style,
            "trained_tasks": list(self._completion_order),
            "tasks": [
                {"task_index": e.task_index, "phase": e.phase, "first_boundary": e.first_boundary,
                 "updates": e.updates, "completed": e.completed}
                for e in sorted(self._tasks.values(), key=lambda e: e.task_index)
            ],
        }
