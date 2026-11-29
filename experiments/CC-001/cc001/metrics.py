"""Scientific metrics for CC-001A, computed from plain records. Standard library only.

Every function here follows ``metrics.md``. This module reads numbers and short strings, never
tensors, so metrics can be recomputed from stored result files without PyTorch.

Two rules apply throughout:

* A metric that cannot be defined for a stated reason is an ``Undefined`` value that carries the
  reason. It is never zero, never NaN, and never silently left out of a mean.
* Input that is invalid (a duplicate curve point, an accuracy outside [0, 1], two disagreeing
  evaluations of one state) raises ``MetricError``. A wrong number is never returned.

Accuracy sums and comparisons use exact rational arithmetic (``fractions.Fraction``) wherever a
tie or an exact boundary matters, so results do not depend on floating-point rounding order.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


class MetricError(ValueError):
    """Invalid input to a metric."""


class CurveError(MetricError):
    """An invalid learning curve. ``kind`` names the defect.

    ``missing`` means that points of the expected schedule are absent (an incomplete curve). Every
    other kind means that the recorded points are corrupt.
    """

    KINDS = ("missing", "duplicate", "unordered", "invalid_update", "invalid_accuracy", "unexpected", "schedule")

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        if kind not in self.KINDS:
            raise ValueError(f"unknown curve error kind {kind!r}")
        self.kind = kind


@dataclass(frozen=True)
class Undefined:
    """A metric that has no value, with the reason. Carries no number."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason:
            raise MetricError("an undefined value needs a non-empty reason")


Value = Union[float, Undefined]


def is_defined(value: Any) -> bool:
    return not isinstance(value, Undefined)


def finite_number(value: Any, name: str) -> float:
    """A finite real number as a float. Booleans, NaN, and infinities are rejected."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise MetricError(f"{name} must be a real number, found {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise MetricError(f"{name} must be finite, found {value!r}")
    return number


def integer(value: Any, name: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise MetricError(f"{name} must be an integer, found {value!r}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise MetricError(f"{name} must be at least {minimum}, found {result}")
    return result


def mean(values: Sequence[float]) -> float:
    """The arithmetic mean of finite numbers, summed with ``math.fsum``."""
    if not values:
        raise MetricError("the mean of no values is undefined")
    return math.fsum(finite_number(v, "value") for v in values) / len(values)


def sample_sd(values: Sequence[float]) -> float:
    """The sample standard deviation with divisor n - 1. It needs at least two values."""
    numbers_ = [finite_number(v, "value") for v in values]
    if len(numbers_) < 2:
        raise MetricError("the sample standard deviation needs at least two values")
    centre = math.fsum(numbers_) / len(numbers_)
    return math.sqrt(math.fsum((v - centre) ** 2 for v in numbers_) / (len(numbers_) - 1))


def median(values: Sequence[float]) -> float:
    ordered = sorted(finite_number(v, "value") for v in values)
    if not ordered:
        raise MetricError("the median of no values is undefined")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


# ----------------------------------------------------------------------------- learning curves


def validate_curve(points: Iterable[Tuple[int, float]], budget: int,
                   expected_updates: Optional[Sequence[int]] = None) -> List[Tuple[int, float]]:
    """Check one learning curve and return it as a list of (update, accuracy) pairs.

    The points must be given in increasing update order. Duplicate updates, unordered points, an
    update outside 0..budget, and an accuracy that is not a finite number in [0, 1] are rejected.
    The curve must start at update 0 and end at ``budget``. With ``expected_updates`` it must match
    that schedule exactly. Nothing is interpolated, so a missing point is an error, not a gap that
    is filled.
    """
    budget = integer(budget, "budget", minimum=1)
    if expected_updates is not None:
        schedule = [integer(u, "expected update", minimum=0) for u in expected_updates]
        if (not schedule or schedule[0] != 0 or schedule[-1] != budget
                or any(b <= a for a, b in zip(schedule, schedule[1:]))):
            raise CurveError("schedule", f"the expected schedule must start at 0, increase strictly, and end at {budget}, found {schedule}")
    else:
        schedule = None
    curve: List[Tuple[int, float]] = []
    for position, point in enumerate(points):
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise CurveError("invalid_update", f"curve point {position} must be an (update, accuracy) pair, found {point!r}")
        update, accuracy = point
        if isinstance(update, bool) or not isinstance(update, numbers.Integral) or update < 0:
            raise CurveError("invalid_update", f"curve point {position} has an invalid update {update!r}")
        if isinstance(accuracy, bool) or not isinstance(accuracy, numbers.Real) or not math.isfinite(float(accuracy)):
            raise CurveError("invalid_accuracy", f"the accuracy at update {int(update)} must be a finite number, found {accuracy!r}")
        if not 0.0 <= float(accuracy) <= 1.0:
            raise CurveError("invalid_accuracy", f"the accuracy at update {int(update)} must lie in [0, 1], found {accuracy!r}")
        curve.append((int(update), float(accuracy)))
    updates = [u for u, _ in curve]
    duplicates = sorted({u for u in updates if updates.count(u) > 1})
    if duplicates:
        raise CurveError("duplicate", f"duplicate curve updates {duplicates}")
    if any(b < a for a, b in zip(updates, updates[1:])):
        raise CurveError("unordered", f"curve updates are not in increasing order: {updates}")
    if updates and updates[-1] > budget:
        raise CurveError("unexpected", f"curve update {updates[-1]} lies beyond the budget of {budget} updates")
    if schedule is not None:
        extra = [u for u in updates if u not in schedule]
        if extra:
            raise CurveError("unexpected", f"curve updates {extra} are not in the expected schedule {schedule}")
        missing = [u for u in schedule if u not in updates]
        if missing:
            raise CurveError("missing", f"curve points are missing at updates {missing}")
    else:
        if len(curve) < 2:
            raise CurveError("missing", f"a curve needs at least two points, found {len(curve)}")
        if updates[0] != 0:
            raise CurveError("missing", f"the curve must start at update 0, found {updates[0]}")
        if updates[-1] != budget:
            raise CurveError("missing", f"the curve must end at update {budget}, found {updates[-1]}")
    return curve


def trapezoid_area(curve: Sequence[Tuple[int, float]]) -> Fraction:
    """The exact trapezoid area under a validated curve, over updates."""
    total = Fraction(0)
    for (u0, a0), (u1, a1) in zip(curve, curve[1:]):
        total += Fraction(u1 - u0) * (Fraction(a0) + Fraction(a1)) / 2
    return total


def lauc(points: Iterable[Tuple[int, float]], budget: int, expected_updates: Optional[Sequence[int]] = None) -> float:
    """Normalized learning-curve area under the curve: the trapezoid area over updates, divided by ``budget``."""
    curve = validate_curve(points, budget, expected_updates)
    return float(trapezoid_area(curve) / int(budget))


def lauc_weights(updates: Sequence[int], budget: int) -> List[float]:
    """The weight of each curve point in LAUC. The weights sum to 1."""
    schedule = [point[0] for point in validate_curve([(u, 0.0) for u in updates], budget)]
    weights = []
    for index in range(len(schedule)):
        before = schedule[index - 1] if index > 0 else schedule[index]
        after = schedule[index + 1] if index + 1 < len(schedule) else schedule[index]
        weights.append(float(Fraction(after - before, 2 * budget)))
    return weights


def curve_metrics(points: Iterable[Tuple[int, float]], budget: int,
                  expected_updates: Optional[Sequence[int]] = None) -> Dict[str, float]:
    """LAUC, initial and final accuracy, improvement, and baseline-adjusted LAUC for one curve."""
    curve = validate_curve(points, budget, expected_updates)
    area = trapezoid_area(curve) / int(budget)
    initial, final = Fraction(curve[0][1]), Fraction(curve[-1][1])
    return {
        "lauc": float(area),
        "initial_accuracy": float(initial),
        "final_accuracy": float(final),
        "improvement": float(final - initial),
        "adjusted_lauc": float(area - initial),
    }


def mean_over_tasks(values: Mapping[int, Value], expected_tasks: Sequence[int], name: str) -> Value:
    """The mean of a per-task value over every expected task. It is undefined unless all tasks are defined.

    A mean over fewer tasks would mix complete and incomplete curves, so it is never computed.
    """
    problems = []
    for task in expected_tasks:
        if task not in values:
            problems.append(f"task {task}: no value")
        elif isinstance(values[task], Undefined):
            problems.append(f"task {task}: {values[task].reason}")
    if problems:
        return Undefined(f"{name} needs all {len(expected_tasks)} tasks; " + "; ".join(problems))
    return mean([float(values[task]) for task in expected_tasks])


def paired_difference(first: Value, second: Value, name: str) -> Value:
    """``first - second``, undefined unless both are defined."""
    if isinstance(first, Undefined) or isinstance(second, Undefined):
        parts = [v.reason for v in (first, second) if isinstance(v, Undefined)]
        return Undefined(f"{name} needs both values; " + "; ".join(parts))
    return float(Fraction(first) - Fraction(second))


# ----------------------------------------------------------------------------- source comparability


def source_comparability(correct_b: int, correct_c: int, total: int, tolerance: Union[float, str, Fraction]) -> Dict[str, Any]:
    """Compare pre-adaptation source accuracy of B and C in integer form.

    ``|correct_B - correct_C| <= tolerance * total``, with the tolerance read as an exact decimal.
    The tolerance is inclusive. The result is a report. It never excludes a seed.
    """
    total = integer(total, "total", minimum=1)
    correct_b = integer(correct_b, "correct_b", minimum=0)
    correct_c = integer(correct_c, "correct_c", minimum=0)
    if correct_b > total or correct_c > total:
        raise MetricError(f"correct counts ({correct_b}, {correct_c}) cannot exceed the total {total}")
    exact_tolerance = Fraction(str(tolerance)) if not isinstance(tolerance, Fraction) else tolerance
    if exact_tolerance < 0:
        raise MetricError(f"the tolerance must not be negative, found {tolerance!r}")
    difference = correct_b - correct_c
    limit = exact_tolerance * total
    return {
        "correct_b": correct_b,
        "correct_c": correct_c,
        "total": total,
        "accuracy_b": correct_b / total,
        "accuracy_c": correct_c / total,
        "difference": difference / total,
        "abs_difference": abs(difference) / total,
        "difference_correct": difference,
        "limit_correct": float(limit),
        "within_tolerance": abs(difference) <= limit,
    }


# ----------------------------------------------------------------------------- previously trained tasks


def value_fields(value: Value) -> Dict[str, Any]:
    """The ``value``, ``status``, and ``reason`` columns of a table row.

    A defined value is a finite float. An undefined value has ``value`` None, status ``undefined``,
    and its reason. NaN and infinity are never written.
    """
    if isinstance(value, Undefined):
        return {"value": None, "status": "undefined", "reason": value.reason}
    return {"value": finite_number(value, "table value"), "status": "defined", "reason": None}


def row_value(row: Mapping[str, Any]) -> Value:
    """Read the value of a table row written with ``value_fields``."""
    status = row.get("status")
    if status == "undefined":
        reason = row.get("reason")
        if row.get("value") is not None or not isinstance(reason, str) or not reason:
            raise MetricError("an undefined row must have no value and a reason")
        return Undefined(reason)
    if status == "defined":
        if row.get("reason") is not None:
            raise MetricError("a defined row must not carry a reason")
        return finite_number(row.get("value"), "row value")
    raise MetricError(f"a row status must be 'defined' or 'undefined', found {status!r}")


def retention(accuracy_by_task: Mapping[int, float], previous_tasks: Sequence[int]) -> Value:
    """The mean accuracy over the tasks trained before the current task began.

    Undefined when the model had trained on no earlier task. A task the model never trained on must
    not be in ``previous_tasks``. A task listed there without a recorded accuracy is an error.
    """
    tasks = list(previous_tasks)
    if len(set(tasks)) != len(tasks):
        raise MetricError(f"previously trained tasks must be distinct, found {tasks}")
    if not tasks:
        return Undefined("the model had trained on no earlier task")
    missing = [t for t in tasks if t not in accuracy_by_task]
    if missing:
        raise MetricError(f"no accuracy recorded for previously trained tasks {missing}")
    accuracies = []
    for task in tasks:
        value = finite_number(accuracy_by_task[task], f"accuracy of task {task}")
        if not 0.0 <= value <= 1.0:
            raise MetricError(f"the accuracy of task {task} must lie in [0, 1], found {value!r}")
        accuracies.append(Fraction(value))
    return float(sum(accuracies, Fraction(0)) / len(accuracies))


# ----------------------------------------------------------------------------- forgetting


@dataclass(frozen=True)
class Observation:
    """The accuracies of one model state on every task evaluated at a boundary.

    ``names`` holds every boundary name that refers to this state. ``counts`` maps a task index to
    ``(correct, total)``.
    """

    names: Tuple[str, ...]
    total_update: int
    state_sha256: str
    counts: Mapping[int, Tuple[int, int]]

    def __post_init__(self) -> None:
        if not self.names or any(not isinstance(n, str) or not n for n in self.names):
            raise MetricError("an observation needs at least one boundary name")
        integer(self.total_update, "total_update", minimum=0)
        if not isinstance(self.state_sha256, str) or not self.state_sha256:
            raise MetricError("an observation needs a state checksum")
        frozen = {}
        for task, pair in self.counts.items():
            correct, total = integer(pair[0], "correct", minimum=0), integer(pair[1], "total", minimum=1)
            if correct > total:
                raise MetricError(f"task {task}: correct count {correct} exceeds the total {total}")
            frozen[integer(task, "task index", minimum=0)] = (correct, total)
        object.__setattr__(self, "counts", frozen)

    @property
    def label(self) -> str:
        """The name used in reports: the last one, so the pre-adaptation boundary wins over a source-end alias."""
        return self.names[-1]

    @property
    def aliases(self) -> Tuple[str, ...]:
        return self.names[:-1]

    def fraction(self, task: int) -> Fraction:
        correct, total = self.counts[task]
        return Fraction(correct, total)


def merge_observations(observations: Sequence[Observation]) -> List[Observation]:
    """Merge repeated evaluations of one unchanged model state into a single observation.

    Two observations describe the same state when they share ``(total_update, state_sha256)``. They
    are merged so that evaluating a state twice cannot create an extra boundary at which forgetting
    would be measured. Two evaluations of the same task on the same state must agree exactly.
    A boundary name that refers to two different states is an error.
    """
    merged: Dict[Tuple[int, str], Observation] = {}
    order: List[Tuple[int, str]] = []
    last_update = -1
    for observation in observations:
        if observation.total_update < last_update:
            raise MetricError(f"observations are not in training order: update {observation.total_update} follows {last_update}")
        last_update = observation.total_update
        key = (observation.total_update, observation.state_sha256)
        if key not in merged:
            merged[key] = observation
            order.append(key)
            continue
        existing = merged[key]
        counts = dict(existing.counts)
        for task, pair in observation.counts.items():
            if task in counts and counts[task] != pair:
                raise MetricError(
                    f"two evaluations of task {task} on the same model state disagree: {counts[task]} and {pair}"
                    f" (boundaries {list(existing.names)} and {list(observation.names)})"
                )
            counts[task] = pair
        names = existing.names + tuple(n for n in observation.names if n not in existing.names)
        merged[key] = Observation(names, existing.total_update, existing.state_sha256, counts)
    result = [merged[key] for key in order]
    seen: Dict[str, int] = {}
    for index, observation in enumerate(result):
        for name in observation.names:
            if name in seen and seen[name] != index:
                raise MetricError(f"boundary name {name!r} refers to two different model states")
            seen[name] = index
    return result


def _find(observations: Sequence[Observation], name: str) -> int:
    for index, observation in enumerate(observations):
        if name in observation.names:
            return index
    raise MetricError(f"the ledger names the boundary {name!r}, which has no observation")


def forgetting_task_rows(observations: Sequence[Observation], eligible_since: Mapping[int, str],
                         source_tasks: Sequence[int]) -> List[Dict[str, Any]]:
    """Signed forgetting ``F(i, t)`` of every eligible task at every boundary at or after its first eligible one.

    ``F(i, t)`` is the largest accuracy on task ``i`` at the eligible boundaries before ``t``, minus the
    accuracy at ``t``. It is not clipped, so a negative value stays visible. At the first eligible
    boundary there is no earlier observation, and the value is undefined, not zero. A task that is
    not in ``eligible_since`` was never trained on and produces no row.
    """
    rows: List[Dict[str, Any]] = []
    for task in sorted(eligible_since):
        start = _find(observations, eligible_since[task])
        group = "source" if task in source_tasks else "adaptation"
        for position in range(start, len(observations)):
            current = observations[position]
            if task not in current.counts:
                raise MetricError(f"task {task} has no evaluation at boundary {current.label!r}, after it was trained")
            row: Dict[str, Any] = {
                "boundary": current.label, "boundary_aliases": list(current.aliases), "boundary_index": position,
                "task_index": task, "task_group": group, "eligible_since": observations[start].label,
                "accuracy": float(current.fraction(task)),
            }
            if position == start:
                row.update(n_prior_observations=0, max_prior_accuracy=None, max_prior_boundary=None,
                           forgetting=Undefined("first eligible observation: no earlier observation to compare with"))
            else:
                history = []
                for earlier in range(start, position):
                    if task not in observations[earlier].counts:
                        raise MetricError(f"task {task} has no evaluation at boundary {observations[earlier].label!r}")
                    history.append((observations[earlier].fraction(task), earlier))
                best = max(value for value, _ in history)
                first_best = next(index for value, index in history if value == best)
                row.update(n_prior_observations=position - start, max_prior_accuracy=float(best),
                           max_prior_boundary=observations[first_best].label,
                           forgetting=float(best - current.fraction(task)))
            rows.append(row)
    return rows


def forgetting_group_rows(observations: Sequence[Observation], task_rows: Sequence[Mapping[str, Any]],
                          eligible_since: Mapping[int, str], source_tasks: Sequence[int],
                          adaptation_tasks: Sequence[int]) -> List[Dict[str, Any]]:
    """Mean forgetting over defined tasks, separately for source and adaptation tasks, at every boundary.

    Source-task and adaptation-task forgetting are never pooled. A group with no defined task is
    undefined, with the reason.
    """
    groups = {"source": list(source_tasks), "adaptation": list(adaptation_tasks)}
    rows: List[Dict[str, Any]] = []
    for position, observation in enumerate(observations):
        for group, members in groups.items():
            defined = [r for r in task_rows if r["boundary_index"] == position and r["task_index"] in members
                       and not isinstance(r["forgetting"], Undefined)]
            ever_eligible = [t for t in members if t in eligible_since]
            started = [t for t in ever_eligible if _find(observations, eligible_since[t]) <= position]
            if defined:
                value: Value = mean([float(r["forgetting"]) for r in defined])
            elif not ever_eligible:
                value = Undefined(f"the model never trained on a {group} task")
            elif not started:
                value = Undefined(f"no {group} task had finished training at this boundary")
            else:
                value = Undefined(f"every eligible {group} task is at its first eligible observation, so none has an earlier one")
            rows.append({
                "boundary": observation.label, "boundary_aliases": list(observation.aliases), "boundary_index": position,
                "task_group": group, "n_tasks": len(defined), "task_indices": sorted(r["task_index"] for r in defined),
                "forgetting": value,
            })
    return rows
