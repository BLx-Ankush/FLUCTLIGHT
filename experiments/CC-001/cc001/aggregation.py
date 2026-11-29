"""Cross-seed statistics for CC-001A. Standard library only.

The experimental seed is the statistical unit. Every function here takes one value per seed, such
as the paired LAUC difference of that seed. Task-level values are not independent observations
within a seed, so they cannot be passed in as if they were seeds: a key that is not a required seed
is rejected.

The descriptive 95% paired t interval is produced only when all required seeds have a defined
value. With fewer seeds the result is descriptive and the interval is explicitly undefined. No
hypothesis test is performed and no equivalence claim is made.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .config import AnalysisConfig
from .metrics import (
    MetricError, Undefined, Value, finite_number, is_defined, mean, row_value, sample_sd,
)

INTERVAL_LABELS = {
    "beyond_negative_bound": "Interval lies beyond the negative bound",
    "beyond_positive_bound": "Interval lies beyond the positive bound",
    "within_bounds": "Interval lies within the bounds. This does not establish equivalence.",
    "overlaps_bounds": "Interval overlaps at least one bound. The result is inconclusive with respect to the threshold.",
}
MAGNITUDE_LABELS = {
    "below_negative_bound": "The point estimate lies below the negative bound",
    "within_bounds": "The point estimate lies between the bounds",
    "above_positive_bound": "The point estimate lies above the positive bound",
}
NOTES = (
    "The experimental seed is the statistical unit. Tasks within a seed are not independent observations.",
    "The interval is descriptive. No hypothesis test is specified and no equivalence claim is made.",
    "Direction, practical magnitude, and statistical uncertainty are separate statements.",
)


def _exact(value: float) -> Fraction:
    return Fraction(finite_number(value, "value"))


def _checked_seeds(required_seeds: Sequence[int]) -> List[int]:
    seeds = list(required_seeds)
    if not seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds) or len(set(seeds)) != len(seeds):
        raise MetricError(f"the required seeds must be distinct integers, found {seeds!r}")
    return seeds


def _seed_values(values: Mapping[int, Value], required: Sequence[int]) -> Dict[int, Value]:
    unexpected = [key for key in values if key not in required]
    if unexpected:
        raise MetricError(
            f"values are keyed by something other than a required seed: {unexpected!r}. "
            f"The statistical unit is the experimental seed; pass one value per seed {list(required)}."
        )
    for key, value in values.items():
        if not isinstance(value, Undefined):
            finite_number(value, f"value of seed {key}")
    return dict(values)


BOUNDARY_SLACK = Fraction(1, 10**12)
"""A value within this distance of a bound counts as being at the bound. It absorbs floating-point
rounding (the double nearest to 0.02 is not exactly 0.02). Accuracy-based quantities here move in
steps far larger than this, so the slack never decides a real difference."""


def practical_magnitude(estimate: float, bounds: Tuple[float, float], threshold: float) -> str:
    """Where a point estimate lies relative to the practical-effect bounds.

    The estimate is below the negative bound or above the positive bound only when it is beyond the
    bound by more than ``BOUNDARY_SLACK``. A value at a bound counts as between the bounds.
    """
    limit = Fraction(str(threshold))
    if (Fraction(str(bounds[0])), Fraction(str(bounds[1]))) != (-limit, limit):
        raise MetricError("the bounds must be the negative and positive threshold")
    value = _exact(estimate)
    if value < -limit - BOUNDARY_SLACK:
        return "below_negative_bound"
    if value > limit + BOUNDARY_SLACK:
        return "above_positive_bound"
    return "within_bounds"


def interval_position(lower: float, upper: float, threshold: float) -> str:
    """Where a confidence interval lies relative to the bounds. These are descriptive labels, not decisions.

    The interval is beyond a bound only when it lies on the far side of it by more than
    ``BOUNDARY_SLACK``. It is within the bounds when both ends lie inside or at them. Anything else,
    including an end that touches a bound from the outside, overlaps at least one bound.
    """
    limit = Fraction(str(threshold))
    low, high = _exact(lower), _exact(upper)
    if low > high:
        raise MetricError("the interval's lower end exceeds its upper end")
    if high < -limit - BOUNDARY_SLACK:
        return "beyond_negative_bound"
    if low > limit + BOUNDARY_SLACK:
        return "beyond_positive_bound"
    if low >= -limit - BOUNDARY_SLACK and high <= limit + BOUNDARY_SLACK:
        return "within_bounds"
    return "overlaps_bounds"


def interval_crossings(lower: float, upper: float, threshold: float) -> Tuple[bool, bool]:
    """Whether the interval crosses the negative and the positive practical-effect threshold.

    A threshold is crossed when it lies inside the interval, with more than ``BOUNDARY_SLACK`` on each side.
    An interval that only touches a threshold at one end does not cross it.
    """
    limit = Fraction(str(threshold))
    low, high = _exact(lower), _exact(upper)
    if low > high:
        raise MetricError("the interval's lower end exceeds its upper end")

    def crosses(bound: Fraction) -> bool:
        return low < bound - BOUNDARY_SLACK and high > bound + BOUNDARY_SLACK

    return crosses(-limit), crosses(limit)


def _signed(value: float) -> str:
    return format(value, "+.4f")


def reporting_statements(result: Mapping[str, Any], analysis: AnalysisConfig) -> Dict[str, Any]:
    """Four separate statements about the paired primary result, each with its plain-language text.

    1. the observed direction of the effect,
    2. whether the descriptive interval includes zero (uncertainty about the direction),
    3. where the point estimate lies relative to the practical-effect thresholds (observed magnitude),
    4. whether the interval crosses either threshold (uncertainty about the practical magnitude).

    Uncertainty about direction and uncertainty about practical magnitude are different statements and are never
    merged. An interval can exclude zero and still cross a threshold. The statements are descriptive. They make
    no equivalence claim and draw no conclusion about plasticity.
    """
    n = result["n"]
    low_bound, high_bound = analysis.threshold_bounds
    if n == 0:
        none = Undefined("no seed has a value")
        return {"observed_direction": none, "direction_uncertainty": none, "observed_practical_magnitude": none,
                "practical_magnitude_uncertainty": none, "limits": list(LIMITS)}
    direction = result["direction"]
    sign = direction["sign_of_mean"]
    meaning = {"negative": "B lower than C", "positive": "B higher than C", "zero": "no difference on average"}[sign]
    counts = (f"{direction['seeds_negative']} of {n} seeds below zero, {direction['seeds_zero']} at zero, "
              f"{direction['seeds_positive']} above zero")
    scope = "" if result["complete"] else f" This is descriptive: only {n} of {len(result['required_seeds'])} seeds have a value."
    position = result["practical_magnitude"]["point_estimate_position"]
    where = {"below_negative_bound": f"lies below {_signed(low_bound)}",
             "within_bounds": f"lies between {_signed(low_bound)} and {_signed(high_bound)}",
             "above_positive_bound": f"lies above {_signed(high_bound)}"}[position]
    statements: Dict[str, Any] = {
        "observed_direction": {
            "direction": sign,
            "statement": f"Observed direction: the mean paired difference is {sign} ({meaning}); {counts}.{scope}",
        },
        "observed_practical_magnitude": {
            "position": position,
            "statement": f"Observed practical magnitude: the point estimate {_signed(result['mean'])} {where}.",
        },
    }
    interval = result["confidence_interval"]
    if isinstance(interval["lower"], Undefined):
        statements["direction_uncertainty"] = Undefined(interval["lower"].reason)
        statements["practical_magnitude_uncertainty"] = Undefined(interval["lower"].reason)
    else:
        crosses_negative, crosses_positive = interval["crosses_negative_threshold"], interval["crosses_positive_threshold"]
        text = f"[{_signed(interval['lower'])}, {_signed(interval['upper'])}]"
        statements["direction_uncertainty"] = {
            "interval_includes_zero": interval["contains_zero"],
            "statement": (f"Uncertainty about direction: the descriptive interval {text} "
                          f"{'includes' if interval['contains_zero'] else 'excludes'} zero. This describes the interval. It is not a hypothesis test."),
        }
        negative, positive = f"the negative threshold ({_signed(low_bound)})", f"the positive threshold ({_signed(high_bound)})"
        if crosses_negative and crosses_positive:
            crossing = "crosses both thresholds"
        elif crosses_negative:
            crossing = f"crosses {negative} and does not cross {positive}"
        elif crosses_positive:
            crossing = f"crosses {positive} and does not cross {negative}"
        else:
            where_interval = {
                "beyond_negative_bound": "lies entirely beyond the negative threshold",
                "beyond_positive_bound": "lies entirely beyond the positive threshold",
                "within_bounds": "lies within the thresholds, which does not establish equivalence",
                "overlaps_bounds": "touches a threshold at one end",
            }[interval["position"]]
            crossing = f"crosses neither threshold and {where_interval}"
        statements["practical_magnitude_uncertainty"] = {
            "crosses_negative_threshold": crosses_negative,
            "crosses_positive_threshold": crosses_positive,
            "statement": f"Uncertainty about practical magnitude: the interval {text} {crossing}.",
        }
    statements["limits"] = list(LIMITS)
    return statements

LIMITS = (
    "These are descriptive statistics of a pilot. They are not hypothesis tests.",
    "No statistical equivalence is claimed, and no conclusion about plasticity loss or any general scientific conclusion is drawn.",
    "Uncertainty about direction and uncertainty about practical magnitude are separate statements.",
)


def descriptive_statistics(values: Mapping[int, Value], required_seeds: Sequence[int]) -> Dict[str, Any]:
    """Count, mean, sample standard deviation, minimum, and maximum over the seeds that have a value.

    No interval. Used for secondary quantities and for the reference models.
    """
    required = _checked_seeds(required_seeds)
    supplied = _seed_values(values, required)
    defined = {s: float(v) for s, v in supplied.items() if is_defined(v)}
    seeds = sorted(defined)
    numbers_ = [defined[s] for s in seeds]
    reasons = {str(s): v.reason for s, v in supplied.items() if isinstance(v, Undefined)}
    missing = [s for s in required if s not in defined]
    return {
        "n_seeds_defined": len(numbers_),
        "n_seeds_required": len(required),
        "seeds_defined": seeds,
        "seeds_without_value": missing,
        "undefined_reasons": reasons,
        "mean": mean(numbers_) if numbers_ else Undefined("no seed has a value"),
        "sd": sample_sd(numbers_) if len(numbers_) >= 2 else Undefined("the sample standard deviation needs at least two seeds"),
        "min": min(numbers_) if numbers_ else Undefined("no seed has a value"),
        "max": max(numbers_) if numbers_ else Undefined("no seed has a value"),
    }


def paired_statistics(values: Mapping[int, Value], required_seeds: Sequence[int], analysis: AnalysisConfig,
                      *, quantity: str = "Delta") -> Dict[str, Any]:
    """Seed-level paired summary: the values, mean, sample sd, standard error, and a descriptive t interval.

    ``values`` maps each seed to its paired difference (for the primary metric, ``LAUC_B - LAUC_C``). A
    seed whose difference is undefined, or that is absent, counts as missing. The interval needs every
    required seed. Direction, practical magnitude, and uncertainty are reported as separate fields.
    """
    required = _checked_seeds(required_seeds)
    supplied = _seed_values(values, required)
    defined = {s: float(v) for s, v in supplied.items() if is_defined(v)}
    seeds = sorted(defined)
    numbers_ = [defined[s] for s in seeds]
    n = len(numbers_)
    missing = [s for s in required if s not in defined]
    complete = not missing and n == analysis.required_seeds
    result: Dict[str, Any] = {
        "quantity": quantity,
        "statistical_unit": "experimental_seed",
        "required_seeds": required,
        "seeds_with_value": seeds,
        "seeds_without_value": missing,
        "seed_failure_reasons": {str(s): v.reason for s, v in supplied.items() if isinstance(v, Undefined)},
        "n": n,
        "degrees_of_freedom": n - 1 if n else Undefined("no seed has a value"),
        "complete": complete,
        "descriptive_only": not complete,
        "per_seed": [{"seed": s, "value": supplied[s] if s in supplied else Undefined("the seed has no result")}
                     for s in required],
        "threshold": analysis.practical_threshold,
        "threshold_bounds": list(analysis.threshold_bounds),
        "t_critical": analysis.t_critical,
        "notes": list(NOTES),
    }
    result["mean"] = mean(numbers_) if n else Undefined("no seed has a value")
    if n >= 2:
        sd = sample_sd(numbers_)
        error = sd / math.sqrt(n)
        result["sd"], result["standard_error"] = sd, error
    else:
        reason = "the sample standard deviation needs at least two seeds"
        result["sd"] = Undefined(reason)
        result["standard_error"] = Undefined("the standard error needs the sample standard deviation, which needs at least two seeds")
    result["direction"] = {
        "seeds_negative": sum(1 for v in numbers_ if v < 0),
        "seeds_zero": sum(1 for v in numbers_ if v == 0),
        "seeds_positive": sum(1 for v in numbers_ if v > 0),
        "sign_of_mean": (("negative" if result["mean"] < 0 else "positive" if result["mean"] > 0 else "zero") if n
                         else Undefined("no seed has a value")),
    }
    if complete:
        half_width = analysis.t_critical * result["standard_error"]
        lower, upper = result["mean"] - half_width, result["mean"] + half_width
        label = interval_position(lower, upper, analysis.practical_threshold)
        crossing = interval_crossings(lower, upper, analysis.practical_threshold)
        result["confidence_interval"] = {
            "level": 0.95, "method": "paired t, descriptive", "lower": lower, "upper": upper,
            "half_width": half_width, "width": upper - lower, "contains_zero": lower <= 0.0 <= upper,
            "excludes_zero": not (lower <= 0.0 <= upper),
            "crosses_negative_threshold": crossing[0], "crosses_positive_threshold": crossing[1],
            "position": label, "position_label": INTERVAL_LABELS[label],
        }
    else:
        reason = (f"the descriptive interval needs all {len(required)} required seeds; "
                  f"{'seeds ' + str(missing) + ' have no value' if missing else 'too few seeds'}")
        result["confidence_interval"] = {
            "level": 0.95, "method": "paired t, descriptive", "lower": Undefined(reason), "upper": Undefined(reason),
            "half_width": Undefined(reason), "width": Undefined(reason), "contains_zero": Undefined(reason),
            "excludes_zero": Undefined(reason), "crosses_negative_threshold": Undefined(reason),
            "crosses_positive_threshold": Undefined(reason),
            "position": Undefined(reason), "position_label": Undefined(reason),
        }
    if n:
        magnitude = practical_magnitude(result["mean"], analysis.threshold_bounds, analysis.practical_threshold)
        result["practical_magnitude"] = {"point_estimate_position": magnitude, "label": MAGNITUDE_LABELS[magnitude]}
    else:
        result["practical_magnitude"] = Undefined("no seed has a value")
    result["reporting"] = reporting_statements(result, analysis)
    return result


def summarize_rows(rows: Sequence[Mapping[str, Any]], key_columns: Sequence[str],
                   required_seeds: Sequence[int]) -> List[Dict[str, Any]]:
    """Descriptive cross-seed summary of a long table, one output row per key.

    Rows follow the table convention (``value``, ``status``, ``reason``) and carry a ``seed`` column.
    Each seed may contribute one row per key. A key repeated within a seed is an error.
    """
    required = _checked_seeds(required_seeds)
    grouped: Dict[Tuple[Any, ...], Dict[int, Value]] = {}
    order: List[Tuple[Any, ...]] = []
    for row in rows:
        key = tuple(_hashable(row.get(column)) for column in key_columns)
        seed = row.get("seed")
        if key not in grouped:
            grouped[key] = {}
            order.append(key)
        if seed in grouped[key]:
            raise MetricError(f"seed {seed} has more than one row for key {dict(zip(key_columns, key))}")
        grouped[key][seed] = row_value(row)
    summary = []
    for key in order:
        statistics = descriptive_statistics(grouped[key], required)
        summary.append({**dict(zip(key_columns, key)), **statistics})
    return summary


def _hashable(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def seed_status_report(required_seeds: Sequence[int], complete: Sequence[int], failed: Mapping[int, str],
                       absent: Sequence[int]) -> Dict[str, Any]:
    """A transparent account of which seeds contributed. Failed and absent seeds are named, never dropped silently."""
    required = _checked_seeds(required_seeds)
    done = sorted(complete)
    return {
        "required_seeds": required,
        "complete_seeds": done,
        "failed_seeds": {str(s): reason for s, reason in sorted(failed.items())},
        "absent_seeds": sorted(absent),
        "all_required_complete": done == sorted(required),
        "unexpected_seeds": sorted(s for s in list(done) + list(failed) + list(absent) if s not in required),
    }
