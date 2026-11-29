"""Assemble the metrics of one seed from its raw records. Standard library only, no PyTorch.

``compute_seed_metrics`` reads the raw record dictionaries that a finished seed produced (or that were
read back from result files) and returns processed tables. Because it needs no model, aggregation
can run on stored results without retraining.

Every processed table is a list of rows with a fixed set of columns (``TABLE_COLUMNS``). A row that
measures one quantity has the columns ``value``, ``status``, and ``reason``. An undefined quantity has
``value`` None, status ``undefined``, and a reason. Nothing is written as NaN or infinity.

A seed that is missing a boundary raises ``IncompleteSeedError``. The caller records the seed as
failed. A seed is never turned into a partial result.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .config import AnalysisConfig
from .metrics import (
    CurveError, MetricError, Observation, Undefined, Value, curve_metrics, finite_number, forgetting_group_rows,
    forgetting_task_rows, is_defined, mean, mean_over_tasks, median, merge_observations, paired_difference, retention,
    sample_sd, source_comparability, value_fields,
)

MODELS = ("A", "B", "C", "D")
CURVE_METRICS = ("lauc", "adjusted_lauc", "initial_accuracy", "final_accuracy", "improvement")
PRIMARY_METRIC = "lauc"
ADJUSTMENT_TOLERANCE = 1e-12

_VALUE = ("value", "status", "reason")
TABLE_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "learning_curves": ("seed", "model", "adaptation_task", "task_index", "task_update", "total_update", "correct", "total") + _VALUE,
    "task_metrics": ("seed", "model", "adaptation_task", "task_index", "metric") + _VALUE,
    "model_metrics": ("seed", "model", "metric", "n_tasks_defined") + _VALUE,
    "retention": ("seed", "model", "adaptation_task", "boundary", "n_previous_tasks", "previous_tasks") + _VALUE,
    "forgetting_tasks": ("seed", "model", "boundary", "boundary_aliases", "boundary_index", "task_index", "task_group",
                         "eligible_since", "n_prior_observations", "max_prior_accuracy", "max_prior_boundary",
                         "accuracy", "headline") + _VALUE,
    "forgetting_groups": ("seed", "model", "boundary", "boundary_aliases", "boundary_index", "task_group", "n_tasks",
                          "task_indices", "headline") + _VALUE,
    "source_accuracy": ("seed", "model", "trained_on_source_tasks", "correct", "total") + _VALUE,
    "source_phase_accuracy": ("seed", "model", "boundary", "task_index", "correct", "total") + _VALUE,
    "source_comparability": ("seed", "correct_b", "correct_c", "total", "accuracy_b", "accuracy_c", "difference",
                            "abs_difference", "difference_correct", "limit_correct", "within_tolerance"),
    "paired_seed_metrics": ("seed", "metric", "role", "quantity") + _VALUE,
    "grad_norm_summary": ("seed", "model", "phase", "level", "task_index", "statistic", "count", "objective",
                          "cross_model_comparable") + _VALUE,
    "diagnostics_summary": ("seed", "model", "boundary", "moment", "layer", "metric", "width", "zero_matrix") + _VALUE,
}


_EVALUATION_FIELDS = ("event", "seed", "model", "phase", "kind", "boundary", "task_index", "correct", "total", "accuracy",
                      "training_task_index", "task_update", "total_update")


class IncompleteSeedError(MetricError):
    """A seed's records lack a boundary or a model, so its metrics cannot be assembled."""


class SeedMetrics:
    """The processed tables and the summary of one seed."""

    def __init__(self, seed: int, protocol: bool, tables: Dict[str, List[Dict[str, Any]]], summary: Dict[str, Any]) -> None:
        self.seed = seed
        self.protocol = protocol
        self.tables = tables
        self.summary = summary


def _field(record: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in record:
        raise MetricError(f"{where}: the record has no field {key!r}")
    return record[key]


def _row(table: str, columns: Mapping[str, Any], value: Optional[Value] = None) -> Dict[str, Any]:
    row = dict(columns)
    if "value" in TABLE_COLUMNS[table]:
        if value is None:
            raise MetricError(f"table {table}: a value is required")
        row.update(value_fields(value))
    elif value is not None:
        raise MetricError(f"table {table} has no value column")
    expected = set(TABLE_COLUMNS[table])
    if set(row) != expected:
        raise MetricError(f"table {table}: columns {sorted(set(row) ^ expected)} do not match the schema")
    return row


def check_table_rows(table: str, rows: Iterable[Mapping[str, Any]]) -> None:
    """Raise ``MetricError`` unless every row has exactly the columns of its table."""
    if table not in TABLE_COLUMNS:
        raise MetricError(f"unknown table {table!r}")
    expected = set(TABLE_COLUMNS[table])
    for position, row in enumerate(rows):
        if set(row) != expected:
            raise MetricError(f"table {table}, row {position}: columns {sorted(set(row) ^ expected)} do not match the schema")


# ----------------------------------------------------------------------------- reading raw records


def _validated_evaluations(raw: Mapping[str, Any], seed: int) -> List[Mapping[str, Any]]:
    records = sorted(_field(raw, "evaluations", "raw"), key=lambda r: _field(r, "event", "evaluation"))
    for record in records:
        where = f"evaluation event {record.get('event')}"
        for key in _EVALUATION_FIELDS:
            _field(record, key, where)
        if _field(record, "seed", where) != seed:
            raise MetricError(f"{where}: belongs to seed {record['seed']}, not seed {seed}")
        if _field(record, "model", where) not in MODELS:
            raise MetricError(f"{where}: unknown model {record['model']!r}")
        correct, total = _field(record, "correct", where), _field(record, "total", where)
        if (isinstance(correct, bool) or isinstance(total, bool) or not isinstance(correct, int)
                or not isinstance(total, int) or total < 1 or not 0 <= correct <= total):
            raise MetricError(f"{where}: invalid counts {correct!r} of {total!r}")
        accuracy = finite_number(_field(record, "accuracy", where), f"{where} accuracy")
        if accuracy != correct / total:
            raise MetricError(f"{where}: the accuracy {accuracy!r} differs from correct / total ({correct} / {total})")
    return records


def _boundary_counts(evaluations: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], Dict[int, Tuple[int, int]]]:
    """Counts per (model, boundary) and task. Identical repeats are accepted. Conflicting repeats are an error."""
    result: Dict[Tuple[str, str], Dict[int, Tuple[int, int]]] = {}
    for record in evaluations:
        if record["kind"] not in ("task_boundary", "pre_adaptation"):
            continue
        key = (record["model"], _field(record, "boundary", "evaluation"))
        pair = (record["correct"], record["total"])
        counts = result.setdefault(key, {})
        task = record["task_index"]
        if task in counts and counts[task] != pair:
            raise MetricError(f"model {key[0]}, boundary {key[1]}, task {task}: conflicting evaluations {counts[task]} and {pair}")
        counts[task] = pair
    return result


def _counts_for(counts: Mapping[Tuple[str, str], Dict[int, Tuple[int, int]]], model: str, boundary: str, seed: int) -> Dict[int, Tuple[int, int]]:
    if (model, boundary) not in counts:
        raise IncompleteSeedError(f"seed {seed}: model {model} has no evaluations at boundary {boundary!r}")
    return counts[(model, boundary)]


def _ledger_eligibility(ledger: Mapping[str, Any]) -> Dict[int, str]:
    eligible: Dict[int, str] = {}
    for entry in _field(ledger, "tasks", "ledger"):
        if _field(entry, "completed", "ledger entry"):
            boundary = _field(entry, "first_boundary", "ledger entry")
            if not isinstance(boundary, str) or not boundary:
                raise MetricError(f"ledger task {entry.get('task_index')} is completed without a first boundary")
            eligible[int(entry["task_index"])] = boundary
    return eligible


def _require_complete(boundaries: Sequence[Mapping[str, Any]], budget: Mapping[str, Any], seed: int) -> None:
    names = {m: {b["boundary"] for b in boundaries if b["model"] == m} for m in MODELS}
    wanted = {"pre_adaptation"} | {f"adaptation_task_{k}" for k in range(1, int(budget["adaptation_tasks"]) + 1)}
    problems = [f"model {m} lacks boundaries {sorted(wanted - names[m])}" for m in MODELS if wanted - names[m]]
    if problems:
        raise IncompleteSeedError(f"seed {seed} is incomplete: " + "; ".join(problems))


# ----------------------------------------------------------------------------- the assembly


def compute_seed_metrics(raw: Mapping[str, Any], analysis: AnalysisConfig) -> SeedMetrics:
    """Processed tables and a summary for one complete seed."""
    seed = _field(raw, "seed", "raw")
    budget = _field(raw, "budget", "raw")
    source_count = int(_field(budget, "source_tasks", "budget"))
    adaptation_count = int(_field(budget, "adaptation_tasks", "budget"))
    updates_per_task = int(_field(budget, "adaptation_updates_per_task", "budget"))
    curve_updates = tuple(int(u) for u in _field(budget, "curve_updates", "budget"))
    protocol = bool(_field(budget, "protocol", "budget"))
    source_tasks = tuple(range(source_count))
    adaptation_tasks = tuple(range(source_count, source_count + adaptation_count))
    headline = f"adaptation_task_{adaptation_count}"

    boundaries = sorted(_field(raw, "boundaries", "raw"), key=lambda r: _field(r, "event", "boundary"))
    for record in boundaries:
        if record["seed"] != seed or record["model"] not in MODELS:
            raise MetricError(f"boundary event {record['event']} does not belong to seed {seed} and a known model")
    _require_complete(boundaries, budget, seed)
    evaluations = _validated_evaluations(raw, seed)
    counts = _boundary_counts(evaluations)
    ledgers = _field(raw, "ledgers", "raw")

    tables: Dict[str, List[Dict[str, Any]]] = {name: [] for name in TABLE_COLUMNS}

    # learning curves, per-task metrics, and model means -------------------------------------------
    curves: Dict[Tuple[str, int], List[Mapping[str, Any]]] = {}
    for record in evaluations:
        if record["kind"] == "curve_point":
            if record["phase"] != "adaptation" or record["training_task_index"] != record["task_index"]:
                raise MetricError(f"curve point event {record['event']} is not a point of the task being trained")
            curves.setdefault((record["model"], record["task_index"]), []).append(record)
    task_values: Dict[Tuple[str, str], Dict[int, Value]] = {}
    for model in MODELS:
        for position, task in enumerate(adaptation_tasks, start=1):
            records = curves.get((model, task), [])
            for record in records:
                tables["learning_curves"].append(_row("learning_curves", {
                    "seed": seed, "model": model, "adaptation_task": position, "task_index": task,
                    "task_update": record["task_update"], "total_update": record["total_update"],
                    "correct": record["correct"], "total": record["total"]}, record["accuracy"]))
            try:
                if not records:
                    raise CurveError("missing", "no curve points were recorded for the task")
                measured: Dict[str, Value] = dict(curve_metrics(
                    [(r["task_update"], r["accuracy"]) for r in records], updates_per_task, curve_updates))
            except CurveError as error:
                if error.kind != "missing":
                    raise MetricError(f"model {model}, adaptation task {position}: invalid learning curve: {error}") from error
                measured = {name: Undefined(f"incomplete learning curve: {error}") for name in CURVE_METRICS}
            for metric in CURVE_METRICS:
                task_values.setdefault((model, metric), {})[task] = measured[metric]
                tables["task_metrics"].append(_row("task_metrics", {
                    "seed": seed, "model": model, "adaptation_task": position, "task_index": task, "metric": metric},
                    measured[metric]))
    model_values: Dict[Tuple[str, str], Value] = {}
    for model in MODELS:
        for metric in CURVE_METRICS:
            values = task_values[(model, metric)]
            value = mean_over_tasks(values, adaptation_tasks, f"{metric} of model {model}")
            model_values[(model, metric)] = value
            tables["model_metrics"].append(_row("model_metrics", {
                "seed": seed, "model": model, "metric": metric,
                "n_tasks_defined": sum(1 for v in values.values() if is_defined(v))}, value))

    # source accuracy and comparability -------------------------------------------------------------
    source_correct: Dict[str, int] = {}
    source_total = 0
    for model in MODELS:
        at_pre = _counts_for(counts, model, "pre_adaptation", seed)
        missing = [t for t in source_tasks if t not in at_pre]
        if missing:
            raise IncompleteSeedError(f"seed {seed}: model {model} has no pre-adaptation accuracy on source tasks {missing}")
        correct = sum(at_pre[t][0] for t in source_tasks)
        total = sum(at_pre[t][1] for t in source_tasks)
        source_correct[model] = correct
        source_total = total if model == "A" else source_total
        if total != source_total:
            raise MetricError(f"seed {seed}: models disagree on the number of source predictions ({total} and {source_total})")
        tables["source_accuracy"].append(_row("source_accuracy", {
            "seed": seed, "model": model, "trained_on_source_tasks": model != "D", "correct": correct, "total": total},
            correct / total))
    if protocol and source_total != analysis.source_examples:
        raise MetricError(f"seed {seed}: {source_total} source predictions, but the frozen protocol has {analysis.source_examples}")
    comparability = source_comparability(source_correct["B"], source_correct["C"], source_total, analysis.source_tolerance)
    if protocol and comparability["limit_correct"] != analysis.source_tolerance_correct_count:
        raise MetricError("the source comparability limit differs from the configured correct count")
    tables["source_comparability"].append(_row("source_comparability", {"seed": seed, **{
        key: comparability[key] for key in TABLE_COLUMNS["source_comparability"] if key != "seed"}}))
    for model in MODELS:
        for boundary, per_task in sorted(((b, c) for (m, b), c in counts.items() if m == model and b != "pre_adaptation"
                                          and b.startswith("source_")), key=lambda item: item[0]):
            for task in sorted(per_task):
                correct, total = per_task[task]
                tables["source_phase_accuracy"].append(_row("source_phase_accuracy", {
                    "seed": seed, "model": model, "boundary": boundary, "task_index": task, "correct": correct,
                    "total": total}, correct / total))

    # retention and forgetting -----------------------------------------------------------------------
    group_values: Dict[Tuple[str, str], Value] = {}
    retention_values: Dict[str, Value] = {}
    for model in MODELS:
        by_name = {b["boundary"]: b for b in boundaries if b["model"] == model}
        for position in range(1, adaptation_count + 1):
            name = f"adaptation_task_{position}"
            record = by_name[name]
            previous = [t for t in record["trained_tasks"] if t != record["after_task"]]
            per_task = _counts_for(counts, model, name, seed)
            if set(per_task) != set(record["tasks_evaluated"]):
                raise MetricError(f"model {model}, boundary {name}: evaluated tasks differ from the boundary record")
            accuracy = {t: c / n for t, (c, n) in per_task.items()}
            value = retention(accuracy, previous)
            if name == headline:
                retention_values[model] = value
            tables["retention"].append(_row("retention", {
                "seed": seed, "model": model, "adaptation_task": position, "boundary": name,
                "n_previous_tasks": len(previous), "previous_tasks": previous}, value))
        observations = []
        for record in (b for b in boundaries if b["model"] == model):
            per_task = _counts_for(counts, model, record["boundary"], seed)
            if set(per_task) != set(record["tasks_evaluated"]):
                raise MetricError(f"model {model}, boundary {record['boundary']}: evaluated tasks differ from the boundary record")
            observations.append(Observation((record["boundary"],), record["total_update"], record["state_sha256"], per_task))
        merged = merge_observations(observations)
        eligible = _ledger_eligibility(ledgers[model])
        task_rows = forgetting_task_rows(merged, eligible, source_tasks)
        group_rows = forgetting_group_rows(merged, task_rows, eligible, source_tasks, adaptation_tasks)
        for row in task_rows:
            tables["forgetting_tasks"].append(_row("forgetting_tasks", {
                "seed": seed, "model": model, "boundary": row["boundary"], "boundary_aliases": row["boundary_aliases"],
                "boundary_index": row["boundary_index"], "task_index": row["task_index"], "task_group": row["task_group"],
                "eligible_since": row["eligible_since"], "n_prior_observations": row["n_prior_observations"],
                "max_prior_accuracy": row["max_prior_accuracy"], "max_prior_boundary": row["max_prior_boundary"],
                "accuracy": row["accuracy"], "headline": row["boundary"] == headline}, row["forgetting"]))
        for row in group_rows:
            if row["boundary"] == headline:
                group_values[(model, row["task_group"])] = row["forgetting"]
            tables["forgetting_groups"].append(_row("forgetting_groups", {
                "seed": seed, "model": model, "boundary": row["boundary"], "boundary_aliases": row["boundary_aliases"],
                "boundary_index": row["boundary_index"], "task_group": row["task_group"], "n_tasks": row["n_tasks"],
                "task_indices": row["task_indices"], "headline": row["boundary"] == headline}, row["forgetting"]))

    # paired B versus C ------------------------------------------------------------------------------
    paired_inputs: List[Tuple[str, str, Dict[str, Value]]] = []
    for metric in CURVE_METRICS:
        role = "primary" if metric == PRIMARY_METRIC else "secondary"
        paired_inputs.append((metric, role, {m: model_values[(m, metric)] for m in ("B", "C")}))
    paired_inputs.append(("retention_headline", "secondary", {m: retention_values[m] for m in ("B", "C")}))
    for group in ("source", "adaptation"):
        paired_inputs.append((f"forgetting_{group}_headline", "secondary", {m: group_values[(m, group)] for m in ("B", "C")}))
    differences: Dict[str, Value] = {}
    for metric, role, pair in paired_inputs:
        difference = paired_difference(pair["B"], pair["C"], f"the difference in {metric}")
        differences[metric] = difference
        for quantity, value in (("B", pair["B"]), ("C", pair["C"]), ("B_minus_C", difference)):
            tables["paired_seed_metrics"].append(_row("paired_seed_metrics", {
                "seed": seed, "metric": metric, "role": role, "quantity": quantity}, value))
    residual = _adjustment_residual(model_values, differences)

    # gradient norms ---------------------------------------------------------------------------------
    _gradient_rows(seed, _field(raw, "updates", "raw"), tables["grad_norm_summary"])

    # diagnostics ------------------------------------------------------------------------------------
    diagnostics = list(raw.get("diagnostics") or [])
    probe_digest = _diagnostic_rows(seed, diagnostics, tables["diagnostics_summary"])

    for name, rows in tables.items():
        check_table_rows(name, rows)
    summary = {
        "seed": seed,
        "protocol": protocol,
        "status": "complete",
        "primary_metric": "normalized_lauc",
        "lauc_B": model_values[("B", "lauc")],
        "lauc_C": model_values[("C", "lauc")],
        "delta_B_minus_C": differences["lauc"],
        "adjusted_delta_B_minus_C": differences["adjusted_lauc"],
        "adjusted_identity_residual": residual,
        "source_comparability": {key: comparability[key] for key in TABLE_COLUMNS["source_comparability"] if key != "seed"},
        "diagnostics_recorded": bool(diagnostics),
        "probe_input_sha256": probe_digest,
        "row_counts": {name: len(rows) for name, rows in tables.items()},
    }
    return SeedMetrics(seed, protocol, tables, summary)


def _adjustment_residual(model_values: Mapping[Tuple[str, str], Value], differences: Mapping[str, Value]) -> Value:
    """Check ``Delta_adj = Delta - (mean initial_B - mean initial_C)``. The residual must be negligible."""
    parts = [differences["lauc"], differences["adjusted_lauc"], model_values[("B", "initial_accuracy")], model_values[("C", "initial_accuracy")]]
    if not all(is_defined(p) for p in parts):
        return Undefined("the identity needs defined LAUC, adjusted LAUC, and initial accuracy for both B and C")
    delta, adjusted, initial_b, initial_c = (float(p) for p in parts)
    residual = adjusted - (delta - (initial_b - initial_c))
    if abs(residual) > ADJUSTMENT_TOLERANCE:
        raise MetricError(f"the adjusted LAUC identity is violated by {residual!r}")
    return residual


def _gradient_rows(seed: int, updates: Sequence[Mapping[str, Any]], rows: List[Dict[str, Any]]) -> None:
    ordered = sorted(updates, key=lambda r: _field(r, "event", "update"))
    per_task: Dict[Tuple[str, str, int], List[Tuple[int, float]]] = {}
    for record in ordered:
        where = f"update event {record['event']}"
        if _field(record, "seed", where) != seed or record["model"] not in MODELS:
            raise MetricError(f"{where}: does not belong to seed {seed} and a known model")
        norm = finite_number(_field(record, "grad_norm", where), f"{where} grad_norm")
        if norm < 0:
            raise MetricError(f"{where}: a gradient norm cannot be negative")
        per_task.setdefault((record["model"], record["phase"], record["task_index"]), []).append((record["task_update"], norm))

    def emit(model: str, phase: str, level: str, task: Optional[int], values: List[Tuple[int, float]]) -> None:
        norms = [n for _, n in values]
        objective = "distillation" if (model == "B" and phase == "source") else "cross_entropy"
        comparable = phase == "adaptation"
        first: Value
        if level == "task":
            first_update = min(values, key=lambda item: item[0])
            first = first_update[1] if first_update[0] == 1 else Undefined("the first update of the task was not recorded")
        else:
            first = Undefined("the first-update norm is defined per task")
        statistics: List[Tuple[str, Value]] = [
            ("mean", mean(norms)),
            ("sd", sample_sd(norms) if len(norms) >= 2 else Undefined("the sample standard deviation needs at least two updates")),
            ("median", median(norms)),
            ("max", max(norms)),
            ("first_update", first),
        ]
        for statistic, value in statistics:
            rows.append(_row("grad_norm_summary", {
                "seed": seed, "model": model, "phase": phase, "level": level, "task_index": task, "statistic": statistic,
                "count": len(norms), "objective": objective, "cross_model_comparable": comparable}, value))

    phases: Dict[Tuple[str, str], List[Tuple[int, float]]] = {}
    for (model, phase, task), values in sorted(per_task.items()):
        emit(model, phase, "task", task, values)
        phases.setdefault((model, phase), []).extend(values)
    for (model, phase), values in sorted(phases.items()):
        emit(model, phase, "phase", None, values)


def _diagnostic_rows(seed: int, records: Sequence[Mapping[str, Any]], rows: List[Dict[str, Any]]) -> Optional[str]:
    if not records:
        return None
    digests = {_field(r, "probe_sha256", "diagnostic record") for r in records}
    if len(digests) != 1:
        raise MetricError(f"seed {seed}: the diagnostic probe differs between measurements ({len(digests)} different probes)")
    grouped: Dict[Tuple[int, str, str], List[Mapping[str, Any]]] = {}
    for record in sorted(records, key=lambda r: (r["event"], r["layer"])):
        if record["seed"] != seed or record["model"] not in MODELS:
            raise MetricError(f"diagnostic event {record['event']} does not belong to seed {seed} and a known model")
        grouped.setdefault((record["event"], record["model"], record["boundary"]), []).append(record)
    for (_, model, boundary), layers in grouped.items():
        moment = layers[0]["moment"]
        zero_any = False
        for record in layers:
            zero_any = zero_any or bool(record["zero_matrix"])
            name = f"hidden_{record['layer']}"
            for metric in ("dead_fraction", "dead_units", "effective_rank", "normalized_effective_rank"):
                rows.append(_row("diagnostics_summary", {
                    "seed": seed, "model": model, "boundary": boundary, "moment": moment, "layer": name, "metric": metric,
                    "width": record["width"], "zero_matrix": bool(record["zero_matrix"])}, finite_number(record[metric], metric)))
        width = sum(r["width"] for r in layers)
        dead = sum(r["dead_units"] for r in layers)
        overall = {
            "dead_fraction": dead / width,
            "dead_units": float(dead),
            "effective_rank": mean([r["effective_rank"] for r in layers]),
            "normalized_effective_rank": mean([r["normalized_effective_rank"] for r in layers]),
        }
        for metric, value in overall.items():
            rows.append(_row("diagnostics_summary", {
                "seed": seed, "model": model, "boundary": boundary, "moment": moment, "layer": "all", "metric": metric,
                "width": width, "zero_matrix": zero_any}, value))
    return next(iter(digests))
