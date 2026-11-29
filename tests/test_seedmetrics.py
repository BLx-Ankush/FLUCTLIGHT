"""Seed-level metric assembly on hand-built raw records. No PyTorch is imported."""

import copy
import json
import math
import unittest

import support
from cc001.metrics import MetricError, Undefined, row_value
from cc001.seedmetrics import (
    TABLE_COLUMNS, IncompleteSeedError, check_table_rows, compute_seed_metrics,
)
from metric_fixtures import MODELS, SOURCE_TASKS, curve_accuracies, default_level, make_raw

ANALYSIS = support.make_config().analysis
WEIGHTS = (0.05, 0.125, 0.2, 0.25, 0.25, 0.125)
TOTAL = 2000


def q(value, total=TOTAL):
    """The accuracy the fixture stores: a whole number of correct predictions over the total."""
    return round(value * total) / total


def rows(metrics, table, **conditions):
    return [r for r in metrics.tables[table] if all(r[k] == v for k, v in conditions.items())]


def value_of(metrics, table, **conditions):
    found = rows(metrics, table, **conditions)
    assert len(found) == 1, (table, conditions, len(found))
    return row_value(found[0])


def protocol_raw(**kwargs):
    return make_raw(total=TOTAL, protocol=True, **kwargs)


class AssemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = protocol_raw()
        cls.metrics = compute_seed_metrics(cls.raw, ANALYSIS)

    def test_every_table_has_exactly_its_columns(self):
        self.assertEqual(sorted(self.metrics.tables), sorted(TABLE_COLUMNS))
        for name, table in self.metrics.tables.items():
            self.assertTrue(table, name)
            for row in table:
                self.assertEqual(sorted(row), sorted(TABLE_COLUMNS[name]), name)
        check_table_rows("task_metrics", self.metrics.tables["task_metrics"])

    def test_row_counts(self):
        counts = self.metrics.summary["row_counts"]
        self.assertEqual(counts["learning_curves"], 4 * 5 * 6)
        self.assertEqual(counts["task_metrics"], 4 * 5 * 5)
        self.assertEqual(counts["model_metrics"], 4 * 5)
        self.assertEqual(counts["retention"], 4 * 5)
        self.assertEqual(counts["source_accuracy"], 4)
        self.assertEqual(counts["source_comparability"], 1)
        self.assertEqual(counts["paired_seed_metrics"], 8 * 3)
        self.assertEqual(counts["diagnostics_summary"], 4 * 6 * 3 * 4)

    def test_every_row_is_defined_or_explicitly_undefined(self):
        for name, table in self.metrics.tables.items():
            for row in table:
                if "status" not in row:
                    continue
                self.assertIn(row["status"], ("defined", "undefined"))
                if row["status"] == "defined":
                    self.assertIsNotNone(row["value"], (name, row))
                    self.assertIsNone(row["reason"])
                    self.assertTrue(math.isfinite(row["value"]))
                else:
                    self.assertIsNone(row["value"])
                    self.assertTrue(row["reason"])

    def test_lauc_matches_the_documented_weights(self):
        for model in MODELS:
            per_task = []
            for k in range(1, 6):
                accuracy = [q(a) for a in curve_accuracies(model, k)]
                expected = sum(w * a for w, a in zip(WEIGHTS, accuracy))
                per_task.append(expected)
                self.assertAlmostEqual(value_of(self.metrics, "task_metrics", model=model, adaptation_task=k, metric="lauc"),
                                       expected, places=12)
            self.assertAlmostEqual(value_of(self.metrics, "model_metrics", model=model, metric="lauc"),
                                   sum(per_task) / 5, places=12)

    def test_adjusted_initial_final_and_improvement(self):
        for model in ("B", "C"):
            adjusted, initial, final = [], [], []
            for k in range(1, 6):
                accuracy = [q(a) for a in curve_accuracies(model, k)]
                adjusted.append(sum(w * a for w, a in zip(WEIGHTS, accuracy)) - accuracy[0])
                initial.append(accuracy[0])
                final.append(accuracy[-1])
            expected = {"adjusted_lauc": sum(adjusted) / 5, "initial_accuracy": sum(initial) / 5,
                        "final_accuracy": sum(final) / 5, "improvement": sum(final) / 5 - sum(initial) / 5}
            for metric, want in expected.items():
                self.assertAlmostEqual(value_of(self.metrics, "model_metrics", model=model, metric=metric), want, places=12, msg=metric)
        self.assertAlmostEqual(value_of(self.metrics, "task_metrics", model="B", adaptation_task=2, metric="initial_accuracy"),
                               q(curve_accuracies("B", 2)[0]), places=15)

    def test_paired_difference_and_the_adjusted_identity(self):
        lauc_b = value_of(self.metrics, "model_metrics", model="B", metric="lauc")
        lauc_c = value_of(self.metrics, "model_metrics", model="C", metric="lauc")
        delta = value_of(self.metrics, "paired_seed_metrics", metric="lauc", quantity="B_minus_C")
        self.assertAlmostEqual(delta, lauc_b - lauc_c, places=14)
        self.assertGreater(delta, 0.0)       # B's fixture curves lie above C's
        adjusted = value_of(self.metrics, "paired_seed_metrics", metric="adjusted_lauc", quantity="B_minus_C")
        initial_b = value_of(self.metrics, "model_metrics", model="B", metric="initial_accuracy")
        initial_c = value_of(self.metrics, "model_metrics", model="C", metric="initial_accuracy")
        self.assertAlmostEqual(adjusted, delta - (initial_b - initial_c), places=13)
        self.assertLess(abs(self.metrics.summary["adjusted_identity_residual"]), 1e-12)
        self.assertEqual(self.metrics.summary["delta_B_minus_C"], delta)
        roles = {r["metric"]: r["role"] for r in self.metrics.tables["paired_seed_metrics"]}
        self.assertEqual(roles["lauc"], "primary")
        self.assertEqual({v for k, v in roles.items() if k != "lauc"}, {"secondary"})

    def test_pre_adaptation_source_accuracy_and_comparability(self):
        b = sum(round(default_level("B", t, "pre_adaptation") * TOTAL) for t in SOURCE_TASKS)
        c = sum(round(default_level("C", t, "pre_adaptation") * TOTAL) for t in SOURCE_TASKS)
        self.assertEqual(b - c, 120)         # the fixture sits exactly on the inclusive tolerance
        row = self.metrics.tables["source_comparability"][0]
        self.assertEqual((row["correct_b"], row["correct_c"], row["total"]), (b, c, 6000))
        self.assertEqual(row["difference_correct"], 120)
        self.assertEqual(row["limit_correct"], 120.0)
        self.assertTrue(row["within_tolerance"])
        self.assertAlmostEqual(row["difference"], 0.02, places=15)
        self.assertAlmostEqual(value_of(self.metrics, "source_accuracy", model="B"), b / 6000, places=15)
        self.assertFalse(rows(self.metrics, "source_accuracy", model="D")[0]["trained_on_source_tasks"])
        self.assertTrue(rows(self.metrics, "source_accuracy", model="A")[0]["trained_on_source_tasks"])

    def test_a_seed_outside_the_tolerance_is_reported_not_excluded(self):
        def level(model, task, boundary):
            base = default_level(model, task, boundary)
            return base - 0.05 if (model == "C" and task in SOURCE_TASKS and boundary in ("source_end", "pre_adaptation")) else base

        metrics = compute_seed_metrics(protocol_raw(level=level), ANALYSIS)
        row = metrics.tables["source_comparability"][0]
        self.assertFalse(row["within_tolerance"])
        self.assertEqual(metrics.summary["status"], "complete")
        self.assertIsInstance(metrics.summary["delta_B_minus_C"], float)

    def test_source_phase_accuracies_are_listed(self):
        a_boundaries = {r["boundary"] for r in rows(self.metrics, "source_phase_accuracy", model="A")}
        self.assertEqual(a_boundaries, {"source_task_0", "source_task_1", "source_task_2"})
        self.assertEqual({r["boundary"] for r in rows(self.metrics, "source_phase_accuracy", model="B")}, {"source_end"})
        self.assertFalse(rows(self.metrics, "source_phase_accuracy", model="D"))
        self.assertEqual(len(rows(self.metrics, "source_phase_accuracy", model="A", boundary="source_task_2")), 3)
        self.assertEqual(len(rows(self.metrics, "source_phase_accuracy", model="A", boundary="source_task_0")), 1)


class RetentionTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = compute_seed_metrics(protocol_raw(), ANALYSIS)

    def test_hand_computed_mean_over_previously_trained_tasks(self):
        # B at the end of adaptation task 3: previously trained are source tasks 0 to 2 and adaptation tasks 1 and 2
        boundary = "adaptation_task_3"
        tasks = (0, 1, 2, 3, 4)
        expected = sum(q(default_level("B", t, boundary)) for t in tasks) / 5
        self.assertAlmostEqual(value_of(self.metrics, "retention", model="B", adaptation_task=3), expected, places=14)
        row = rows(self.metrics, "retention", model="B", adaptation_task=3)[0]
        self.assertEqual((row["n_previous_tasks"], row["previous_tasks"]), (5, [0, 1, 2, 3, 4]))

    def test_the_task_just_trained_is_excluded(self):
        row = rows(self.metrics, "retention", model="C", adaptation_task=1)[0]
        self.assertEqual(row["previous_tasks"], [0, 1, 2])
        self.assertAlmostEqual(row_value(row), sum(q(default_level("C", t, "adaptation_task_1")) for t in (0, 1, 2)) / 3, places=14)

    def test_the_fresh_student_has_no_retention_at_task_one(self):
        row = rows(self.metrics, "retention", model="D", adaptation_task=1)[0]
        self.assertIsInstance(row_value(row), Undefined)
        self.assertEqual(row["n_previous_tasks"], 0)
        second = rows(self.metrics, "retention", model="D", adaptation_task=2)[0]
        self.assertEqual(second["previous_tasks"], [3])
        self.assertAlmostEqual(row_value(second), q(default_level("D", 3, "adaptation_task_2")), places=15)


class ForgettingTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = compute_seed_metrics(protocol_raw(), ANALYSIS)

    ORDER = {
        "A": ["source_task_0", "source_task_1", "pre_adaptation"] + [f"adaptation_task_{k}" for k in range(1, 6)],
        "B": ["pre_adaptation"] + [f"adaptation_task_{k}" for k in range(1, 6)],
        "C": ["pre_adaptation"] + [f"adaptation_task_{k}" for k in range(1, 6)],
        "D": ["pre_adaptation"] + [f"adaptation_task_{k}" for k in range(1, 6)],
    }

    def start(self, model, task):
        if task >= 3:
            return f"adaptation_task_{task - 2}"
        if model == "A":
            return ("source_task_0", "source_task_1", "pre_adaptation")[task]
        return "pre_adaptation"

    def reference(self, model, task, boundary):
        names = self.ORDER[model]
        begin, now = names.index(self.start(model, task)), names.index(boundary)
        if now == begin:
            return None
        best = max(q(default_level(model, task, n)) for n in names[begin:now])
        return best - q(default_level(model, task, boundary))

    def test_every_forgetting_row_matches_an_independent_reference(self):
        checked = 0
        for row in self.metrics.tables["forgetting_tasks"]:
            expected = self.reference(row["model"], row["task_index"], row["boundary"])
            value = row_value(row)
            with self.subTest(model=row["model"], task=row["task_index"], boundary=row["boundary"]):
                if expected is None:
                    self.assertIsInstance(value, Undefined)
                else:
                    self.assertAlmostEqual(value, expected, places=12)
                checked += 1
        self.assertGreater(checked, 80)

    def test_unchanged_states_form_one_observation(self):
        for model in MODELS:
            labels = [r["boundary"] for r in rows(self.metrics, "forgetting_groups", model=model, task_group="source")]
            self.assertEqual(labels, self.ORDER[model], model)
        aliases = {tuple(r["boundary_aliases"]) for r in rows(self.metrics, "forgetting_groups", model="A", boundary="pre_adaptation")}
        self.assertEqual(aliases, {("source_task_2",)})
        aliases = {tuple(r["boundary_aliases"]) for r in rows(self.metrics, "forgetting_groups", model="B", boundary="pre_adaptation")}
        self.assertEqual(aliases, {("source_end",)})

    def test_source_tasks_of_the_fresh_student_are_excluded(self):
        self.assertFalse([r for r in rows(self.metrics, "forgetting_tasks", model="D") if r["task_index"] in SOURCE_TASKS])
        for row in rows(self.metrics, "forgetting_groups", model="D", task_group="source"):
            value = row_value(row)
            self.assertIsInstance(value, Undefined)
            self.assertIn("never trained on a source task", value.reason)

    def test_groups_are_reported_separately_at_the_headline_boundary(self):
        for model in ("A", "B", "C"):
            source = rows(self.metrics, "forgetting_groups", model=model, task_group="source", headline=True)[0]
            adaptation = rows(self.metrics, "forgetting_groups", model=model, task_group="adaptation", headline=True)[0]
            self.assertEqual(source["boundary"], "adaptation_task_5")
            self.assertEqual(adaptation["boundary"], "adaptation_task_5")
            self.assertAlmostEqual(row_value(source), 0.05, places=9)          # every source task is 0.05 below its best
            self.assertAlmostEqual(row_value(adaptation), 0.025, places=9)     # tasks 1 to 4 are 0.04, 0.03, 0.02, 0.01 below; task 5 is undefined
            self.assertEqual(adaptation["task_indices"], [3, 4, 5, 6])
        self.assertEqual(len(rows(self.metrics, "forgetting_groups", headline=True)), 8)

    def test_adaptation_forgetting_has_no_value_at_the_first_boundary(self):
        for model in MODELS:
            first = rows(self.metrics, "forgetting_groups", model=model, task_group="adaptation", boundary="adaptation_task_1")[0]
            self.assertIsInstance(row_value(first), Undefined)

    def test_negative_forgetting_stays_signed(self):
        def level(model, task, boundary):
            if model == "B" and task == 0 and boundary == "adaptation_task_2":
                return default_level(model, task, boundary) + 0.10          # a gain
            return default_level(model, task, boundary)

        metrics = compute_seed_metrics(protocol_raw(level=level), ANALYSIS)
        row = rows(metrics, "forgetting_tasks", model="B", task_index=0, boundary="adaptation_task_2")[0]
        # best earlier accuracy 0.90 (pre-adaptation), now 0.98: signed and not clipped
        self.assertAlmostEqual(row_value(row), 0.90 - 0.98, places=12)
        self.assertFalse([k for k in row if "transfer" in k.lower()])


class IncompleteAndInvalidRecordTests(unittest.TestCase):
    def test_a_missing_model_is_rejected(self):
        with self.assertRaisesRegex(IncompleteSeedError, "model D lacks boundaries"):
            compute_seed_metrics(protocol_raw(models=("A", "B", "C")), ANALYSIS)

    def test_a_missing_final_boundary_is_rejected(self):
        with self.assertRaisesRegex(IncompleteSeedError, "adaptation_task_5"):
            compute_seed_metrics(protocol_raw(adaptation_tasks=4), ANALYSIS)

    def test_incomplete_seed_error_is_a_metric_error(self):
        self.assertTrue(issubclass(IncompleteSeedError, MetricError))

    def test_a_missing_curve_point_makes_the_task_and_model_values_undefined(self):
        raw = protocol_raw()
        raw["evaluations"] = [e for e in raw["evaluations"] if not (
            e["kind"] == "curve_point" and e["model"] == "B" and e["task_index"] == 5 and e["task_update"] == 25)]
        metrics = compute_seed_metrics(raw, ANALYSIS)
        task = value_of(metrics, "task_metrics", model="B", adaptation_task=3, metric="lauc")
        self.assertIsInstance(task, Undefined)
        self.assertIn("incomplete learning curve", task.reason)
        self.assertIsInstance(value_of(metrics, "model_metrics", model="B", metric="lauc"), Undefined)
        self.assertIsInstance(value_of(metrics, "paired_seed_metrics", metric="lauc", quantity="B_minus_C"), Undefined)
        self.assertIsInstance(metrics.summary["delta_B_minus_C"], Undefined)
        self.assertEqual(rows(metrics, "model_metrics", model="B", metric="lauc")[0]["n_tasks_defined"], 4)
        # the other tasks keep their values, and model C is untouched
        self.assertIsInstance(value_of(metrics, "task_metrics", model="B", adaptation_task=2, metric="lauc"), float)
        self.assertIsInstance(value_of(metrics, "model_metrics", model="C", metric="lauc"), float)

    def test_a_task_with_no_curve_at_all_is_undefined(self):
        raw = protocol_raw()
        raw["evaluations"] = [e for e in raw["evaluations"] if not (
            e["kind"] == "curve_point" and e["model"] == "C" and e["task_index"] == 7)]
        metrics = compute_seed_metrics(raw, ANALYSIS)
        self.assertIsInstance(value_of(metrics, "model_metrics", model="C", metric="lauc"), Undefined)

    def test_a_duplicate_curve_point_is_rejected(self):
        raw = protocol_raw()
        extra = next(copy.deepcopy(e) for e in raw["evaluations"] if e["kind"] == "curve_point" and e["model"] == "B")
        extra["event"] = 10**6
        raw["evaluations"].append(extra)
        with self.assertRaisesRegex(MetricError, "duplicate"):
            compute_seed_metrics(raw, ANALYSIS)

    def test_an_unexpected_curve_update_is_rejected(self):
        raw = protocol_raw()
        extra = next(copy.deepcopy(e) for e in raw["evaluations"] if e["kind"] == "curve_point" and e["model"] == "B")
        extra.update(event=10**6, task_update=33)
        raw["evaluations"].append(extra)
        with self.assertRaises(MetricError):
            compute_seed_metrics(raw, ANALYSIS)

    def test_an_accuracy_that_disagrees_with_its_counts_is_rejected(self):
        raw = protocol_raw()
        raw["evaluations"][3]["accuracy"] = 0.123
        with self.assertRaisesRegex(MetricError, "correct / total"):
            compute_seed_metrics(raw, ANALYSIS)

    def test_invalid_counts_are_rejected(self):
        for change in ({"correct": 2001}, {"correct": -1}, {"total": 0}, {"correct": 1.5}):
            raw = protocol_raw()
            raw["evaluations"][3].update(change)
            with self.subTest(change=change):
                with self.assertRaises(MetricError):
                    compute_seed_metrics(raw, ANALYSIS)

    def test_non_finite_accuracy_is_rejected(self):
        for bad in (float("nan"), float("inf")):
            raw = protocol_raw()
            raw["evaluations"][3]["accuracy"] = bad
            with self.subTest(bad=bad):
                with self.assertRaises(MetricError):
                    compute_seed_metrics(raw, ANALYSIS)

    def test_a_record_of_another_seed_is_rejected(self):
        raw = protocol_raw()
        raw["evaluations"][5]["seed"] = 43
        with self.assertRaisesRegex(MetricError, "seed 43"):
            compute_seed_metrics(raw, ANALYSIS)
        raw = protocol_raw()
        raw["updates"][0]["seed"] = 43
        with self.assertRaises(MetricError):
            compute_seed_metrics(raw, ANALYSIS)

    def test_two_different_evaluations_of_one_state_are_rejected(self):
        raw = protocol_raw()
        for record in raw["evaluations"]:
            if record["model"] == "B" and record["boundary"] == "pre_adaptation" and record["task_index"] == 1:
                record["correct"] -= 1
                record["accuracy"] = record["correct"] / record["total"]
        with self.assertRaisesRegex(MetricError, "disagree"):
            compute_seed_metrics(raw, ANALYSIS)

    def test_a_missing_field_is_rejected(self):
        raw = protocol_raw()
        del raw["evaluations"][4]["correct"]
        with self.assertRaisesRegex(MetricError, "no field"):
            compute_seed_metrics(raw, ANALYSIS)

    def test_protocol_records_need_the_protocol_denominator(self):
        with self.assertRaisesRegex(MetricError, "frozen protocol"):
            compute_seed_metrics(make_raw(total=100, protocol=True), ANALYSIS)

    def test_a_reduced_synthetic_fixture_is_accepted_and_labeled(self):
        metrics = compute_seed_metrics(make_raw(total=100, protocol=False), ANALYSIS)
        self.assertFalse(metrics.protocol)
        self.assertFalse(metrics.summary["protocol"])
        row = metrics.tables["source_comparability"][0]
        self.assertEqual(row["total"], 300)
        self.assertEqual(row["limit_correct"], 6.0)

    def test_a_negative_gradient_norm_is_rejected(self):
        raw = protocol_raw()
        raw["updates"][2]["grad_norm"] = -1.0
        with self.assertRaises(MetricError):
            compute_seed_metrics(raw, ANALYSIS)
        raw = protocol_raw()
        raw["updates"][2]["grad_norm"] = float("nan")
        with self.assertRaises(MetricError):
            compute_seed_metrics(raw, ANALYSIS)

    def test_boundary_with_a_different_task_list_is_rejected(self):
        raw = protocol_raw()
        boundary = next(b for b in raw["boundaries"] if b["model"] == "B" and b["boundary"] == "adaptation_task_2")
        boundary["tasks_evaluated"] = [0, 1, 2]
        with self.assertRaisesRegex(MetricError, "evaluated tasks"):
            compute_seed_metrics(raw, ANALYSIS)


class GradientSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = protocol_raw()
        cls.metrics = compute_seed_metrics(cls.raw, ANALYSIS)

    def norms(self, model, phase, task):
        return [u["grad_norm"] for u in self.raw["updates"] if (u["model"], u["phase"], u["task_index"]) == (model, phase, task)]

    def test_task_level_summary_matches_a_reference(self):
        import statistics

        values = self.norms("C", "adaptation", 4)
        self.assertEqual(len(values), 100)
        base = dict(model="C", phase="adaptation", level="task", task_index=4)
        self.assertAlmostEqual(value_of(self.metrics, "grad_norm_summary", statistic="mean", **base), statistics.fmean(values), places=12)
        self.assertAlmostEqual(value_of(self.metrics, "grad_norm_summary", statistic="sd", **base), statistics.stdev(values), places=12)
        self.assertAlmostEqual(value_of(self.metrics, "grad_norm_summary", statistic="median", **base), statistics.median(values), places=12)
        self.assertEqual(value_of(self.metrics, "grad_norm_summary", statistic="max", **base), max(values))
        self.assertEqual(value_of(self.metrics, "grad_norm_summary", statistic="first_update", **base), values[0])
        self.assertEqual(rows(self.metrics, "grad_norm_summary", statistic="mean", **base)[0]["count"], 100)

    def test_phase_level_summary_covers_all_tasks_of_the_phase(self):
        values = [n for task in (3, 4, 5, 6, 7) for n in self.norms("A", "adaptation", task)]
        row = rows(self.metrics, "grad_norm_summary", model="A", phase="adaptation", level="phase", statistic="max")[0]
        self.assertEqual((row["count"], row_value(row)), (500, max(values)))
        first = rows(self.metrics, "grad_norm_summary", model="A", phase="adaptation", level="phase", statistic="first_update")[0]
        self.assertIsInstance(row_value(first), Undefined)

    def test_summaries_name_the_objective_and_comparability(self):
        source_b = rows(self.metrics, "grad_norm_summary", model="B", phase="source", level="phase", statistic="mean")[0]
        source_c = rows(self.metrics, "grad_norm_summary", model="C", phase="source", level="phase", statistic="mean")[0]
        self.assertEqual((source_b["objective"], source_c["objective"]), ("distillation", "cross_entropy"))
        self.assertFalse(source_b["cross_model_comparable"] or source_c["cross_model_comparable"])
        adaptation = rows(self.metrics, "grad_norm_summary", model="B", phase="adaptation", level="phase", statistic="mean")[0]
        self.assertEqual(adaptation["objective"], "cross_entropy")
        self.assertTrue(adaptation["cross_model_comparable"])

    def test_a_single_update_has_no_standard_deviation(self):
        raw = protocol_raw()
        keep = [u for u in raw["updates"] if not (u["model"] == "D" and u["task_index"] == 3 and u["task_update"] > 1)]
        raw["updates"] = keep
        metrics = compute_seed_metrics(raw, ANALYSIS)
        sd = rows(metrics, "grad_norm_summary", model="D", level="task", task_index=3, statistic="sd")[0]
        self.assertIsInstance(row_value(sd), Undefined)
        self.assertEqual(sd["count"], 1)


class DiagnosticsTableTests(unittest.TestCase):
    def test_overall_rows_combine_both_hidden_layers(self):
        raw = protocol_raw()
        metrics = compute_seed_metrics(raw, ANALYSIS)
        layers = [d for d in raw["diagnostics"] if d["model"] == "B" and d["boundary"] == "adaptation_task_2"]
        self.assertEqual(len(layers), 2)
        overall = value_of(metrics, "diagnostics_summary", model="B", boundary="adaptation_task_2", layer="all", metric="dead_fraction")
        self.assertAlmostEqual(overall, sum(d["dead_units"] for d in layers) / sum(d["width"] for d in layers), places=15)
        rank = value_of(metrics, "diagnostics_summary", model="B", boundary="adaptation_task_2", layer="all", metric="effective_rank")
        self.assertAlmostEqual(rank, sum(d["effective_rank"] for d in layers) / 2, places=15)
        raw_rows = rows(metrics, "diagnostics_summary", model="B", boundary="adaptation_task_2", layer="hidden_1", metric="effective_rank")
        self.assertEqual((raw_rows[0]["width"], raw_rows[0]["moment"]), (64, "end_of_adaptation_task_2"))
        self.assertEqual(rows(metrics, "diagnostics_summary", model="A", layer="hidden_1")[0]["width"], 256)

    def test_the_probe_must_be_identical_for_every_measurement(self):
        raw = protocol_raw()
        raw["diagnostics"][5]["probe_sha256"] = "q" * 64
        with self.assertRaisesRegex(MetricError, "probe differs"):
            compute_seed_metrics(raw, ANALYSIS)

    def test_diagnostics_are_optional_but_the_summary_says_so(self):
        metrics = compute_seed_metrics(protocol_raw(diagnostics=False), ANALYSIS)
        self.assertFalse(metrics.tables["diagnostics_summary"])
        self.assertFalse(metrics.summary["diagnostics_recorded"])
        self.assertIsNone(metrics.summary["probe_input_sha256"])
        recorded = compute_seed_metrics(protocol_raw(), ANALYSIS)
        self.assertTrue(recorded.summary["diagnostics_recorded"])
        self.assertEqual(recorded.summary["probe_input_sha256"], "p" * 64)

    def test_moments_follow_the_configuration(self):
        metrics = compute_seed_metrics(protocol_raw(), ANALYSIS)
        moments = {r["moment"] for r in rows(metrics, "diagnostics_summary", model="C")}
        self.assertEqual(moments, {"pre_adaptation"} | {f"end_of_adaptation_task_{k}" for k in range(1, 6)})
        self.assertFalse([r for r in metrics.tables["diagnostics_summary"] if r["boundary"].startswith("source")])


class SerializationOfTablesTests(unittest.TestCase):
    def test_tables_survive_a_json_round_trip_unchanged(self):
        metrics = compute_seed_metrics(protocol_raw(), ANALYSIS)
        for name, table in metrics.tables.items():
            text = json.dumps(table, allow_nan=False, sort_keys=True)
            self.assertEqual(json.loads(text), table, name)


if __name__ == "__main__":
    unittest.main()
