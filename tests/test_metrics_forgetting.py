"""Source comparability, retention, and forgetting, on constructed accuracy histories.

No PyTorch is imported. A history is a list of ``Observation`` objects, one per evaluated model state.
"""

import unittest

import support  # noqa: F401
from cc001.metrics import (
    MetricError, Observation, Undefined, forgetting_group_rows, forgetting_task_rows, merge_observations,
    retention, source_comparability,
)

TOTAL = 2000
SOURCE = (0, 1, 2)
ADAPTATION = (3, 4, 5, 6, 7)


def counts(**accuracy_by_task):
    """``counts(t0=0.9, t3=0.5)`` -> {0: (1800, 2000), 3: (1000, 2000)}"""
    return {int(name[1:]): (round(value * TOTAL), TOTAL) for name, value in accuracy_by_task.items()}


def obs(names, update, sha, **accuracy):
    return Observation(tuple(names) if not isinstance(names, str) else (names,), update, sha, counts(**accuracy))


def rows_for(history, eligible, task, boundary=None):
    merged = merge_observations(history)
    rows = forgetting_task_rows(merged, eligible, SOURCE)
    return [r for r in rows if r["task_index"] == task and (boundary is None or r["boundary"] == boundary)]


class SourceComparabilityTests(unittest.TestCase):
    def test_tolerance_is_inclusive_at_exactly_120_of_6000(self):
        at = source_comparability(4000 + 120, 4000, 6000, 0.02)
        self.assertTrue(at["within_tolerance"])
        self.assertEqual((at["difference_correct"], at["limit_correct"]), (120, 120.0))
        over = source_comparability(4000 + 121, 4000, 6000, 0.02)
        self.assertFalse(over["within_tolerance"])

    def test_negative_difference_and_symmetry(self):
        below = source_comparability(4000 - 120, 4000, 6000, 0.02)
        self.assertTrue(below["within_tolerance"])
        self.assertEqual(below["difference_correct"], -120)
        self.assertLess(below["difference"], 0.0)
        self.assertAlmostEqual(below["abs_difference"], 0.02, places=15)
        self.assertFalse(source_comparability(4000 - 121, 4000, 6000, 0.02)["within_tolerance"])

    def test_reports_accuracies_and_counts(self):
        result = source_comparability(5400, 5100, 6000, 0.02)
        self.assertEqual((result["accuracy_b"], result["accuracy_c"]), (0.9, 0.85))
        self.assertAlmostEqual(result["difference"], 0.05, places=15)
        self.assertFalse(result["within_tolerance"])
        self.assertEqual((result["correct_b"], result["correct_c"], result["total"]), (5400, 5100, 6000))

    def test_integer_arithmetic_avoids_a_floating_point_boundary_error(self):
        # In binary floating point 0.29 * 100 is 28.999999999999996, so a float comparison would reject 29.
        self.assertGreater(29, 0.29 * 100)
        result = source_comparability(79, 50, 100, 0.29)
        self.assertEqual(result["difference_correct"], 29)
        self.assertTrue(result["within_tolerance"])

    def test_zero_tolerance_requires_equal_counts(self):
        self.assertTrue(source_comparability(10, 10, 20, 0)["within_tolerance"])
        self.assertFalse(source_comparability(11, 10, 20, 0)["within_tolerance"])

    def test_invalid_inputs_are_rejected(self):
        for args in ((-1, 5, 10, 0.02), (11, 5, 10, 0.02), (5, 5, 0, 0.02), (5.5, 5, 10, 0.02), (True, 5, 10, 0.02),
                     (5, 5, 10, -0.02)):
            with self.subTest(args=args):
                with self.assertRaises(MetricError):
                    source_comparability(*args)

    def test_reduced_denominator_uses_the_same_rule(self):
        # A reduced synthetic fixture: 3 source tasks x 100 validation examples.
        self.assertTrue(source_comparability(206, 200, 300, 0.02)["within_tolerance"])
        self.assertFalse(source_comparability(207, 200, 300, 0.02)["within_tolerance"])


class RetentionTests(unittest.TestCase):
    def test_mean_over_previously_trained_tasks(self):
        accuracy = {0: 0.9, 1: 0.8, 2: 0.7, 3: 0.95, 4: 0.5}
        self.assertAlmostEqual(retention(accuracy, [0, 1, 2]), 0.8, places=15)
        self.assertAlmostEqual(retention(accuracy, [0, 1, 2, 3]), (0.9 + 0.8 + 0.7 + 0.95) / 4, places=15)

    def test_untrained_task_accuracy_never_enters_the_mean(self):
        accuracy = {0: 0.9, 1: 0.8, 2: 0.7, 3: 0.1, 4: 0.1}
        self.assertAlmostEqual(retention(accuracy, [0, 1, 2]), 0.8, places=15)

    def test_no_previous_task_is_undefined_not_zero(self):
        result = retention({3: 0.9}, [])
        self.assertIsInstance(result, Undefined)
        self.assertIn("no earlier task", result.reason)

    def test_invalid_inputs(self):
        with self.assertRaises(MetricError):
            retention({0: 0.9}, [0, 1])
        with self.assertRaises(MetricError):
            retention({0: 0.9, 1: 0.9}, [0, 0])
        with self.assertRaises(MetricError):
            retention({0: 1.5}, [0])
        with self.assertRaises(MetricError):
            retention({0: float("nan")}, [0])


class ForgettingDefinitionTests(unittest.TestCase):
    def test_hand_computed_maximum_over_earlier_eligible_boundaries(self):
        history = [
            obs("b0", 10, "s0", t0=0.90),
            obs("b1", 20, "s1", t0=0.95),
            obs("b2", 30, "s2", t0=0.85),
            obs("b3", 40, "s3", t0=0.80),
        ]
        rows = rows_for(history, {0: "b0"}, 0)
        values = [r["forgetting"] for r in rows]
        self.assertIsInstance(values[0], Undefined)
        self.assertAlmostEqual(values[1], 0.90 - 0.95, places=15)   # negative: best so far is still 0.90
        self.assertAlmostEqual(values[2], 0.95 - 0.85, places=15)
        self.assertAlmostEqual(values[3], 0.95 - 0.80, places=15)
        self.assertEqual([r["max_prior_accuracy"] for r in rows[1:]], [0.90, 0.95, 0.95])
        self.assertEqual(rows[3]["max_prior_boundary"], "b1")

    def test_the_current_boundary_is_excluded_from_the_maximum(self):
        history = [obs("b0", 10, "s0", t0=0.5), obs("b1", 20, "s1", t0=0.9)]
        row = rows_for(history, {0: "b0"}, 0)[1]
        self.assertEqual(row["max_prior_accuracy"], 0.5)
        self.assertAlmostEqual(row["forgetting"], -0.4, places=15)

    def test_negative_values_are_signed_and_not_clipped_or_relabelled(self):
        history = [obs("b0", 10, "s0", t0=0.60), obs("b1", 20, "s1", t0=0.75)]
        row = rows_for(history, {0: "b0"}, 0)[1]
        self.assertAlmostEqual(row["forgetting"], -0.15, places=15)
        self.assertLess(row["forgetting"], 0.0)
        self.assertFalse([key for key in row if "transfer" in key.lower()])
        self.assertFalse(any(isinstance(v, str) and "transfer" in v.lower() for v in row.values()
                             if not isinstance(v, (list, dict))))

    def test_signed_values_show_gains_and_losses_in_a_group(self):
        history = [
            obs("b0", 10, "s0", t0=0.80, t1=0.80),
            obs("b1", 20, "s1", t0=0.90, t1=0.70),
        ]
        merged = merge_observations(history)
        tasks = forgetting_task_rows(merged, {0: "b0", 1: "b0"}, SOURCE)
        groups = forgetting_group_rows(merged, tasks, {0: "b0", 1: "b0"}, SOURCE, ADAPTATION)
        source = [g for g in groups if g["task_group"] == "source" and g["boundary"] == "b1"][0]
        self.assertAlmostEqual(source["forgetting"], 0.0, places=15)  # the mean hides a gain and a loss
        per_task = sorted((r["task_index"], round(r["forgetting"], 12)) for r in tasks if r["boundary"] == "b1")
        self.assertEqual(per_task, [(0, -0.1), (1, 0.1)])

    def test_first_eligible_observation_is_undefined_not_zero(self):
        history = [obs("b0", 10, "s0", t0=0.9), obs("b1", 20, "s1", t0=0.9)]
        rows = rows_for(history, {0: "b0"}, 0)
        self.assertIsInstance(rows[0]["forgetting"], Undefined)
        self.assertIn("first eligible", rows[0]["forgetting"].reason)
        self.assertEqual(rows[0]["n_prior_observations"], 0)
        self.assertEqual(rows[1]["forgetting"], 0.0)  # a real zero is a defined value

    def test_task_has_no_row_before_it_was_trained(self):
        history = [
            obs("b0", 10, "s0", t0=0.9, t3=0.1),            # task 3 is evaluated but not trained yet
            obs("b1", 20, "s1", t0=0.8, t3=0.7),            # task 3 finishes training here
            obs("b2", 30, "s2", t0=0.7, t3=0.6),
        ]
        eligible = {0: "b0", 3: "b1"}
        rows = forgetting_task_rows(merge_observations(history), eligible, SOURCE)
        task3 = [r for r in rows if r["task_index"] == 3]
        self.assertEqual([r["boundary"] for r in task3], ["b1", "b2"])
        self.assertIsInstance(task3[0]["forgetting"], Undefined)
        self.assertAlmostEqual(task3[1]["forgetting"], 0.1, places=15)   # the 0.1 before training is ignored

    def test_never_trained_tasks_produce_no_rows(self):
        history = [obs("b0", 10, "s0", t0=0.9, t1=0.1), obs("b1", 20, "s1", t0=0.9, t1=0.1)]
        rows = forgetting_task_rows(merge_observations(history), {0: "b0"}, SOURCE)
        self.assertEqual({r["task_index"] for r in rows}, {0})

    def test_missing_evaluation_of_an_eligible_task_is_an_error(self):
        history = [obs("b0", 10, "s0", t0=0.9), obs("b1", 20, "s1")]
        with self.assertRaises(MetricError):
            forgetting_task_rows(merge_observations(history), {0: "b0"}, SOURCE)
        history = [obs("b0", 10, "s0", t0=0.9), obs("b1", 20, "s1", t0=0.8), obs("b2", 30, "s2", t0=0.8, t1=0.5)]
        with self.assertRaises(MetricError):
            forgetting_task_rows(merge_observations(history), {0: "b0", 1: "b0"}, SOURCE)

    def test_unknown_ledger_boundary_is_an_error(self):
        with self.assertRaises(MetricError):
            forgetting_task_rows(merge_observations([obs("b0", 10, "s0", t0=0.9)]), {0: "nowhere"}, SOURCE)


class DuplicateBoundaryTests(unittest.TestCase):
    def test_repeated_evaluation_of_an_unchanged_state_is_one_observation(self):
        history = [
            obs("source_end", 300, "state", t0=0.9, t1=0.8, t2=0.7),
            obs("pre_adaptation", 300, "state", t0=0.9, t1=0.8, t2=0.7, t3=0.1, t4=0.1),
            obs("adaptation_task_1", 400, "next", t0=0.85, t1=0.8, t2=0.7, t3=0.9),
        ]
        merged = merge_observations(history)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].names, ("source_end", "pre_adaptation"))
        self.assertEqual(merged[0].label, "pre_adaptation")
        self.assertEqual(merged[0].aliases, ("source_end",))
        self.assertEqual(sorted(merged[0].counts), [0, 1, 2, 3, 4])

    def test_merging_prevents_an_artificial_forgetting_opportunity(self):
        history = [
            obs("source_end", 300, "state", t0=0.9),
            obs("pre_adaptation", 300, "state", t0=0.9),
            obs("adaptation_task_1", 400, "next", t0=0.7),
        ]
        rows = forgetting_task_rows(merge_observations(history), {0: "source_end"}, SOURCE)
        self.assertEqual([r["boundary"] for r in rows], ["pre_adaptation", "adaptation_task_1"])
        self.assertEqual(rows[1]["n_prior_observations"], 1)
        self.assertAlmostEqual(rows[1]["forgetting"], 0.2, places=15)

    def test_a_duplicate_cannot_raise_the_maximum(self):
        once = [obs("a", 10, "s0", t0=0.8), obs("b", 20, "s1", t0=0.7)]
        twice = [obs("a", 10, "s0", t0=0.8), obs("a2", 10, "s0", t0=0.8), obs("b", 20, "s1", t0=0.7)]
        first = forgetting_task_rows(merge_observations(once), {0: "a"}, SOURCE)
        second = forgetting_task_rows(merge_observations(twice), {0: "a2"}, SOURCE)
        self.assertEqual([r["forgetting"] for r in first[1:]], [r["forgetting"] for r in second[1:]])
        self.assertEqual(second[1]["n_prior_observations"], 1)

    def test_eligibility_may_name_any_alias_of_a_merged_observation(self):
        history = [obs("source_task_2", 300, "s", t2=0.7), obs("pre_adaptation", 300, "s", t2=0.7),
                   obs("adaptation_task_1", 400, "n", t2=0.6)]
        rows = forgetting_task_rows(merge_observations(history), {2: "source_task_2"}, SOURCE)
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[1]["forgetting"], 0.1, places=15)

    def test_disagreeing_evaluations_of_one_state_are_rejected(self):
        history = [obs("a", 10, "s", t0=0.80), obs("b", 10, "s", t0=0.81)]
        with self.assertRaisesRegex(MetricError, "disagree"):
            merge_observations(history)

    def test_one_boundary_name_for_two_states_is_rejected(self):
        with self.assertRaisesRegex(MetricError, "two different model states"):
            merge_observations([obs("a", 10, "s0", t0=0.8), obs("b", 20, "s1", t0=0.8), obs("a", 30, "s2", t0=0.8)])

    def test_observations_out_of_training_order_are_rejected(self):
        with self.assertRaisesRegex(MetricError, "training order"):
            merge_observations([obs("a", 20, "s1", t0=0.8), obs("b", 10, "s0", t0=0.8)])

    def test_different_states_at_equal_update_counts_are_kept_apart(self):
        merged = merge_observations([obs("a", 10, "s0", t0=0.8), obs("b", 10, "s1", t0=0.8)])
        self.assertEqual(len(merged), 2)

    def test_invalid_observations_are_rejected(self):
        with self.assertRaises(MetricError):
            Observation((), 0, "s", {})
        with self.assertRaises(MetricError):
            Observation(("a",), 0, "s", {0: (5, 4)})
        with self.assertRaises(MetricError):
            Observation(("a",), -1, "s", {0: (1, 2)})


class SourceTaskExclusionTests(unittest.TestCase):
    """The fresh student never trains on a source task, so source tasks never enter its forgetting."""

    def history(self):
        return [
            obs("pre_adaptation", 0, "init", t0=0.1, t1=0.1, t2=0.1, t3=0.1, t4=0.1, t5=0.1, t6=0.1, t7=0.1),
            obs("adaptation_task_1", 100, "s1", t0=0.3, t1=0.3, t2=0.3, t3=0.8),
            obs("adaptation_task_2", 200, "s2", t0=0.2, t1=0.2, t2=0.2, t3=0.7, t4=0.85),
        ]

    def test_source_tasks_are_excluded_even_though_they_were_evaluated(self):
        eligible = {3: "adaptation_task_1", 4: "adaptation_task_2"}
        merged = merge_observations(self.history())
        rows = forgetting_task_rows(merged, eligible, SOURCE)
        self.assertEqual({r["task_index"] for r in rows}, {3, 4})
        self.assertTrue(all(r["task_group"] == "adaptation" for r in rows))

    def test_source_group_is_undefined_with_a_reason_for_every_boundary(self):
        eligible = {3: "adaptation_task_1", 4: "adaptation_task_2"}
        merged = merge_observations(self.history())
        tasks = forgetting_task_rows(merged, eligible, SOURCE)
        groups = forgetting_group_rows(merged, tasks, eligible, SOURCE, ADAPTATION)
        source = [g for g in groups if g["task_group"] == "source"]
        self.assertEqual(len(source), 3)
        for group in source:
            self.assertIsInstance(group["forgetting"], Undefined)
            self.assertIn("never trained on a source task", group["forgetting"].reason)
            self.assertEqual(group["n_tasks"], 0)

    def test_adaptation_group_has_no_value_until_a_second_boundary_exists(self):
        eligible = {3: "adaptation_task_1", 4: "adaptation_task_2"}
        merged = merge_observations(self.history())
        tasks = forgetting_task_rows(merged, eligible, SOURCE)
        groups = {(g["boundary"], g["task_group"]): g for g in forgetting_group_rows(merged, tasks, eligible, SOURCE, ADAPTATION)}
        self.assertIn("no adaptation task had finished", groups[("pre_adaptation", "adaptation")]["forgetting"].reason)
        self.assertIn("first eligible", groups[("adaptation_task_1", "adaptation")]["forgetting"].reason)
        second = groups[("adaptation_task_2", "adaptation")]
        self.assertAlmostEqual(second["forgetting"], 0.8 - 0.7, places=15)   # task 4 is at its first observation
        self.assertEqual(second["task_indices"], [3])


class GroupSeparationTests(unittest.TestCase):
    def test_source_and_adaptation_forgetting_are_reported_separately(self):
        history = [
            obs("pre_adaptation", 300, "s0", t0=0.9, t1=0.9, t2=0.9),
            obs("adaptation_task_1", 400, "s1", t0=0.8, t1=0.9, t2=0.9, t3=0.7),
            obs("adaptation_task_2", 500, "s2", t0=0.7, t1=0.9, t2=0.9, t3=0.6, t4=0.8),
            obs("adaptation_task_3", 600, "s3", t0=0.7, t1=0.9, t2=0.8, t3=0.65, t4=0.7, t5=0.9),
        ]
        eligible = {0: "pre_adaptation", 1: "pre_adaptation", 2: "pre_adaptation",
                    3: "adaptation_task_1", 4: "adaptation_task_2", 5: "adaptation_task_3"}
        merged = merge_observations(history)
        tasks = forgetting_task_rows(merged, eligible, SOURCE)
        groups = {(g["boundary"], g["task_group"]): g for g in forgetting_group_rows(merged, tasks, eligible, SOURCE, ADAPTATION)}
        final_source = groups[("adaptation_task_3", "source")]
        final_adaptation = groups[("adaptation_task_3", "adaptation")]
        # source: F0 = 0.9 - 0.7, F1 = 0, F2 = 0.9 - 0.8
        self.assertAlmostEqual(final_source["forgetting"], (0.2 + 0.0 + 0.1) / 3, places=14)
        # adaptation: F3 = 0.7 - 0.65, F4 = 0.8 - 0.7, task 5 is at its first observation
        self.assertAlmostEqual(final_adaptation["forgetting"], (0.05 + 0.1) / 2, places=14)
        self.assertEqual(final_adaptation["task_indices"], [3, 4])
        self.assertEqual(final_source["task_indices"], [0, 1, 2])
        self.assertNotAlmostEqual(final_source["forgetting"], final_adaptation["forgetting"], places=3)

    def test_group_mean_uses_only_defined_values(self):
        history = [obs("b0", 1, "s0", t0=0.5), obs("b1", 2, "s1", t0=0.4, t1=0.9)]
        eligible = {0: "b0", 1: "b1"}
        merged = merge_observations(history)
        tasks = forgetting_task_rows(merged, eligible, SOURCE)
        group = [g for g in forgetting_group_rows(merged, tasks, eligible, SOURCE, ADAPTATION)
                 if g["boundary"] == "b1" and g["task_group"] == "source"][0]
        self.assertAlmostEqual(group["forgetting"], 0.1, places=15)   # task 1 is undefined and is not counted as zero
        self.assertEqual(group["n_tasks"], 1)


if __name__ == "__main__":
    unittest.main()
