"""Cross-seed statistics against stdlib references and hand computations. No PyTorch is imported."""

import math
import statistics
import unittest

import support
from cc001.aggregation import (
    descriptive_statistics, interval_crossings, interval_position, paired_statistics, practical_magnitude,
    seed_status_report, summarize_rows,
)
from cc001.metrics import MetricError, Undefined, value_fields

ANALYSIS = support.make_config().analysis
SEEDS = (42, 43, 44, 45, 46)
T = 2.7764451


def by_seed(values, seeds=SEEDS):
    return dict(zip(seeds, values))


class PairedStatisticsTests(unittest.TestCase):
    def reference(self, values):
        mean = statistics.fmean(values)
        sd = statistics.stdev(values)                   # divisor n - 1
        error = sd / math.sqrt(len(values))
        return mean, sd, error, T * error

    def test_mean_sd_error_and_interval_match_the_reference(self):
        values = [-0.03, -0.01, 0.00, -0.02, -0.04]
        result = paired_statistics(by_seed(values), SEEDS, ANALYSIS)
        mean, sd, error, half = self.reference(values)
        self.assertAlmostEqual(result["mean"], -0.02, places=15)
        self.assertAlmostEqual(result["sd"], 0.015811388300841896, places=15)        # sqrt(0.001 / 4)
        self.assertAlmostEqual(result["standard_error"], 0.0070710678118654745, places=15)
        interval = result["confidence_interval"]
        self.assertAlmostEqual(interval["half_width"], 0.01963243157802162, places=14)
        self.assertAlmostEqual(interval["lower"], mean - half, places=14)
        self.assertAlmostEqual(interval["upper"], mean + half, places=14)
        self.assertAlmostEqual(interval["width"], 2 * half, places=14)
        self.assertEqual((result["n"], result["degrees_of_freedom"]), (5, 4))
        self.assertTrue(result["complete"])
        self.assertFalse(result["descriptive_only"])

    def test_sample_standard_deviation_uses_n_minus_one(self):
        values = [0.01, 0.03, 0.025, 0.04, 0.035]
        result = paired_statistics(by_seed(values), SEEDS, ANALYSIS)
        self.assertAlmostEqual(result["sd"], statistics.stdev(values), places=15)
        self.assertNotAlmostEqual(result["sd"], statistics.pstdev(values), places=4)
        self.assertAlmostEqual(result["standard_error"], statistics.stdev(values) / math.sqrt(5), places=15)
        self.assertNotAlmostEqual(result["standard_error"], statistics.stdev(values) / 5, places=4)

    def test_the_fixed_critical_value_comes_from_the_configuration(self):
        result = paired_statistics(by_seed([0.01] * 4 + [0.02]), SEEDS, ANALYSIS)
        self.assertEqual(result["t_critical"], 2.7764451)
        half = result["confidence_interval"]["half_width"]
        self.assertAlmostEqual(half, 2.7764451 * result["standard_error"], places=15)

    def test_direction_counts_and_sign(self):
        result = paired_statistics(by_seed([-0.03, 0.0, 0.01, -0.01, 0.02]), SEEDS, ANALYSIS)
        self.assertEqual({k: v for k, v in result["direction"].items() if k != "sign_of_mean"},
                         {"seeds_negative": 2, "seeds_zero": 1, "seeds_positive": 2})
        negative = paired_statistics(by_seed([-0.01] * 5), SEEDS, ANALYSIS)
        self.assertEqual(negative["direction"]["sign_of_mean"], "negative")
        self.assertEqual(paired_statistics(by_seed([0.01] * 5), SEEDS, ANALYSIS)["direction"]["sign_of_mean"], "positive")

    def test_interval_beyond_the_negative_bound(self):
        values = [-0.05, -0.06, -0.055, -0.052, -0.058]
        interval = paired_statistics(by_seed(values), SEEDS, ANALYSIS)["confidence_interval"]
        self.assertLess(interval["upper"], -0.02)
        self.assertEqual(interval["position"], "beyond_negative_bound")
        self.assertFalse(interval["contains_zero"])

    def test_interval_beyond_the_positive_bound(self):
        interval = paired_statistics(by_seed([0.05, 0.06, 0.055, 0.052, 0.058]), SEEDS, ANALYSIS)["confidence_interval"]
        self.assertEqual(interval["position"], "beyond_positive_bound")
        self.assertGreater(interval["lower"], 0.02)

    def test_interval_within_the_bounds_does_not_claim_equivalence(self):
        result = paired_statistics(by_seed([0.005, -0.004, 0.002, 0.0, 0.001]), SEEDS, ANALYSIS)
        interval = result["confidence_interval"]
        self.assertEqual(interval["position"], "within_bounds")
        self.assertTrue(interval["contains_zero"])
        self.assertIn("does not establish equivalence", interval["position_label"])
        self.assertEqual(result["practical_magnitude"]["point_estimate_position"], "within_bounds")
        self.assertFalse([key for key in result if "equivalen" in key.lower()])

    def test_overlapping_interval_is_inconclusive(self):
        result = paired_statistics(by_seed([-0.03, -0.01, 0.00, -0.02, -0.04]), SEEDS, ANALYSIS)
        interval = result["confidence_interval"]
        self.assertEqual(interval["position"], "overlaps_bounds")
        self.assertIn("inconclusive", interval["position_label"])
        # the point estimate sits at the bound, the interval excludes zero, and the three statements differ
        self.assertEqual(result["practical_magnitude"]["point_estimate_position"], "within_bounds")
        self.assertFalse(interval["contains_zero"])
        self.assertEqual(result["direction"]["sign_of_mean"], "negative")

    def test_direction_magnitude_and_uncertainty_are_separate_fields(self):
        result = paired_statistics(by_seed([0.03, 0.01, 0.06, 0.02, 0.05]), SEEDS, ANALYSIS)
        self.assertEqual(result["direction"]["sign_of_mean"], "positive")
        self.assertEqual(result["practical_magnitude"]["point_estimate_position"], "above_positive_bound")
        self.assertEqual(result["confidence_interval"]["position"], "overlaps_bounds")
        self.assertTrue(result["confidence_interval"]["lower"] < result["mean"] < result["confidence_interval"]["upper"])

    def test_interval_and_magnitude_boundaries(self):
        bounds, threshold = ANALYSIS.threshold_bounds, ANALYSIS.practical_threshold
        for estimate, expected in ((-0.0200001, "below_negative_bound"), (-0.02, "within_bounds"), (0.0, "within_bounds"),
                                   (0.02, "within_bounds"), (0.0200001, "above_positive_bound"),
                                   (0.02 + 4e-17, "within_bounds")):
            with self.subTest(estimate=estimate):
                self.assertEqual(practical_magnitude(estimate, bounds, threshold), expected)
        for low, high, expected in ((-0.05, -0.0201, "beyond_negative_bound"), (-0.05, -0.02, "overlaps_bounds"),
                                    (0.0201, 0.05, "beyond_positive_bound"), (0.02, 0.05, "overlaps_bounds"),
                                    (-0.02, 0.02, "within_bounds"), (-0.01, 0.01, "within_bounds"),
                                    (-0.03, 0.01, "overlaps_bounds"), (-0.05, 0.05, "overlaps_bounds")):
            with self.subTest(interval=(low, high)):
                self.assertEqual(interval_position(low, high, threshold), expected)
        with self.assertRaises(MetricError):
            interval_position(0.1, -0.1, threshold)
        with self.assertRaises(MetricError):
            practical_magnitude(0.0, (-0.01, 0.01), 0.02)

    def test_identical_values_give_a_zero_width_interval(self):
        result = paired_statistics(by_seed([0.01] * 5), SEEDS, ANALYSIS)
        self.assertEqual(result["sd"], 0.0)
        self.assertEqual(result["confidence_interval"]["width"], 0.0)

    def test_every_number_is_finite(self):
        result = paired_statistics(by_seed([0.01, -0.02, 0.0, 0.03, -0.04]), SEEDS, ANALYSIS)

        def walk(node):
            if isinstance(node, dict):
                for value in node.values():
                    yield from walk(value)
            elif isinstance(node, list):
                for value in node:
                    yield from walk(value)
            else:
                yield node

        for leaf in walk(result):
            if isinstance(leaf, float):
                self.assertTrue(math.isfinite(leaf))


class ReportingStatementTests(unittest.TestCase):
    """Direction, the interval and zero, observed magnitude, and the interval and the thresholds are four separate statements."""

    def statements(self, values, seeds=SEEDS):
        return paired_statistics(by_seed(values), seeds, ANALYSIS)

    def test_an_interval_that_excludes_zero_can_still_cross_a_threshold(self):
        result = self.statements([-0.03, -0.01, 0.00, -0.02, -0.04])
        interval, reporting = result["confidence_interval"], result["reporting"]
        self.assertAlmostEqual(interval["lower"], -0.0396324, places=6)
        self.assertAlmostEqual(interval["upper"], -0.0003676, places=6)
        self.assertTrue(interval["excludes_zero"])
        self.assertFalse(interval["contains_zero"])
        self.assertTrue(interval["crosses_negative_threshold"])
        self.assertFalse(interval["crosses_positive_threshold"])
        self.assertEqual(reporting["observed_direction"]["direction"], "negative")
        self.assertFalse(reporting["direction_uncertainty"]["interval_includes_zero"])
        self.assertTrue(reporting["practical_magnitude_uncertainty"]["crosses_negative_threshold"])
        self.assertFalse(reporting["practical_magnitude_uncertainty"]["crosses_positive_threshold"])
        self.assertIn("excludes zero", reporting["direction_uncertainty"]["statement"])
        self.assertIn("crosses the negative threshold (-0.0200) and does not cross the positive threshold (+0.0200)",
                      reporting["practical_magnitude_uncertainty"]["statement"])
        # uncertainty about direction and about practical magnitude are different statements
        self.assertNotEqual(reporting["direction_uncertainty"]["statement"], reporting["practical_magnitude_uncertainty"]["statement"])
        self.assertNotIn("threshold", reporting["direction_uncertainty"]["statement"])
        self.assertNotIn("zero", reporting["practical_magnitude_uncertainty"]["statement"])

    def test_the_four_statements_are_present_and_separate(self):
        reporting = self.statements([-0.03, -0.01, 0.00, -0.02, -0.04])["reporting"]
        self.assertEqual(sorted(reporting), ["direction_uncertainty", "limits", "observed_direction",
                                             "observed_practical_magnitude", "practical_magnitude_uncertainty"])
        self.assertIn("Observed direction", reporting["observed_direction"]["statement"])
        self.assertIn("B lower than C", reporting["observed_direction"]["statement"])
        self.assertIn("4 of 5 seeds below zero, 1 at zero, 0 above zero", reporting["observed_direction"]["statement"])
        self.assertIn("Observed practical magnitude", reporting["observed_practical_magnitude"]["statement"])
        self.assertIn("lies between -0.0200 and +0.0200", reporting["observed_practical_magnitude"]["statement"])

    def test_interval_beyond_a_threshold_crosses_neither_and_excludes_zero(self):
        result = self.statements([-0.05, -0.06, -0.055, -0.052, -0.058])
        interval = result["confidence_interval"]
        self.assertEqual((interval["excludes_zero"], interval["crosses_negative_threshold"], interval["crosses_positive_threshold"]),
                         (True, False, False))
        self.assertIn("crosses neither threshold and lies entirely beyond the negative threshold",
                      result["reporting"]["practical_magnitude_uncertainty"]["statement"])
        self.assertEqual(result["reporting"]["observed_practical_magnitude"]["position"], "below_negative_bound")

    def test_an_interval_around_zero_inside_the_thresholds_makes_no_equivalence_claim(self):
        result = self.statements([0.005, -0.004, 0.002, 0.0, 0.001])
        interval, reporting = result["confidence_interval"], result["reporting"]
        self.assertEqual((interval["contains_zero"], interval["excludes_zero"], interval["crosses_negative_threshold"],
                          interval["crosses_positive_threshold"]), (True, False, False, False))
        statement = reporting["practical_magnitude_uncertainty"]["statement"]
        self.assertIn("does not establish equivalence", statement)
        self.assertIn("includes zero", reporting["direction_uncertainty"]["statement"])

    def test_an_interval_that_crosses_both_thresholds(self):
        result = self.statements([-0.10, 0.12, -0.05, 0.08, 0.0])
        interval = result["confidence_interval"]
        self.assertEqual((interval["contains_zero"], interval["crosses_negative_threshold"], interval["crosses_positive_threshold"]),
                         (True, True, True))
        self.assertIn("crosses both thresholds", result["reporting"]["practical_magnitude_uncertainty"]["statement"])

    def test_an_interval_above_the_positive_threshold_that_crosses_it(self):
        result = self.statements([0.03, 0.01, 0.06, 0.02, 0.05])
        interval = result["confidence_interval"]
        self.assertTrue(interval["crosses_positive_threshold"] and not interval["crosses_negative_threshold"])
        self.assertEqual(result["reporting"]["observed_practical_magnitude"]["position"], "above_positive_bound")
        self.assertEqual(result["reporting"]["observed_direction"]["direction"], "positive")
        self.assertIn("B higher than C", result["reporting"]["observed_direction"]["statement"])

    def test_crossing_requires_the_threshold_to_lie_inside_the_interval(self):
        threshold = ANALYSIS.practical_threshold
        for low, high, expected in ((-0.0396, -0.0004, (True, False)), (-0.03, -0.01, (True, False)), (-0.02, 0.0, (False, False)),
                                    (-0.0201, 0.0, (True, False)), (0.0, 0.02, (False, False)), (0.0, 0.0201, (False, True)),
                                    (-0.05, 0.05, (True, True)), (-0.01, 0.01, (False, False)), (-0.05, -0.03, (False, False)),
                                    (0.03, 0.05, (False, False))):
            with self.subTest(interval=(low, high)):
                self.assertEqual(interval_crossings(low, high, threshold), expected)
        with self.assertRaises(MetricError):
            interval_crossings(0.1, -0.1, threshold)

    def test_an_incomplete_run_keeps_the_observed_statements_but_not_the_interval_statements(self):
        result = paired_statistics({42: -0.03, 43: -0.01, 44: 0.0}, SEEDS, ANALYSIS)
        reporting = result["reporting"]
        self.assertIn("descriptive: only 3 of 5 seeds", reporting["observed_direction"]["statement"])
        self.assertIsInstance(reporting["direction_uncertainty"], Undefined)
        self.assertIsInstance(reporting["practical_magnitude_uncertainty"], Undefined)
        self.assertIn("all 5 required seeds", reporting["direction_uncertainty"].reason)
        for field in ("excludes_zero", "crosses_negative_threshold", "crosses_positive_threshold"):
            self.assertIsInstance(result["confidence_interval"][field], Undefined, field)

    def test_no_seed_gives_undefined_statements(self):
        reporting = paired_statistics({}, SEEDS, ANALYSIS)["reporting"]
        for key in ("observed_direction", "direction_uncertainty", "observed_practical_magnitude", "practical_magnitude_uncertainty"):
            self.assertIsInstance(reporting[key], Undefined, key)

    def test_the_limits_exclude_equivalence_plasticity_claims_and_generalization(self):
        limits = " ".join(self.statements([-0.03, -0.01, 0.00, -0.02, -0.04])["reporting"]["limits"])
        self.assertIn("not hypothesis tests", limits)
        self.assertIn("No statistical equivalence is claimed", limits)
        self.assertIn("plasticity loss", limits)
        self.assertIn("separate statements", limits)

    def test_no_statement_claims_equivalence_or_a_conclusion(self):
        for values in ([-0.03, -0.01, 0.00, -0.02, -0.04], [0.005, -0.004, 0.002, 0.0, 0.001], [-0.05, -0.06, -0.055, -0.052, -0.058]):
            reporting = self.statements(values)["reporting"]
            for key in ("observed_direction", "direction_uncertainty", "observed_practical_magnitude", "practical_magnitude_uncertainty"):
                text = reporting[key]["statement"].lower()
                with self.subTest(values=values[:2], key=key):
                    for forbidden in ("significant", "proves", "equivalent", "confirm", "plasticity", "demonstrates"):
                        self.assertNotIn(forbidden, text)
                    if "equivalence" in text:
                        self.assertIn("does not establish equivalence", text)

    def test_the_frozen_position_labels_are_unchanged(self):
        interval = self.statements([-0.03, -0.01, 0.00, -0.02, -0.04])["confidence_interval"]
        self.assertEqual(interval["position"], "overlaps_bounds")
        self.assertIn("inconclusive with respect to the threshold", interval["position_label"])


class StatisticalUnitTests(unittest.TestCase):
    def test_task_level_values_cannot_stand_in_for_seeds(self):
        task_values = {task: 0.01 * task for task in range(25)}     # 5 seeds x 5 tasks, keyed by task
        with self.assertRaisesRegex(MetricError, "statistical unit is the experimental seed"):
            paired_statistics(task_values, SEEDS, ANALYSIS)
        keyed_by_pair = {(seed, task): 0.01 for seed in SEEDS for task in range(5)}
        with self.assertRaises(MetricError):
            paired_statistics(keyed_by_pair, SEEDS, ANALYSIS)

    def test_degrees_of_freedom_come_from_seeds_not_tasks(self):
        # seed-level values are means over five tasks. Each seed contributes one value, so n = 5 and df = 4.
        task_deltas = {seed: [0.01 * (i + 1) * (seed - 41) for i in range(5)] for seed in SEEDS}
        seed_level = {seed: statistics.fmean(values) for seed, values in task_deltas.items()}
        result = paired_statistics(seed_level, SEEDS, ANALYSIS)
        self.assertEqual((result["n"], result["degrees_of_freedom"]), (5, 4))
        pooled = [v for values in task_deltas.values() for v in values]
        self.assertNotAlmostEqual(result["sd"], statistics.stdev(pooled), places=3)
        self.assertEqual(result["statistical_unit"], "experimental_seed")
        self.assertTrue(any("not independent" in note for note in result["notes"]))

    def test_unrequired_seed_is_rejected(self):
        with self.assertRaises(MetricError):
            paired_statistics({42: 0.1, 99: 0.2}, SEEDS, ANALYSIS)

    def test_invalid_seed_values_are_rejected(self):
        for bad in (float("nan"), float("inf"), "0.1", None, True):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(MetricError):
                    paired_statistics({42: bad}, SEEDS, ANALYSIS)
        for seeds in ([], [42, 42], [42, "43"], [True]):
            with self.assertRaises(MetricError):
                paired_statistics({}, seeds, ANALYSIS)


class IncompleteAndSingleSeedTests(unittest.TestCase):
    def test_missing_seeds_remove_the_interval_but_keep_descriptive_values(self):
        values = {42: -0.03, 43: -0.01, 45: -0.02, 46: -0.04}
        result = paired_statistics(values, SEEDS, ANALYSIS)
        self.assertFalse(result["complete"])
        self.assertTrue(result["descriptive_only"])
        self.assertEqual(result["seeds_without_value"], [44])
        self.assertEqual(result["n"], 4)
        self.assertAlmostEqual(result["mean"], -0.025, places=15)
        self.assertAlmostEqual(result["sd"], statistics.stdev(values.values()), places=15)
        interval = result["confidence_interval"]
        for field in ("lower", "upper", "half_width", "width", "contains_zero", "position", "position_label"):
            self.assertIsInstance(interval[field], Undefined, field)
        self.assertIn("all 5 required seeds", interval["lower"].reason)
        self.assertIn("44", interval["lower"].reason)

    def test_an_undefined_seed_counts_as_missing_and_keeps_its_reason(self):
        values = {42: -0.03, 43: Undefined("seed failed: ResourceFailure"), 44: 0.0, 45: -0.02, 46: -0.04}
        result = paired_statistics(values, SEEDS, ANALYSIS)
        self.assertEqual(result["seeds_without_value"], [43])
        self.assertIn("ResourceFailure", result["seed_failure_reasons"]["43"])
        self.assertIsInstance(result["confidence_interval"]["lower"], Undefined)
        self.assertEqual([entry["seed"] for entry in result["per_seed"]], list(SEEDS))
        self.assertIsInstance(result["per_seed"][1]["value"], Undefined)

    def test_single_seed_is_descriptive_with_no_spread_or_interval(self):
        result = paired_statistics({42: -0.015}, SEEDS, ANALYSIS)
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["mean"], -0.015)
        self.assertIsInstance(result["sd"], Undefined)
        self.assertIsInstance(result["standard_error"], Undefined)
        self.assertIsInstance(result["confidence_interval"]["lower"], Undefined)
        self.assertTrue(result["descriptive_only"])
        self.assertEqual(result["practical_magnitude"]["point_estimate_position"], "within_bounds")
        self.assertEqual(result["seeds_without_value"], [43, 44, 45, 46])

    def test_no_seed_at_all(self):
        result = paired_statistics({}, SEEDS, ANALYSIS)
        self.assertEqual(result["n"], 0)
        for field in ("mean", "sd", "standard_error", "practical_magnitude"):
            self.assertIsInstance(result[field], Undefined, field)

    def test_four_present_seeds_never_get_a_five_seed_interval(self):
        result = paired_statistics({42: 0.1, 43: 0.1, 44: 0.1, 45: 0.1}, SEEDS, ANALYSIS)
        self.assertIsInstance(result["confidence_interval"]["position"], Undefined)

    def test_critical_value_for_five_seeds_is_not_used_for_other_group_sizes(self):
        three = (42, 43, 44)
        result = paired_statistics({42: 0.1, 43: 0.2, 44: 0.3}, three, ANALYSIS)
        self.assertFalse(result["complete"])
        self.assertIsInstance(result["confidence_interval"]["lower"], Undefined)


class DescriptiveAndTableTests(unittest.TestCase):
    def test_descriptive_statistics(self):
        result = descriptive_statistics({42: 0.5, 43: 0.7, 44: Undefined("no data")}, SEEDS)
        self.assertEqual(result["n_seeds_defined"], 2)
        self.assertAlmostEqual(result["mean"], 0.6, places=15)
        self.assertAlmostEqual(result["sd"], statistics.stdev([0.5, 0.7]), places=15)
        self.assertEqual((result["min"], result["max"]), (0.5, 0.7))
        self.assertEqual(result["seeds_without_value"], [44, 45, 46])
        self.assertEqual(result["undefined_reasons"], {"44": "no data"})
        single = descriptive_statistics({42: 0.5}, SEEDS)
        self.assertIsInstance(single["sd"], Undefined)

    def test_summarize_rows_groups_by_key_and_never_pools_keys(self):
        rows = []
        for seed, (b, c) in zip(SEEDS, [(0.9, 0.7), (0.8, 0.6), (0.85, 0.65), (0.95, 0.75), (0.7, 0.5)]):
            rows.append({"seed": seed, "model": "B", "boundary": "x", **value_fields(b)})
            rows.append({"seed": seed, "model": "C", "boundary": "x", **value_fields(c)})
        rows.append({"seed": 42, "model": "D", "boundary": "x", **value_fields(Undefined("no source tasks"))})
        summary = {row["model"]: row for row in summarize_rows(rows, ["model", "boundary"], SEEDS)}
        self.assertAlmostEqual(summary["B"]["mean"], 0.84, places=14)
        self.assertAlmostEqual(summary["C"]["mean"], 0.64, places=14)
        self.assertEqual(summary["D"]["n_seeds_defined"], 0)
        self.assertIsInstance(summary["D"]["mean"], Undefined)
        self.assertEqual(summary["D"]["undefined_reasons"], {"42": "no source tasks"})

    def test_a_repeated_key_within_a_seed_is_rejected(self):
        row = {"seed": 42, "model": "B", **value_fields(0.5)}
        with self.assertRaises(MetricError):
            summarize_rows([row, dict(row)], ["model"], SEEDS)

    def test_seed_status_report_names_every_seed(self):
        report = seed_status_report(SEEDS, [42, 43, 44], {45: "ResourceFailure: memory"}, [46])
        self.assertFalse(report["all_required_complete"])
        self.assertEqual(report["failed_seeds"], {"45": "ResourceFailure: memory"})
        self.assertEqual(report["absent_seeds"], [46])
        self.assertTrue(seed_status_report(SEEDS, SEEDS, {}, [])["all_required_complete"])
        self.assertEqual(seed_status_report(SEEDS, [42, 99], {}, [])["unexpected_seeds"], [99])


if __name__ == "__main__":
    unittest.main()
