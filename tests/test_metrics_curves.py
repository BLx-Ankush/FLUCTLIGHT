"""LAUC and the per-curve metrics, against hand computations and an independent NumPy reference.

No PyTorch is imported. Curves here are small constructed examples.
"""

import math
import unittest

import numpy as np

import support  # noqa: F401  (puts the package on the path)
from cc001.metrics import (
    CurveError, MetricError, Undefined, curve_metrics, lauc, lauc_weights, mean_over_tasks, paired_difference,
    validate_curve,
)

GRID = (0, 10, 25, 50, 75, 100)
WEIGHTS = (0.05, 0.125, 0.2, 0.25, 0.25, 0.125)  # the table in metrics.md


def reference_lauc(updates, accuracies, budget):
    """An independent reference: NumPy's trapezoid rule over updates, divided by the budget."""
    return float(np.trapezoid(accuracies, updates)) / budget


def points(updates, accuracies):
    return list(zip(updates, accuracies))


class LaucTests(unittest.TestCase):
    def test_frozen_grid_matches_the_documented_weights(self):
        weights = lauc_weights(GRID, 100)
        for got, want in zip(weights, WEIGHTS):
            self.assertAlmostEqual(got, want, places=15)
        self.assertAlmostEqual(sum(weights), 1.0, places=15)

    def test_hand_computed_curve_on_the_frozen_grid(self):
        accuracy = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9)
        # trapezoid areas 5.5 + 9.75 + 18.75 + 20.625 + 21.875 = 76.5, divided by 100
        self.assertAlmostEqual(lauc(points(GRID, accuracy), 100, GRID), 0.765, places=14)
        weighted = sum(w * a for w, a in zip(WEIGHTS, accuracy))
        self.assertAlmostEqual(lauc(points(GRID, accuracy), 100, GRID), weighted, places=14)
        self.assertAlmostEqual(lauc(points(GRID, accuracy), 100, GRID), reference_lauc(GRID, accuracy, 100), places=14)

    def test_irregular_spacing_uses_the_update_distances(self):
        updates, accuracy = (0, 2, 5, 6, 20), (0.1, 0.5, 0.6, 0.2, 0.9)
        # areas 0.6 + 1.65 + 0.4 + 7.7 = 10.35, divided by 20
        self.assertAlmostEqual(lauc(points(updates, accuracy), 20, updates), 0.5175, places=14)
        self.assertAlmostEqual(lauc(points(updates, accuracy), 20), reference_lauc(updates, accuracy, 20), places=14)
        # equal spacing would give the plain mean of the endpoints' trapezoids, which differs
        plain = sum((a + b) / 2 for a, b in zip(accuracy, accuracy[1:])) / 4
        self.assertNotAlmostEqual(lauc(points(updates, accuracy), 20), plain, places=3)

    def test_irregular_weights_sum_to_one(self):
        for updates, budget in (((0, 2, 5, 6, 20), 20), ((0, 1, 99, 100), 100), ((0, 100), 100)):
            with self.subTest(updates=updates):
                self.assertAlmostEqual(sum(lauc_weights(updates, budget)), 1.0, places=15)

    def test_constant_curve_returns_the_constant(self):
        for value in (0.0, 0.1, 0.3, 0.7312, 1.0):
            for updates, budget in ((GRID, 100), ((0, 2, 5, 6, 20), 20), ((0, 1, 3, 5), 5)):
                with self.subTest(value=value, updates=updates):
                    self.assertEqual(lauc(points(updates, [value] * len(updates)), budget, updates), value)

    def test_linear_curves_give_the_midpoint_for_any_spacing(self):
        for updates, budget in ((GRID, 100), ((0, 3, 4, 90, 100), 100), ((0, 100), 100)):
            with self.subTest(updates=updates):
                rising = [0.2 + 0.6 * u / budget for u in updates]
                self.assertAlmostEqual(lauc(points(updates, rising), budget, updates), 0.5, places=14)
                falling = [0.9 - 0.8 * u / budget for u in updates]
                self.assertAlmostEqual(lauc(points(updates, falling), budget, updates), 0.5, places=14)

    def test_bounds_of_lauc(self):
        self.assertEqual(lauc(points(GRID, [0.0] * 6), 100, GRID), 0.0)
        self.assertEqual(lauc(points(GRID, [1.0] * 6), 100, GRID), 1.0)

    def test_reduced_budget_curve(self):
        updates = (0, 1, 3, 5)
        accuracy = (0.2, 0.4, 0.6, 0.7)
        self.assertAlmostEqual(lauc(points(updates, accuracy), 5, updates), reference_lauc(updates, accuracy, 5), places=14)

    def test_integer_numpy_and_float_inputs_agree(self):
        accuracy = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9])
        mixed = [(np.int64(u), np.float64(a)) for u, a in zip(GRID, accuracy)]
        self.assertEqual(lauc(mixed, 100, GRID), lauc(points(GRID, accuracy.tolist()), 100, GRID))


class AdjustedAndEndpointTests(unittest.TestCase):
    ACCURACY = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9)

    def test_adjusted_lauc_subtracts_the_initial_accuracy(self):
        metrics = curve_metrics(points(GRID, self.ACCURACY), 100, GRID)
        self.assertAlmostEqual(metrics["adjusted_lauc"], 0.765 - 0.5, places=14)
        weighted = sum(w * (a - self.ACCURACY[0]) for w, a in zip(WEIGHTS, self.ACCURACY))
        self.assertAlmostEqual(metrics["adjusted_lauc"], weighted, places=14)

    def test_adjusted_lauc_range_and_sign(self):
        down = curve_metrics(points(GRID, (0.9, 0.8, 0.7, 0.6, 0.5, 0.4)), 100, GRID)
        self.assertLess(down["adjusted_lauc"], 0.0)
        flat = curve_metrics(points(GRID, [0.6] * 6), 100, GRID)
        self.assertEqual(flat["adjusted_lauc"], 0.0)
        extreme = curve_metrics(points(GRID, (0.0, 1, 1, 1, 1, 1)), 100, GRID)
        self.assertLessEqual(extreme["adjusted_lauc"], 1.0)
        self.assertAlmostEqual(extreme["adjusted_lauc"], 0.95, places=14)

    def test_initial_final_and_improvement(self):
        metrics = curve_metrics(points(GRID, self.ACCURACY), 100, GRID)
        self.assertEqual(metrics["initial_accuracy"], 0.5)
        self.assertEqual(metrics["final_accuracy"], 0.9)
        self.assertAlmostEqual(metrics["improvement"], 0.4, places=15)
        worse = curve_metrics(points(GRID, (0.9, 0.9, 0.8, 0.8, 0.7, 0.6)), 100, GRID)
        self.assertAlmostEqual(worse["improvement"], -0.3, places=15)

    def test_curve_metrics_use_the_curve_ends_not_a_maximum(self):
        metrics = curve_metrics(points(GRID, (0.5, 0.95, 0.7, 0.7, 0.7, 0.6)), 100, GRID)
        self.assertEqual((metrics["initial_accuracy"], metrics["final_accuracy"]), (0.5, 0.6))

    def test_delta_adjusted_identity(self):
        # Delta_adj = Delta - (mean initial_B - mean initial_C)
        curves_b = [(0.50, 0.6, 0.7, 0.8, 0.85, 0.9), (0.3, 0.4, 0.5, 0.6, 0.7, 0.75)]
        curves_c = [(0.40, 0.5, 0.65, 0.7, 0.8, 0.85), (0.2, 0.35, 0.5, 0.6, 0.65, 0.7)]
        b = [curve_metrics(points(GRID, c), 100, GRID) for c in curves_b]
        c = [curve_metrics(points(GRID, x), 100, GRID) for x in curves_c]
        delta = sum(m["lauc"] for m in b) / 2 - sum(m["lauc"] for m in c) / 2
        delta_adj = sum(m["adjusted_lauc"] for m in b) / 2 - sum(m["adjusted_lauc"] for m in c) / 2
        offset = sum(m["initial_accuracy"] for m in b) / 2 - sum(m["initial_accuracy"] for m in c) / 2
        self.assertAlmostEqual(delta_adj, delta - offset, places=14)


class InvalidCurveTests(unittest.TestCase):
    def reject(self, curve, kind, expected=GRID, budget=100):
        with self.assertRaises(CurveError) as context:
            lauc(curve, budget, expected)
        self.assertEqual(context.exception.kind, kind, str(context.exception))

    def test_missing_point_is_rejected_not_interpolated(self):
        full = points(GRID, (0.5, 0.6, 0.7, 0.8, 0.85, 0.9))
        for drop in range(6):
            with self.subTest(dropped_update=GRID[drop]):
                self.reject([p for i, p in enumerate(full) if i != drop], "missing")

    def test_incomplete_curve_without_a_schedule_is_rejected(self):
        self.reject(points((0, 10, 25), (0.5, 0.6, 0.7)), "missing", expected=None)
        self.reject(points((10, 100), (0.5, 0.6)), "missing", expected=None)
        self.reject(points((0,), (0.5,)), "missing", expected=None)
        self.reject([], "missing", expected=None)

    def test_duplicate_updates_are_rejected(self):
        self.reject(points((0, 10, 10, 25, 50, 75, 100), (0.5, 0.6, 0.6, 0.7, 0.8, 0.85, 0.9)), "duplicate")
        self.reject(points((0, 0, 100), (0.5, 0.5, 0.9)), "duplicate", expected=None)

    def test_unordered_points_are_rejected(self):
        self.reject(points((0, 25, 10, 50, 75, 100), (0.5, 0.7, 0.6, 0.8, 0.85, 0.9)), "unordered")
        self.reject(list(reversed(points(GRID, (0.5, 0.6, 0.7, 0.8, 0.85, 0.9)))), "unordered")

    def test_unexpected_updates_are_rejected(self):
        self.reject(points((0, 10, 25, 30, 50, 75, 100), (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)), "unexpected")
        self.reject(points((0, 50, 120), (0.5, 0.7, 0.9)), "unexpected", expected=None)

    def test_invalid_accuracy_is_rejected(self):
        base = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9]
        for bad in (float("nan"), float("inf"), float("-inf"), 1.0000001, -0.0000001, 2, -1, True, "0.5", None):
            curve = list(base)
            curve[2] = bad
            with self.subTest(bad=repr(bad)):
                self.reject(points(GRID, curve), "invalid_accuracy")

    def test_invalid_updates_are_rejected(self):
        for bad in (-1, 1.5, True, "10", None):
            curve = points(GRID, (0.5, 0.6, 0.7, 0.8, 0.85, 0.9))
            curve[1] = (bad, 0.6)
            with self.subTest(bad=repr(bad)):
                self.reject(curve, "invalid_update")
        self.reject([(0, 0.5, 1), (100, 0.9)], "invalid_update")

    def test_invalid_schedule_and_budget(self):
        with self.assertRaises(CurveError):
            lauc(points((0, 50), (0.1, 0.2)), 100, (0, 50))  # does not end at the budget
        with self.assertRaises(CurveError):
            lauc(points((1, 100), (0.1, 0.2)), 100, (1, 100))  # does not start at 0
        with self.assertRaises(CurveError):
            lauc(points((0, 50, 50, 100), (0.1, 0.2, 0.3, 0.4)), 100, (0, 50, 50, 100))
        for budget in (0, -5, 1.5, True):
            with self.subTest(budget=budget):
                with self.assertRaises(MetricError):
                    lauc(points((0, 10), (0.1, 0.2)), budget)

    def test_a_wrong_budget_for_the_curve_is_rejected(self):
        self.reject(points(GRID, (0.5, 0.6, 0.7, 0.8, 0.85, 0.9)), "schedule", budget=90)

    def test_validate_curve_returns_a_clean_copy(self):
        curve = validate_curve([(np.int64(0), np.float64(0.5)), (10, 0.7)], 10)
        self.assertEqual(curve, [(0, 0.5), (10, 0.7)])
        self.assertTrue(all(type(u) is int and type(a) is float for u, a in curve))

    def test_no_nan_or_infinity_in_any_result(self):
        for accuracy in ((0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1, 1), (0, 1, 0, 1, 0, 1)):
            for value in curve_metrics(points(GRID, accuracy), 100, GRID).values():
                self.assertTrue(math.isfinite(value))


class TaskAggregationTests(unittest.TestCase):
    def test_model_mean_needs_all_expected_tasks(self):
        tasks = (3, 4, 5, 6, 7)
        full = {t: 0.1 * (t - 2) for t in tasks}
        self.assertAlmostEqual(mean_over_tasks(full, tasks, "LAUC"), 0.3, places=14)
        partial = dict(full)
        del partial[5]
        result = mean_over_tasks(partial, tasks, "LAUC")
        self.assertIsInstance(result, Undefined)
        self.assertIn("task 5", result.reason)
        partial = dict(full)
        partial[6] = Undefined("incomplete curve")
        result = mean_over_tasks(partial, tasks, "LAUC")
        self.assertIsInstance(result, Undefined)
        self.assertIn("incomplete curve", result.reason)

    def test_mean_never_mixes_a_defined_subset(self):
        tasks = (3, 4, 5, 6, 7)
        values = {3: 0.9, 4: 0.9, 5: 0.9, 6: 0.9, 7: Undefined("x")}
        self.assertIsInstance(mean_over_tasks(values, tasks, "LAUC"), Undefined)

    def test_paired_difference_requires_both_values(self):
        self.assertAlmostEqual(paired_difference(0.75, 0.5, "Delta"), 0.25, places=15)
        self.assertEqual(paired_difference(0.5, 0.75, "Delta"), -0.25)
        for first, second in ((Undefined("a"), 0.5), (0.5, Undefined("b")), (Undefined("a"), Undefined("b"))):
            result = paired_difference(first, second, "Delta")
            self.assertIsInstance(result, Undefined)

    def test_undefined_needs_a_reason(self):
        with self.assertRaises(MetricError):
            Undefined("")


if __name__ == "__main__":
    unittest.main()
