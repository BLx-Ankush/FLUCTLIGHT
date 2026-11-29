"""Dead-unit fraction and effective rank, against independent references and closed-form cases.

No PyTorch is imported. Warnings are errors, so a ``log(0)`` or a division by zero fails the test.
"""

import math
import unittest

import numpy as np

import support  # noqa: F401
from cc001.activation_metrics import DeadUnitAccumulator, effective_rank
from cc001.metrics import MetricError

TOLERANCE = 1e-12


def hadamard(order):
    matrix = np.array([[1.0]])
    while matrix.shape[0] < order:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix


def reference_rank(matrix):
    """Independent reference: eigenvalues of the centered Gram matrix, entropy with the math module."""
    values = np.asarray(matrix, dtype=np.float64)
    centered = values - values.mean(axis=0)
    eigenvalues = np.clip(np.linalg.eigvalsh(centered.T @ centered), 0.0, None)
    sigma = [math.sqrt(float(e)) for e in eigenvalues]
    total = sum(sigma)
    if total <= TOLERANCE:
        return 0.0
    # singular values below 1e-7 of the sum are numerical noise of the eigenvalue route
    probabilities = [s / total for s in sigma if s / total > 1e-7]
    return math.exp(-sum(p * math.log(p) for p in probabilities))


def rank(matrix):
    return effective_rank(matrix, zero_tolerance=TOLERANCE)


class DeadUnitTests(unittest.TestCase):
    def reference_dead(self, matrix):
        return int((np.asarray(matrix) == 0).all(axis=0).sum())

    def accumulate(self, matrix, chunk):
        accumulator = DeadUnitAccumulator(matrix.shape[1])
        for start in range(0, matrix.shape[0], chunk):
            accumulator.update(matrix[start:start + chunk])
        return accumulator

    def test_hand_counted_layer(self):
        matrix = np.array([[0, 1, 0, 2], [0, 0, 0, 3], [0, 4, 0, 0]], dtype=np.float32)
        accumulator = self.accumulate(matrix, 3)
        self.assertEqual(accumulator.dead_units, 2)
        self.assertEqual(accumulator.dead_fraction, 0.5)
        self.assertEqual(accumulator.examples, 3)

    def test_a_unit_active_only_in_a_later_minibatch_is_not_dead(self):
        first = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        second = np.array([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
        accumulator = DeadUnitAccumulator(3)
        accumulator.update(first)
        self.assertEqual(accumulator.dead_units, 2)  # after one minibatch, units 1 and 2 look dead
        accumulator.update(second)
        self.assertEqual(accumulator.dead_units, 1)  # unit 1 became active in the second minibatch
        self.assertAlmostEqual(accumulator.dead_fraction, 1 / 3, places=15)

    def test_result_does_not_depend_on_the_minibatch_size(self):
        generator = np.random.default_rng(7)
        matrix = np.maximum(generator.normal(size=(50, 12)), 0.0)
        matrix[:, [2, 5, 9]] = 0.0
        matrix[10:, 7] = 0.0           # active only in the first minibatches
        matrix[:40, 3] = 0.0           # active only in the last minibatches
        expected = self.reference_dead(matrix)
        self.assertEqual(expected, 3)
        for chunk in (1, 3, 7, 10, 25, 50, 64):
            with self.subTest(chunk=chunk):
                self.assertEqual(self.accumulate(matrix, chunk).dead_units, expected)

    def test_averaging_per_minibatch_fractions_would_give_a_different_answer(self):
        matrix = np.zeros((4, 2))
        matrix[0, 0] = 1.0      # unit 0 is active only in the first minibatch
        matrix[3, 1] = 1.0      # unit 1 is active only in the last minibatch
        per_chunk = [self.accumulate(matrix[i:i + 2], 2).dead_fraction for i in (0, 2)]
        self.assertEqual(sum(per_chunk) / 2, 0.5)
        self.assertEqual(self.accumulate(matrix, 2).dead_fraction, 0.0)

    def test_all_dead_and_none_dead(self):
        self.assertEqual(self.accumulate(np.zeros((6, 5)), 2).dead_fraction, 1.0)
        self.assertEqual(self.accumulate(np.ones((6, 5)), 4).dead_fraction, 0.0)

    def test_negative_zero_counts_as_zero(self):
        accumulator = DeadUnitAccumulator(2)
        accumulator.update(np.array([[-0.0, 1.0]]))
        self.assertEqual(accumulator.dead_units, 1)

    def test_tiny_positive_activation_counts_as_active(self):
        accumulator = DeadUnitAccumulator(2)
        accumulator.update(np.array([[1e-30, 0.0]], dtype=np.float64))
        self.assertEqual(accumulator.dead_units, 1)

    def test_invalid_input_is_rejected(self):
        accumulator = DeadUnitAccumulator(3)
        for bad in (np.zeros((2, 4)), np.zeros(3), np.zeros((0, 3)), np.array([[1.0, -0.1, 0.0]]),
                    np.array([[1.0, np.nan, 0.0]]), np.array([[1.0, np.inf, 0.0]]), np.array([["a", "b", "c"]])):
            with self.subTest(shape=np.shape(bad)):
                with self.assertRaises(MetricError):
                    accumulator.update(bad)
        with self.assertRaises(MetricError):
            accumulator.dead_units          # nothing was accumulated
        for width in (0, -1, 2.5, True):
            with self.assertRaises(MetricError):
                DeadUnitAccumulator(width)


class EffectiveRankTests(unittest.TestCase):
    def test_rank_one_matrix_has_effective_rank_one(self):
        generator = np.random.default_rng(1)
        column = generator.normal(size=(40, 1))
        row = generator.normal(size=(1, 8))
        result = rank(column @ row + 3.0)       # a constant offset is removed by centering
        self.assertAlmostEqual(result.effective_rank, 1.0, places=9)
        self.assertFalse(result.zero_matrix)
        self.assertEqual((result.width, result.examples), (8, 40))

    def test_rank_one_with_nonnegative_activations(self):
        activations = np.outer(np.arange(1.0, 11.0), np.array([1.0, 2.0, 0.5, 0.0, 4.0]))
        self.assertAlmostEqual(rank(activations).effective_rank, 1.0, places=9)

    def test_equal_nonzero_singular_values_give_the_width(self):
        base = hadamard(16)[:, 1:7]             # six zero-mean orthogonal columns, equal norms
        for scale in (1.0, 0.25, 40.0):
            with self.subTest(scale=scale):
                result = rank(scale * base + 100.0 * scale)
                self.assertAlmostEqual(result.effective_rank, 6.0, places=9)
                self.assertAlmostEqual(result.normalized, 1.0, places=9)

    def test_known_singular_value_ratio(self):
        columns = hadamard(8)[:, 1:3] / math.sqrt(8.0)          # orthonormal and zero-mean
        matrix = np.hstack([3.0 * columns[:, :1], 1.0 * columns[:, 1:]])   # singular values 3 and 1
        probabilities = (0.75, 0.25)
        expected = math.exp(-sum(p * math.log(p) for p in probabilities))
        self.assertAlmostEqual(rank(matrix + 7.0).effective_rank, expected, places=12)
        self.assertAlmostEqual(expected, 1.7547654, places=6)    # exp(0.5623351), worked by hand

    def test_matches_an_independent_reference_on_random_matrices(self):
        generator = np.random.default_rng(3)
        for shape in ((50, 4), (60, 16), (500, 64), (30, 30)):
            matrix = np.maximum(generator.normal(size=shape) + 0.3, 0.0)
            with self.subTest(shape=shape):
                self.assertAlmostEqual(rank(matrix).effective_rank, reference_rank(matrix), places=6)

    def test_zero_matrix_is_flagged_and_has_the_configured_value(self):
        result = rank(np.zeros((20, 6)))
        self.assertEqual(result.effective_rank, 0.0)
        self.assertEqual(result.normalized, 0.0)
        self.assertTrue(result.zero_matrix)
        self.assertEqual(result.singular_value_sum, 0.0)

    def test_constant_matrix_has_no_spread_after_centering(self):
        for value in (1.0, 2.5, 1e6):
            result = rank(np.full((30, 5), value))
            self.assertEqual((result.effective_rank, result.zero_matrix), (0.0, True))

    def test_spread_just_above_and_below_the_tolerance(self):
        tiny = np.zeros((4, 3))
        tiny[0, 0] = 1e-13
        self.assertTrue(effective_rank(tiny, zero_tolerance=1e-12).zero_matrix)
        self.assertFalse(effective_rank(tiny, zero_tolerance=1e-14).zero_matrix)

    def test_dead_columns_do_not_change_the_rank_of_the_rest(self):
        generator = np.random.default_rng(5)
        live = np.maximum(generator.normal(size=(60, 5)) + 0.5, 0.0)
        padded = np.hstack([live[:, :2], np.zeros((60, 3)), live[:, 2:]])
        self.assertAlmostEqual(rank(padded).effective_rank, rank(live).effective_rank, places=9)
        self.assertEqual(rank(padded).width, 8)

    def test_exactly_zero_singular_values_do_not_evaluate_log_zero(self):
        # warnings are errors in this run, so a log(0) would fail here
        matrix = np.zeros((10, 4))
        matrix[:, 0] = np.arange(10.0)
        matrix[:, 1] = np.arange(10.0)[::-1]
        result = rank(matrix)
        self.assertTrue(math.isfinite(result.effective_rank))
        self.assertLessEqual(result.effective_rank, 2.0 + 1e-9)

    def test_centering_matters(self):
        generator = np.random.default_rng(9)
        spread = generator.normal(size=(100, 6))
        shifted = spread + 50.0       # without centering the large offset would dominate one direction
        self.assertAlmostEqual(rank(shifted).effective_rank, rank(spread).effective_rank, places=9)
        uncentered = np.linalg.svd(shifted, compute_uv=False)
        probabilities = uncentered / uncentered.sum()
        uncentered_rank = math.exp(-float((probabilities * np.log(probabilities)).sum()))
        self.assertLess(uncentered_rank, rank(shifted).effective_rank - 1.0)

    def test_width_normalized_rank(self):
        generator = np.random.default_rng(11)
        for width in (4, 64, 256):
            matrix = np.maximum(generator.normal(size=(500, width)), 0.0)
            result = rank(matrix)
            with self.subTest(width=width):
                self.assertEqual(result.width, width)
                self.assertAlmostEqual(result.normalized, result.effective_rank / width, places=15)
                self.assertGreaterEqual(result.effective_rank, 1.0)
                self.assertLessEqual(result.effective_rank, min(500, width) + 1e-9)

    def test_computation_is_in_float64(self):
        generator = np.random.default_rng(13)
        single = np.maximum(generator.normal(size=(80, 10)), 0.0).astype(np.float32)
        self.assertEqual(rank(single).effective_rank, rank(single.astype(np.float64)).effective_rank)
        self.assertAlmostEqual(rank(single).effective_rank, reference_rank(single), places=6)

    def test_result_is_repeatable_and_leaves_the_input_unchanged(self):
        generator = np.random.default_rng(17)
        matrix = np.maximum(generator.normal(size=(40, 9)), 0.0).astype(np.float32)
        before = matrix.copy()
        first, second = rank(matrix), rank(matrix)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(matrix, before)

    def test_invalid_input_is_rejected(self):
        for bad in (np.zeros(5), np.zeros((0, 3)), np.zeros((3, 0)), np.array([[1.0, np.nan]]),
                    np.array([[1.0, np.inf]]), np.array([["a"]]), np.zeros((2, 2, 2))):
            with self.subTest(shape=np.shape(bad)):
                with self.assertRaises(MetricError):
                    rank(bad)
        for tolerance in (0.0, -1e-12, float("nan"), float("inf")):
            with self.assertRaises(MetricError):
                effective_rank(np.ones((3, 3)), zero_tolerance=tolerance)

    def test_record_is_json_ready(self):
        import json

        record = rank(np.maximum(np.random.default_rng(2).normal(size=(30, 6)), 0.0)).to_dict()
        json.dumps(record, allow_nan=False)
        self.assertEqual(sorted(record), ["effective_rank", "examples", "normalized_effective_rank",
                                          "singular_value_sum", "width", "zero_matrix"])


if __name__ == "__main__":
    unittest.main()
