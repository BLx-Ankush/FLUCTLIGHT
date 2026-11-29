import json
import unittest

import numpy as np

import support
from cc001.hashing import array_sha256
from cc001.rng import make_generator
from cc001.splits import SplitError, SplitResult, make_split, proportional_allocation, select_probe, split_record

MNIST_LIKE_COUNTS = [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949]


def synthetic_labels(counts, seed=0):
    labels = np.concatenate([np.full(c, label, dtype=np.uint8) for label, c in enumerate(counts)])
    return np.random.default_rng(seed).permutation(labels)


class AllocationTests(unittest.TestCase):
    def test_equal_remainders_go_to_the_lower_label(self):
        self.assertEqual(proportional_allocation(10, [10, 10, 10]), [4, 3, 3])
        self.assertEqual(proportional_allocation(11, [10, 10, 10]), [4, 4, 3])
        self.assertEqual(proportional_allocation(5, [10, 30, 60]), [1, 1, 3])
        self.assertEqual(proportional_allocation(10, [40, 35, 25]), [4, 4, 2])

    def test_largest_remainder_wins_over_label_order(self):
        self.assertEqual(proportional_allocation(7, [50, 30, 20]), [4, 2, 1])
        self.assertEqual(proportional_allocation(10, [30, 20, 50, 0]), [3, 2, 5, 0])
        self.assertEqual(proportional_allocation(4, [1, 1, 98]), [0, 0, 4])
        self.assertEqual(proportional_allocation(3, [60, 40, 0]), [2, 1, 0])
        self.assertEqual(proportional_allocation(3, [45, 30, 25]), [1, 1, 1])
        self.assertEqual(proportional_allocation(6, [20, 40, 40]), [1, 3, 2])

    def test_exact_totals_and_proportionality_for_many_inputs(self):
        generator = np.random.default_rng(7)
        for _ in range(300):
            counts = generator.integers(1, 5000, size=int(generator.integers(2, 12))).tolist()
            target = int(generator.integers(0, sum(counts) + 1))
            allocation = proportional_allocation(target, counts)
            self.assertEqual(sum(allocation), target)
            for given, count in zip(allocation, counts):
                quota = target * count / sum(counts)
                self.assertLess(abs(given - quota), 1.0 + 1e-9)
                self.assertLessEqual(given, count)

    def test_mnist_sized_allocations_are_exact(self):
        self.assertEqual(sum(MNIST_LIKE_COUNTS), 60000)
        train = proportional_allocation(10000, MNIST_LIKE_COUNTS)
        validation = proportional_allocation(2000, MNIST_LIKE_COUNTS)
        self.assertEqual((sum(train), sum(validation)), (10000, 2000))
        self.assertEqual(train, proportional_allocation(10000, MNIST_LIKE_COUNTS), "allocation must be deterministic")

    def test_invalid_requests(self):
        for target, counts in [(11, [5, 5]), (-1, [5, 5]), (1, [0, 0]), (1, [-1, 5]), (True, [5, 5]), (2.0, [5, 5])]:
            with self.subTest(target=target, counts=counts):
                with self.assertRaises(SplitError):
                    proportional_allocation(target, counts)


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.counts = [700, 900, 800, 600, 750, 650, 820, 880, 780, 720]
        self.labels = synthetic_labels(self.counts)

    def split(self, entropy=(2026, 0), train=1000, validation=200):
        return make_split(self.labels, train, validation, make_generator(entropy), 10)

    def test_exact_sizes_and_no_overlap(self):
        result = self.split()
        self.assertEqual((result.train_indices.size, result.validation_indices.size), (1000, 200))
        self.assertEqual(np.intersect1d(result.train_indices, result.validation_indices).size, 0)
        self.assertEqual(np.unique(result.train_indices).size, 1000)
        self.assertEqual(np.unique(result.validation_indices).size, 200)
        self.assertLess(int(result.train_indices.max()), self.labels.size)

    def test_subsets_are_sorted_and_drawn_from_the_pool(self):
        result = self.split()
        self.assertTrue(np.all(np.diff(result.train_indices) > 0))
        self.assertTrue(np.all(np.diff(result.validation_indices) > 0))

    def test_class_counts_equal_the_proportional_allocation(self):
        result = self.split()
        self.assertEqual(list(result.class_counts(result.train_indices, self.labels)), proportional_allocation(1000, self.counts))
        self.assertEqual(list(result.class_counts(result.validation_indices, self.labels)), proportional_allocation(200, self.counts))
        self.assertEqual(result.pool_class_counts, tuple(self.counts))

    def test_split_is_reproducible_and_depends_on_the_split_seed(self):
        first, second = self.split(), self.split()
        self.assertTrue(np.array_equal(first.train_indices, second.train_indices))
        self.assertTrue(np.array_equal(first.validation_indices, second.validation_indices))
        self.assertEqual(first.checksums(), second.checksums())
        other = self.split(entropy=(2027, 0))
        self.assertNotEqual(first.checksums()["train_indices_sha256"], other.checksums()["train_indices_sha256"])

    def test_split_takes_no_experimental_seed(self):
        import inspect
        self.assertEqual(list(inspect.signature(make_split).parameters), ["labels", "train_size", "validation_size", "rng", "num_classes"])

    def test_overlapping_subsets_are_refused(self):
        with self.assertRaises(SplitError):
            SplitResult(np.array([1, 2, 3]), np.array([3, 4]), (1,), (1,), (1,))

    def test_requests_that_exceed_a_class_are_refused(self):
        with self.assertRaises(SplitError):
            make_split(self.labels, 7000, 1000, make_generator((1, 0)), 10)
        with self.assertRaises(SplitError):
            make_split(self.labels, 10, 10, make_generator((1, 0)), 5)

    def test_checksums_follow_the_canonical_form(self):
        result = self.split()
        self.assertEqual(result.checksums()["train_indices_sha256"], array_sha256(result.train_indices.astype(np.int32)))
        self.assertEqual(array_sha256(np.array([1, 2, 3], dtype=np.int64)), array_sha256(np.array([1, 2, 3], dtype=np.uint16)))
        self.assertNotEqual(array_sha256(np.array([1, 2, 3])), array_sha256(np.array([1, 3, 2])))
        with self.assertRaises(ValueError):
            array_sha256(np.array([-1]))


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.labels = synthetic_labels([700, 900, 800, 600, 750, 650, 820, 880, 780, 720])
        self.split = make_split(self.labels, 1000, 300, make_generator((2026, 0)), 10)

    def probe(self, entropy=(2026, 1), per_class=5):
        return select_probe(self.labels, self.split.validation_indices, per_class, make_generator(entropy), 10)

    def test_membership_and_class_balance(self):
        probe = self.probe()
        self.assertEqual(probe.dataset_indices.size, 50)
        self.assertEqual(np.unique(probe.dataset_indices).size, 50)
        self.assertTrue(np.isin(probe.dataset_indices, self.split.validation_indices).all())
        self.assertEqual(np.intersect1d(probe.dataset_indices, self.split.train_indices).size, 0)
        self.assertEqual(np.bincount(self.labels[probe.dataset_indices], minlength=10).tolist(), [5] * 10)

    def test_positions_and_indices_agree_and_are_sorted(self):
        probe = self.probe()
        self.assertTrue(np.array_equal(self.split.validation_indices[probe.positions], probe.dataset_indices))
        self.assertTrue(np.all(np.diff(probe.positions) > 0))
        self.assertLess(int(probe.positions.max()), self.split.validation_indices.size)

    def test_probe_is_deterministic_and_stream_dependent(self):
        self.assertEqual(self.probe().checksums(), self.probe().checksums())
        self.assertNotEqual(self.probe().checksums(), self.probe(entropy=(2026, 2)).checksums())

    def test_too_few_examples_in_a_class_is_an_error(self):
        with self.assertRaises(SplitError):
            self.probe(per_class=500)

    def test_record_is_json_ready_and_consistent(self):
        probe = self.probe()
        record = split_record(self.split, probe, self.labels, 2026, (2026, 0), (2026, 1))
        restored = json.loads(json.dumps(record))
        self.assertEqual(array_sha256(np.asarray(restored["train_indices"])), restored["train_indices_sha256"])
        self.assertEqual(array_sha256(np.asarray(restored["probe_dataset_indices"])), restored["probe_dataset_indices_sha256"])
        self.assertEqual(sum(restored["train_class_counts"]), 1000)
        self.assertEqual(restored["probe_class_counts"], [5] * 10)
        self.assertEqual(restored["split_seed"], 2026)


class RealConfigurationSplitTests(unittest.TestCase):
    def test_configured_sizes_on_mnist_like_class_counts(self):
        cfg = support.make_config()
        labels = synthetic_labels(MNIST_LIKE_COUNTS)
        split = make_split(labels, cfg.train_size, cfg.validation_size, make_generator(cfg.stream("dataset_split").entropy()), cfg.num_classes)
        probe = select_probe(labels, split.validation_indices, cfg.probe_per_class, make_generator(cfg.stream("probe_selection").entropy()), cfg.num_classes)
        self.assertEqual((split.train_indices.size, split.validation_indices.size, probe.dataset_indices.size), (10000, 2000, 500))
        self.assertEqual(np.bincount(labels[probe.dataset_indices], minlength=10).tolist(), [50] * 10)
        self.assertEqual(np.intersect1d(split.train_indices, split.validation_indices).size, 0)


if __name__ == "__main__":
    unittest.main()
