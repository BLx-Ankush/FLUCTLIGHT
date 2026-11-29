import json
import unittest

import numpy as np

import support
from cc001.batches import make_inputs
from cc001.hashing import array_sha256
from cc001.permutations import (
    PermutationError, generate_permutation_set, permutation_record,
    validate_permutation, validate_permutation_set,
)
from cc001.rng import StreamError, StreamSpec, make_generator, parse_entropy_template


class PermutationGenerationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = support.make_config()
        self.stream = self.cfg.stream("permutation")

    def generate(self, seed):
        return generate_permutation_set(seed, self.stream, self.cfg.task_count, self.cfg.input_dim)

    def test_each_seed_has_eight_valid_permutations(self):
        for seed in self.cfg.experimental_seeds:
            with self.subTest(seed=seed):
                result = self.generate(seed)
                self.assertEqual(result.permutations.shape, (8, 784))
                validate_permutation_set(result.permutations, 8, 784)
                for task in range(8):
                    self.assertTrue(np.array_equal(np.sort(result.permutations[task]), np.arange(784)), "bijective")
                    self.assertFalse(np.array_equal(result.permutations[task], np.arange(784)), "non-identity")

    def test_permutations_are_pairwise_distinct(self):
        for seed in self.cfg.experimental_seeds:
            with self.subTest(seed=seed):
                self.assertEqual(np.unique(self.generate(seed).permutations, axis=0).shape[0], 8)

    def test_generation_is_reproducible(self):
        for seed in self.cfg.experimental_seeds:
            self.assertTrue(np.array_equal(self.generate(seed).permutations, self.generate(seed).permutations))
            self.assertEqual(self.generate(seed).checksums(), self.generate(seed).checksums())

    def test_seeds_give_different_permutations(self):
        sets = {seed: self.generate(seed) for seed in self.cfg.experimental_seeds}
        digests = {tuple(s.checksums()) for s in sets.values()}
        self.assertEqual(len(digests), len(sets))
        every = [d for s in sets.values() for d in s.checksums()]
        self.assertEqual(len(every), len(set(every)), "no permutation repeats across seeds or tasks")

    def test_each_task_uses_its_own_stream(self):
        first, second = self.generate(42), self.generate(43)
        self.assertFalse(np.array_equal(first.permutations[0], first.permutations[1]))
        self.assertFalse(np.array_equal(first.permutations[0], second.permutations[0]))

    def test_third_source_task_permutation_is_used_for_the_probe(self):
        result = self.generate(42)
        self.assertEqual(self.cfg.probe_permutation_task_index, 2)
        self.assertTrue(np.array_equal(result.for_task(self.cfg.probe_permutation_task_index), result.permutations[2]))
        self.assertIn(self.cfg.probe_permutation_task_index, range(self.cfg.source_count))

    def test_impossible_requests_fail_loudly(self):
        with self.assertRaisesRegex(PermutationError, "no acceptable permutation"):
            generate_permutation_set(1, self.stream, 1, 1)
        with self.assertRaisesRegex(PermutationError, "no acceptable permutation"):
            generate_permutation_set(1, self.stream, 2, 2)
        self.assertEqual(generate_permutation_set(1, self.stream, 1, 2).permutations.tolist(), [[1, 0]])


class IndependentStreamTests(unittest.TestCase):
    def setUp(self):
        self.cfg = support.make_config()

    def test_entropy_never_coincides_across_stream_kinds(self):
        owners = {}
        for seed in self.cfg.experimental_seeds:
            for name, spec in self.cfg.streams.items():
                if spec.fixed_entropy is not None:
                    entropies = [spec.entropy()]
                elif spec.index_token is None:
                    entropies = [spec.entropy(seed)]
                else:
                    entropies = [spec.entropy(seed, index) for index in range(8)]
                for entropy in entropies:
                    owners.setdefault(entropy, set()).add(name)
        shared = {entropy: names for entropy, names in owners.items() if len(names) > 1}
        self.assertEqual(shared, {}, "an entropy list must belong to exactly one stream")
        self.assertGreater(len(owners), 40)

    def test_other_random_activity_does_not_change_permutations(self):
        stream = self.cfg.stream("permutation")
        baseline = generate_permutation_set(42, stream, 8, 784).checksums()
        np.random.seed(0)
        np.random.rand(1000)
        make_generator(self.cfg.stream("teacher_init").entropy(42)).standard_normal(5000)
        make_generator(self.cfg.stream("student_init").entropy(42)).standard_normal(5000)
        for task in range(3):
            make_generator(self.cfg.stream("source_minibatch").entropy(42, task)).permutation(10000)
        self.assertEqual(generate_permutation_set(42, stream, 8, 784).checksums(), baseline)

    def test_permutation_generation_does_not_change_other_streams(self):
        init_stream = self.cfg.stream("student_init")
        before = make_generator(init_stream.entropy(42)).standard_normal(8)
        generate_permutation_set(42, self.cfg.stream("permutation"), 8, 784)
        after = make_generator(init_stream.entropy(42)).standard_normal(8)
        self.assertTrue(np.array_equal(before, after))

    def test_template_and_generator_errors(self):
        for bad in ["seed, 10", "[10, seed]", "[seed]", "[seed, x]", "[seed, 10, task_index, banana]", "[seed, 1.5]"]:
            with self.subTest(template=bad):
                with self.assertRaises(StreamError):
                    parse_entropy_template(bad)
        spec = StreamSpec(name="permutation", template=parse_entropy_template("[seed, 10, task_index]"))
        with self.assertRaises(StreamError):
            spec.entropy(None, 1)
        with self.assertRaises(StreamError):
            spec.entropy(42, None)
        with self.assertRaises(StreamError):
            spec.entropy(-1, 0)
        with self.assertRaises(StreamError):
            make_generator([])
        with self.assertRaises(StreamError):
            make_generator([1, -2])
        with self.assertRaises(StreamError):
            StreamSpec(name="x")


class ValidationTests(unittest.TestCase):
    def test_rejected_permutations(self):
        valid = np.random.default_rng(0).permutation(8)
        while np.array_equal(valid, np.arange(8)):
            valid = np.random.default_rng(1).permutation(8)
        validate_permutation(valid, 8)
        cases = {
            "duplicate entry": np.array([0, 1, 2, 3, 4, 5, 6, 6]),
            "out of range": np.array([1, 2, 3, 4, 5, 6, 7, 8]),
            "negative": np.array([-1, 1, 2, 3, 4, 5, 6, 7]),
            "identity": np.arange(8),
            "wrong length": np.array([1, 0, 2]),
            "float dtype": np.array([1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
            "two dimensional": valid.reshape(2, 4),
        }
        for label, candidate in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(PermutationError):
                    validate_permutation(candidate, 8)

    def test_rejected_permutation_sets(self):
        a, b = np.array([1, 0, 2, 3]), np.array([0, 2, 1, 3])
        validate_permutation_set(np.stack([a, b]), 2, 4)
        with self.assertRaisesRegex(PermutationError, "pairwise distinct"):
            validate_permutation_set(np.stack([a, a]), 2, 4)
        with self.assertRaises(PermutationError):
            validate_permutation_set(np.stack([a, b]), 3, 4)
        with self.assertRaises(PermutationError):
            validate_permutation_set(np.stack([a, np.arange(4)]), 2, 4)


class RecordAndInputTests(unittest.TestCase):
    def setUp(self):
        self.cfg = support.make_config()
        self.result = generate_permutation_set(42, self.cfg.stream("permutation"), 8, 784)

    def test_record_round_trips_with_matching_checksums(self):
        record = permutation_record(self.result, self.cfg.stream("permutation"), 3)
        restored = json.loads(json.dumps(record))
        self.assertEqual(restored["seed"], 42)
        self.assertEqual(restored["source_task_indices"], [0, 1, 2])
        self.assertEqual(restored["adaptation_task_indices"], [3, 4, 5, 6, 7])
        self.assertEqual([array_sha256(np.asarray(p)) for p in restored["permutations"]], restored["permutation_sha256"])
        self.assertEqual(restored["permutation_sha256"], self.result.checksums())

    def test_inputs_are_permuted_scaled_float32_batches(self):
        images = np.random.default_rng(3).integers(0, 256, size=(50, 784), dtype=np.uint8)
        before = images.copy()
        indices = np.array([4, 9, 17, 3])
        perm = self.result.for_task(2)
        batch = make_inputs(images, indices, perm)
        self.assertEqual(batch.dtype, np.float32)
        self.assertEqual(batch.shape, (4, 784))
        self.assertTrue(np.array_equal(batch, images[indices][:, perm].astype(np.float32) / 255.0))
        self.assertGreaterEqual(float(batch.min()), 0.0)
        self.assertLessEqual(float(batch.max()), 1.0)
        self.assertTrue(np.array_equal(images, before), "the stored images must not change")
        self.assertEqual(images.dtype, np.uint8)

    def test_permutation_moves_pixels_to_the_expected_columns(self):
        images = np.arange(784, dtype=np.uint16).astype(np.uint8).reshape(1, 784)
        perm = self.result.for_task(0)
        batch = make_inputs(images, np.array([0]), perm)
        self.assertTrue(np.array_equal((batch[0] * 255).round().astype(np.uint8), images[0][perm]))


if __name__ == "__main__":
    unittest.main()
