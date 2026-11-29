import unittest

import numpy as np

import support
from cc001.batches import BatchError, MinibatchStream, make_stream, sequence_sha256, stream_entropy
from cc001.splits import SplitResult


def synthetic_split(train=1000, validation=300, pool=1500):
    generator = np.random.default_rng(0)
    order = generator.permutation(pool)
    return SplitResult(
        train_indices=np.sort(order[:train]),
        validation_indices=np.sort(order[train : train + validation]),
        pool_class_counts=(pool,),
        train_allocation=(train,),
        validation_allocation=(validation,),
    )


class MinibatchStreamTests(unittest.TestCase):
    def setUp(self):
        self.indices = np.arange(1000) * 3 + 5
        self.entropy = (42, 30, 0)

    def stream(self, entropy=None, batch_size=128):
        return MinibatchStream(self.indices, batch_size, entropy or self.entropy)

    def test_every_batch_has_the_full_size_and_comes_from_the_indices(self):
        stream = self.stream()
        for batch in stream.take(30):
            self.assertEqual(batch.shape, (128,))
            self.assertTrue(np.isin(batch, self.indices).all())
            self.assertEqual(np.unique(batch).size, 128)

    def test_incomplete_batches_are_dropped(self):
        stream = self.stream()
        self.assertEqual(stream.batches_per_pass, 7)
        first_pass = stream.take(7)
        used = np.concatenate(first_pass)
        self.assertEqual(used.size, 896)
        self.assertEqual(np.unique(used).size, 896, "no example repeats inside a pass")
        self.assertEqual(1000 - np.unique(used).size, 104, "the remainder of the pass is dropped")
        self.assertEqual(stream.passes_started, 1)

    def test_exhausted_pass_triggers_a_deterministic_reshuffle(self):
        one, two = self.stream(), self.stream()
        batches_one, batches_two = one.take(20), two.take(20)
        for a, b in zip(batches_one, batches_two):
            self.assertTrue(np.array_equal(a, b))
        self.assertEqual(one.passes_started, 3)
        first_pass = np.concatenate(batches_one[:7])
        second_pass = np.concatenate(batches_one[7:14])
        self.assertFalse(np.array_equal(first_pass, second_pass), "a new pass must use a new shuffle")
        self.assertEqual(one.batches_emitted, 20)

    def test_reshuffle_is_the_same_whether_batches_are_taken_together_or_singly(self):
        together = self.stream().take(16)
        stream = self.stream()
        singly = [stream.next_batch() for _ in range(16)]
        for a, b in zip(together, singly):
            self.assertTrue(np.array_equal(a, b))

    def test_different_entropy_gives_different_sequences(self):
        a = self.stream((42, 30, 0)).take(3)
        for entropy in [(42, 30, 1), (43, 30, 0), (42, 31, 0)]:
            b = self.stream(entropy).take(3)
            self.assertFalse(all(np.array_equal(x, y) for x, y in zip(a, b)), entropy)

    def test_invalid_arguments(self):
        for indices, batch_size in [(np.array([]), 4), (np.array([1, 1, 2]), 2), (np.arange(10), 11), (np.arange(10), 0),
                                    (np.arange(10), True), (np.arange(10).reshape(2, 5), 2)]:
            with self.subTest(batch_size=batch_size):
                with self.assertRaises(BatchError):
                    MinibatchStream(indices, batch_size, (1, 2))


class ConfiguredStreamTests(unittest.TestCase):
    def setUp(self):
        self.cfg = support.make_config()
        self.split = synthetic_split()

    def stream(self, phase, seed, task):
        return make_stream(self.cfg, self.split, phase, seed, task)

    def test_matched_sequences_across_models(self):
        for phase, count in (("source", 3), ("adaptation", 5)):
            for task in range(count):
                with self.subTest(phase=phase, task=task):
                    model_b = self.stream(phase, 42, task).take(100)
                    model_c = self.stream(phase, 42, task).take(100)
                    for x, y in zip(model_b, model_c):
                        self.assertTrue(np.array_equal(x, y))

    def test_round_robin_and_sequential_consumption_see_the_same_per_task_batches(self):
        sequential = [self.stream("source", 42, task).take(12) for task in range(3)]
        streams = [self.stream("source", 42, task) for task in range(3)]
        round_robin = [[] for _ in range(3)]
        for update in range(36):
            task = update % 3
            round_robin[task].append(streams[task].next_batch())
        for task in range(3):
            for x, y in zip(sequential[task], round_robin[task]):
                self.assertTrue(np.array_equal(x, y))

    def test_streams_are_independent_per_task_phase_and_seed(self):
        reference = sequence_sha256(self.stream("source", 42, 0), 10)
        others = [self.stream("source", 42, 1), self.stream("source", 42, 2), self.stream("adaptation", 42, 0),
                  self.stream("source", 43, 0)]
        digests = {reference} | {sequence_sha256(s, 10) for s in others}
        self.assertEqual(len(digests), 5)

    def test_consuming_one_stream_does_not_disturb_another(self):
        untouched = sequence_sha256(self.stream("adaptation", 44, 2), 15)
        busy = self.stream("adaptation", 44, 1)
        busy.take(50)
        self.stream("source", 44, 0).take(50)
        self.assertEqual(sequence_sha256(self.stream("adaptation", 44, 2), 15), untouched)

    def test_batches_come_only_from_the_training_subset(self):
        validation = set(self.split.validation_indices.tolist())
        train = set(self.split.train_indices.tolist())
        for phase, task in (("source", 0), ("adaptation", 4)):
            for batch in self.stream(phase, 45, task).take(30):
                members = set(batch.tolist())
                self.assertTrue(members <= train)
                self.assertFalse(members & validation)

    def test_probe_examples_never_enter_training_batches(self):
        probe = self.split.validation_indices[:50]
        for batch in self.stream("source", 46, 1).take(40):
            self.assertFalse(np.isin(batch, probe).any())

    def test_overlapping_split_is_refused(self):
        bad = object.__new__(SplitResult)
        object.__setattr__(bad, "train_indices", np.arange(400))
        object.__setattr__(bad, "validation_indices", np.array([3]))
        with self.assertRaises(BatchError):
            make_stream(self.cfg, bad, "source", 42, 0)

    def test_entropy_and_index_validation(self):
        self.assertEqual(stream_entropy(self.cfg, "source", 42, 2), (42, 30, 2))
        self.assertEqual(stream_entropy(self.cfg, "adaptation", 46, 4), (46, 31, 4))
        self.assertEqual(stream_entropy(self.cfg, "source", self.cfg.smoke.seed, 0), (7, 30, 0))
        for phase, seed, task in [("source", 42, 3), ("adaptation", 42, 5), ("source", 42, -1), ("adaptation", 42, True),
                                  ("training", 42, 0), ("source", 99, 0), ("source", 42, 1.0)]:
            with self.subTest(phase=phase, seed=seed, task=task):
                with self.assertRaises(BatchError):
                    stream_entropy(self.cfg, phase, seed, task)

    def test_sequence_checksum_is_stable_and_advances_the_stream(self):
        first = sequence_sha256(self.stream("source", 42, 0), 20)
        self.assertEqual(first, sequence_sha256(self.stream("source", 42, 0), 20))
        stream = self.stream("source", 42, 0)
        sequence_sha256(stream, 5)
        self.assertEqual(stream.batches_emitted, 5)

    def test_configured_budget_spans_more_than_one_pass(self):
        full = support.make_config()
        self.assertEqual(10000 // full.batch_size, 78)
        self.assertGreater(full.source_updates_per_task, 78, "the 100-update budget must trigger a deterministic reshuffle")


if __name__ == "__main__":
    unittest.main()
