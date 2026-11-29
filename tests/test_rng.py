import unittest

import numpy as np

import support
from cc001.rng import StreamError, torch_seed_from_entropy


class TorchSeedRuleTests(unittest.TestCase):
    def test_seed_follows_the_documented_rule(self):
        expected = int(np.random.SeedSequence([42, 21]).generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)
        self.assertEqual(torch_seed_from_entropy([42, 21]), expected)

    def test_seed_is_deterministic_and_in_range(self):
        for entropy in ([42, 21], [43, 20], [46, 21], [2026, 0]):
            seed = torch_seed_from_entropy(entropy)
            self.assertEqual(seed, torch_seed_from_entropy(list(entropy)))
            self.assertGreaterEqual(seed, 0)
            self.assertLess(seed, 2**63)

    def test_teacher_and_student_streams_give_different_seeds(self):
        cfg = support.make_config()
        for seed in cfg.experimental_seeds:
            teacher = torch_seed_from_entropy(cfg.stream("teacher_init").entropy(seed))
            student = torch_seed_from_entropy(cfg.stream("student_init").entropy(seed))
            self.assertNotEqual(teacher, student)
        students = {torch_seed_from_entropy(cfg.stream("student_init").entropy(s)) for s in cfg.experimental_seeds}
        self.assertEqual(len(students), len(cfg.experimental_seeds))

    def test_invalid_entropy_is_rejected(self):
        for bad in ([], [-1], [1.5], [True], ["a"]):
            with self.subTest(entropy=bad):
                with self.assertRaises(StreamError):
                    torch_seed_from_entropy(bad)

    def test_rng_module_does_not_import_torch(self):
        text = (support.SOURCE_DIR / "rng.py").read_text(encoding="utf-8")
        self.assertNotIn("import torch", text)
        self.assertNotIn("from torch", text)


if __name__ == "__main__":
    unittest.main()
