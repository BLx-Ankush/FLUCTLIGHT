"""The diagnostic observer: probe identity, independent numerical references, and non-mutation.

Needs PyTorch. The module is skipped before PyTorch is imported when too little memory is free, and that
skip counts as incomplete validation in ``tests/run_suite.py``.
"""

import unittest

import support

support.require_memory_for_torch()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cc001.diagnostics import DiagnosticObserver, moment_name, probe_digest  # noqa: E402
from cc001.failures import ConfigurationInconsistencyError  # noqa: E402
from cc001.models import build_seed_models, state_sha256  # noqa: E402
from cc001.records import BoundaryRecord  # noqa: E402
from pipeline_support import make_pipeline, synthetic_data  # noqa: E402

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

CFG = support.make_config()
SEED = 42


def boundary_record(model, name="pre_adaptation", kind="pre_adaptation", event=0, digest="d" * 64):
    return BoundaryRecord(event=event, seed=SEED, model=model, phase="transition", boundary=name, kind=kind, after_task=None,
                          total_update=0, state_sha256=digest, tasks_evaluated=(), trained_tasks=(), source_style="round_robin",
                          optimizer_generation=0, optimizer_steps=None)


def numpy_hidden(model, inputs):
    """An independent forward pass in float64 NumPy: post-ReLU activations of every hidden layer."""
    activations, x = [], np.asarray(inputs, dtype=np.float64)
    for layer in model.layers[:-1]:
        weight = layer.weight.detach().numpy().astype(np.float64)
        bias = layer.bias.detach().numpy().astype(np.float64)
        x = np.maximum(x @ weight.T + bias, 0.0)
        activations.append(x)
    return activations


def reference_rank(matrix):
    values = np.asarray(matrix, dtype=np.float64)
    centered = values - values.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    p = singular / singular.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic_data(CFG, SEED)
        cls.models = build_seed_models(CFG, SEED)
        cls.model = cls.models.students["B"]

    def measure(self, model=None, chunk_size=100, **kwargs):
        observer = DiagnosticObserver(CFG, chunk_size=chunk_size)
        return observer.measure(boundary_record("B", **kwargs), model or self.model, self.data)

    def test_dead_fraction_and_rank_match_an_independent_float64_reference(self):
        probe = self.data.probe_inputs().numpy()
        reference = numpy_hidden(self.model, probe)
        records = self.measure()
        self.assertEqual(len(records), 2)
        for record, activations in zip(records, reference):
            dead = int((activations == 0).all(axis=0).sum())
            self.assertEqual(record["dead_units"], dead)
            self.assertAlmostEqual(record["dead_fraction"], dead / activations.shape[1], places=15)
            self.assertEqual(record["width"], activations.shape[1])
            self.assertAlmostEqual(record["effective_rank"], reference_rank(activations), places=4)
            self.assertAlmostEqual(record["normalized_effective_rank"], record["effective_rank"] / record["width"], places=15)
            self.assertFalse(record["zero_matrix"])

    def test_a_model_with_known_dead_units(self):
        model = build_seed_models(CFG, SEED).students["B"]
        with torch.no_grad():
            model.layers[0].bias[:10] = -1000.0     # the first ten units of layer 1 never activate on inputs in [0, 1]
            model.layers[1].bias[:5] = -1000.0
        records = self.measure(model=model)
        reference = numpy_hidden(model, self.data.probe_inputs().numpy())
        for record, activations in zip(records, reference):
            self.assertEqual(record["dead_units"], int((activations == 0).all(axis=0).sum()))
        self.assertGreaterEqual(records[0]["dead_units"], 10)
        self.assertGreaterEqual(records[1]["dead_units"], 5)
        # the dead units also lower the rank ceiling: they contribute no spread
        self.assertLessEqual(records[0]["effective_rank"], records[0]["width"] - 10 + 1e-6)

    def test_a_model_with_all_hidden_units_dead_reports_the_zero_matrix(self):
        model = build_seed_models(CFG, SEED).students["B"]
        with torch.no_grad():
            model.layers[0].bias[:] = -1000.0
        records = self.measure(model=model)
        self.assertEqual(records[0]["dead_fraction"], 1.0)
        self.assertEqual((records[0]["effective_rank"], records[0]["zero_matrix"]), (0.0, True))
        # layer 2 then sees a constant input, so every unit is constant over the probe. Units with a positive
        # bias are not dead, but the layer has no spread to measure, so its matrix is a zero matrix after centering.
        self.assertEqual(records[1]["dead_units"], int((model.layers[1].bias <= 0).sum()))
        self.assertEqual((records[1]["effective_rank"], records[1]["zero_matrix"]), (0.0, True))
        self.assertEqual(records[1]["normalized_effective_rank"], 0.0)

    def test_the_result_does_not_depend_on_the_probe_chunk_size(self):
        baseline = self.measure(chunk_size=100)
        for size in (1, 7, 25, 50, 64, 500):
            other = self.measure(chunk_size=size)
            for first, second in zip(baseline, other):
                with self.subTest(chunk=size, layer=first["layer"]):
                    self.assertEqual(first["dead_units"], second["dead_units"])
                    self.assertAlmostEqual(first["effective_rank"], second["effective_rank"], places=4)
                    self.assertEqual(first["probe_sha256"], second["probe_sha256"])

    def test_the_probe_is_the_third_source_permutation_of_the_fixed_probe_examples(self):
        data = self.data
        indices = data.probe.dataset_indices
        permutation = data.permutations.for_task(2)
        expected = (data.images[indices][:, permutation].astype(np.float32) / np.float32(255.0))
        digest = probe_digest(torch.from_numpy(np.ascontiguousarray(expected)))
        for record in self.measure():
            self.assertEqual(record["probe_sha256"], digest)
            self.assertEqual(record["probe_task_index"], 2)
            self.assertEqual(record["probe_examples"], indices.size)
        wrong = data.permutations.for_task(3)
        other = (data.images[indices][:, wrong].astype(np.float32) / np.float32(255.0))
        self.assertNotEqual(probe_digest(torch.from_numpy(np.ascontiguousarray(other))), digest)

    def test_record_fields(self):
        record = self.measure(name="adaptation_task_3", kind="adaptation_task_end", event=17, digest="a" * 64)[0]
        self.assertEqual((record["event"], record["seed"], record["model"], record["boundary"]), (17, SEED, "B", "adaptation_task_3"))
        self.assertEqual((record["moment"], record["state_sha256"], record["layer"]), ("end_of_adaptation_task_3", "a" * 64, 1))
        self.assertEqual(moment_name(boundary_record("B")), "pre_adaptation")
        self.assertEqual(sorted(record), sorted([
            "event", "seed", "model", "boundary", "boundary_kind", "moment", "total_update", "state_sha256", "probe_sha256",
            "probe_examples", "probe_task_index", "layer", "width", "dead_units", "dead_fraction", "effective_rank",
            "normalized_effective_rank", "zero_matrix", "singular_value_sum"]))

    def test_the_observer_ignores_boundaries_that_are_not_diagnostic_moments(self):
        observer = DiagnosticObserver(CFG)
        for kind in ("source_task_end", "source_end"):
            observer.on_boundary(boundary_record("A", name=kind, kind=kind), self.model, self.data)
        self.assertEqual(observer.records, [])
        observer.on_boundary(boundary_record("B"), self.model, self.data)
        self.assertEqual(len(observer.records), 2)
        with self.assertRaises(ConfigurationInconsistencyError):
            observer.on_boundary(boundary_record("B"), self.model, self.data)

    def test_invalid_chunk_sizes_are_rejected(self):
        for size in (0, -1, 2.5, True, None):
            with self.assertRaises(ConfigurationInconsistencyError):
                DiagnosticObserver(CFG, chunk_size=size)


class NonMutationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic_data(CFG, SEED)

    def fresh(self):
        return build_seed_models(CFG, SEED).students["B"]

    def test_parameters_buffers_gradients_and_flags_are_untouched(self):
        model = self.fresh()
        flags = [p.requires_grad for p in model.parameters()]
        state = {k: v.clone() for k, v in model.state_dict().items()}
        digest = state_sha256(model)
        DiagnosticObserver(CFG).measure(boundary_record("B"), model, self.data)
        self.assertEqual(state_sha256(model), digest)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, state[key]), key)
        self.assertEqual([p.requires_grad for p in model.parameters()], flags)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_every_module_keeps_its_own_training_flag(self):
        model = self.fresh()
        modules = list(model.modules())
        for pattern in ("all_train", "all_eval", "mixed"):
            for position, module in enumerate(modules):
                module.training = {"all_train": True, "all_eval": False, "mixed": position % 2 == 0}[pattern]
            before = [m.training for m in modules]
            DiagnosticObserver(CFG).measure(boundary_record("B"), model, self.data)
            self.assertEqual([m.training for m in modules], before, pattern)

    def test_a_frozen_teacher_stays_frozen_and_in_evaluation_mode(self):
        teacher = build_seed_models(CFG, SEED).teacher
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        teacher.eval()
        DiagnosticObserver(CFG).measure(boundary_record("A"), teacher, self.data)
        self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
        self.assertFalse(teacher.training)

    def test_random_streams_are_not_consumed(self):
        model = self.fresh()
        torch_state = torch.get_rng_state().clone()
        numpy_state = np.random.get_state()
        generator = np.random.default_rng(5)
        generator_state = generator.bit_generator.state
        DiagnosticObserver(CFG).measure(boundary_record("B"), model, self.data)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        after = np.random.get_state()
        self.assertEqual((numpy_state[0], int(numpy_state[2])), (after[0], int(after[2])))
        self.assertTrue(np.array_equal(numpy_state[1], after[1]))
        self.assertEqual(generator.bit_generator.state, generator_state)

    def test_optimizer_state_is_untouched(self):
        model = self.fresh()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss = model(torch.zeros(4, 784)).sum()
        loss.backward()
        optimizer.step()
        before = {id(p): {k: (v.clone() if torch.is_tensor(v) else v) for k, v in s.items()} for p, s in optimizer.state.items()}
        DiagnosticObserver(CFG).measure(boundary_record("B"), model, self.data)
        after = optimizer.state
        self.assertEqual(len(after), len(before))
        for parameter, entry in after.items():
            for key, value in entry.items():
                saved = before[id(parameter)][key]
                self.assertTrue(torch.equal(value, saved) if torch.is_tensor(value) else value == saved, key)

    def test_measuring_twice_gives_identical_records(self):
        model = self.fresh()
        observer = DiagnosticObserver(CFG)
        first = observer.measure(boundary_record("B"), model, self.data)
        second = observer.measure(boundary_record("B"), model, self.data)
        self.assertEqual(first, second)

    def test_a_pipeline_with_the_observer_has_the_digest_of_a_pipeline_without_it(self):
        plain = make_pipeline(CFG, SEED).run()
        observer = DiagnosticObserver(CFG)
        observed = make_pipeline(CFG, SEED, observers=[observer]).run()
        self.assertEqual(observed.digest(), plain.digest())
        self.assertEqual(observed.checksums, plain.checksums)
        self.assertEqual([u.loss for u in observed.updates], [u.loss for u in plain.updates])
        self.assertEqual([u.grad_norm for u in observed.updates], [u.grad_norm for u in plain.updates])
        self.assertEqual([u.batch_sha256 for u in observed.updates], [u.batch_sha256 for u in plain.updates])
        self.assertEqual([e.accuracy for e in observed.evaluations], [e.accuracy for e in plain.evaluations])
        self.assertEqual(observed.streams_consumed, plain.streams_consumed)
        self.assertEqual(observed.optimizer_steps, plain.optimizer_steps)
        self.assertEqual(len(observer.records), 4 * 6 * 2)

    def test_diagnostics_cover_exactly_the_configured_moments_for_every_model(self):
        observer = DiagnosticObserver(CFG)
        make_pipeline(CFG, SEED, observers=[observer]).run()
        wanted = {"pre_adaptation"} | {f"end_of_adaptation_task_{k}" for k in range(1, 6)}
        for model in "ABCD":
            records = [r for r in observer.records if r["model"] == model]
            self.assertEqual({r["moment"] for r in records}, wanted, model)
            self.assertEqual(sorted({r["layer"] for r in records}), [1, 2])
        self.assertEqual(len({r["probe_sha256"] for r in observer.records}), 1)
        self.assertEqual(len({r["state_sha256"] for r in observer.records if r["model"] == "A"}), 6)
        widths = {(r["model"], r["layer"]): r["width"] for r in observer.records}
        self.assertEqual({k: v for k, v in widths.items() if k[0] == "A"}, {("A", 1): 256, ("A", 2): 256})
        self.assertEqual({v for k, v in widths.items() if k[0] != "A"}, {64})

if __name__ == "__main__":
    unittest.main()
