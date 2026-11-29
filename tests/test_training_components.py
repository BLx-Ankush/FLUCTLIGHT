import dataclasses
import math
import unittest
from unittest import mock

import numpy as np

import support

support.require_memory_for_torch()

import torch  # noqa: E402

from cc001.datacontext import DataContext, prepare_batch  # noqa: E402
from cc001.evaluation import evaluate_accuracy  # noqa: E402
from cc001.failures import (  # noqa: E402
    BatchValidationError, ConfigurationInconsistencyError, DatasetIsolationError, NonFiniteGradientError,
    NonFiniteLossError, ResourceFailure,
)
from cc001.losses import cross_entropy_loss  # noqa: E402
from cc001.mnist import TestSplitLockedError, load_test_split  # noqa: E402
from cc001.models import build_seed_models, freeze, is_frozen, state_sha256  # noqa: E402
from cc001.optimizers import (  # noqa: E402
    build_optimizer, describe_optimizer, state_is_empty, step_counts, uniform_step_count,
    verify_independent, verify_optimizer,
)
from cc001.permutations import generate_permutation_set  # noqa: E402
from cc001.pipeline import configure_runtime, protocol_update_totals  # noqa: E402
from cc001.train import PipelineBudget, batch_digest, gradient_norm, training_step, unfreeze_model  # noqa: E402
from pipeline_support import synthetic_data  # noqa: E402

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

CFG = support.make_config()


def ce_function(logits, labels):
    return cross_entropy_loss(logits, labels), {}


def real_batch(rows=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(rows, 784, generator=generator), torch.randint(0, 10, (rows,), generator=generator)


class BatchPreparationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.images = rng.integers(0, 256, size=(60, 784), dtype=np.uint8)
        self.images[0, :4] = (0, 255, 128, 1)
        self.labels = (np.arange(60) % 10).astype(np.uint8)
        self.perm = generate_permutation_set(42, CFG.stream("permutation"), 8, 784).for_task(2)
        self.indices = np.array([0, 5, 17, 33, 59])

    def prepare(self, **overrides):
        arguments = dict(images=self.images, labels=self.labels, indices=self.indices, permutation=self.perm,
                         input_dim=784, num_classes=10)
        arguments.update(overrides)
        return prepare_batch(**arguments)

    def test_scaling_flattening_and_label_conversion(self):
        before = self.images.copy()
        inputs, labels = self.prepare()
        self.assertEqual(inputs.dtype, torch.float32)
        self.assertEqual(tuple(inputs.shape), (5, 784))
        self.assertEqual(labels.dtype, torch.int64)
        self.assertEqual(tuple(labels.shape), (5,))
        self.assertEqual(inputs.device.type, "cpu")
        self.assertEqual(labels.device.type, "cpu")
        expected = self.images[self.indices][:, self.perm].astype(np.float32) / 255.0
        self.assertTrue(np.array_equal(inputs.numpy(), expected))
        self.assertTrue(np.array_equal(labels.numpy(), self.labels[self.indices].astype(np.int64)))
        self.assertGreaterEqual(float(inputs.min()), 0.0)
        self.assertLessEqual(float(inputs.max()), 1.0)
        self.assertTrue(np.array_equal(self.images, before), "the stored images must not change")
        self.assertEqual(self.images.dtype, np.uint8)
        self.assertFalse(np.shares_memory(inputs.numpy(), self.images))

    def test_pixel_values_scale_exactly(self):
        identity = np.arange(784)
        inputs, _ = self.prepare(permutation=identity, indices=np.array([0]))
        row = inputs[0, :4].tolist()
        self.assertEqual(row[0], 0.0)
        self.assertEqual(row[1], 1.0)
        self.assertAlmostEqual(row[2], 128 / 255, places=7)
        self.assertAlmostEqual(row[3], 1 / 255, places=7)

    def test_permutation_is_applied_to_pixel_positions(self):
        identity_inputs, _ = self.prepare(permutation=np.arange(784))
        permuted_inputs, _ = self.prepare()
        self.assertTrue(torch.equal(permuted_inputs, identity_inputs[:, torch.from_numpy(self.perm.astype(np.int64))]))
        self.assertFalse(torch.equal(permuted_inputs, identity_inputs))

    def test_invalid_batches_are_rejected(self):
        cases = {
            "two-dimensional indices": dict(indices=np.array([[0, 1]])),
            "empty indices": dict(indices=np.array([], dtype=np.int64)),
            "float indices": dict(indices=np.array([0.0, 1.0])),
            "negative index": dict(indices=np.array([-1, 2])),
            "index past the pool": dict(indices=np.array([0, 60])),
            "wrong batch size": dict(batch_size=3),
            "permutation of the wrong length": dict(permutation=np.arange(783)),
            "permutation that repeats a position": dict(permutation=np.zeros(784, dtype=np.int64)),
            "wrong input dimension": dict(input_dim=700),
        }
        for label, overrides in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(BatchValidationError):
                    self.prepare(**overrides)
        bad_labels = self.labels.copy()
        bad_labels[5] = 10
        with self.assertRaisesRegex(BatchValidationError, "labels must lie in"):
            self.prepare(labels=bad_labels)


class DataContextTests(unittest.TestCase):
    def setUp(self):
        self.data = synthetic_data(CFG, 42)

    def test_training_batches_have_the_required_form(self):
        stream = self.data.stream("source", 0)
        inputs, labels = self.data.train_batch(stream.next_batch(), 0)
        self.assertEqual(tuple(inputs.shape), (128, 784))
        self.assertEqual(inputs.dtype, torch.float32)
        self.assertEqual(labels.dtype, torch.int64)
        self.assertEqual(tuple(labels.shape), (128,))

    def test_validation_examples_cannot_enter_training_batches(self):
        train = self.data.split.train_indices
        validation = self.data.split.validation_indices
        mixed = np.concatenate([train[:127], validation[:1]])
        with self.assertRaisesRegex(DatasetIsolationError, "validation"):
            self.data.train_batch(mixed, 0)
        outside = np.concatenate([train[:127], np.array([int(np.setdiff1d(np.arange(600), np.concatenate([train, validation]))[0])])])
        with self.assertRaisesRegex(DatasetIsolationError, "outside the training subset"):
            self.data.train_batch(outside, 0)
        with self.assertRaises(BatchValidationError):
            self.data.train_batch(np.concatenate([train[:127], np.array([10**6])]), 0)
        with self.assertRaises(BatchValidationError):
            self.data.train_batch(train[:100], 0)

    def test_streams_draw_only_training_indices(self):
        members = set(self.data.split.train_indices.tolist())
        for phase, count in (("source", 3), ("adaptation", 5)):
            for task in range(count):
                for batch in self.data.stream(phase, task).take(8):
                    self.assertTrue(set(batch.tolist()) <= members)

    def test_validation_chunks_cover_the_validation_subset_in_bounded_pieces(self):
        for size in (7, 40, 500):
            chunks = list(self.data.validation_chunks(3, size))
            self.assertEqual(sum(c[0].shape[0] for c in chunks), 100)
            self.assertLessEqual(max(c[0].shape[0] for c in chunks), size)
            self.assertTrue(all(c[1].dtype == torch.int64 and c[0].dtype == torch.float32 for c in chunks))
        joined = torch.cat([c[0] for c in self.data.validation_chunks(3, 7)])
        self.assertTrue(torch.equal(joined, torch.cat([c[0] for c in self.data.validation_chunks(3, 500)])))

    def test_probe_uses_the_third_source_permutation(self):
        probe = self.data.probe_inputs()
        self.assertEqual(tuple(probe.shape), (50, 784))
        expected, _ = prepare_batch(self.data.images, self.data.labels, self.data.probe.dataset_indices,
                                    self.data.permutations.for_task(2), input_dim=784, num_classes=10)
        self.assertTrue(torch.equal(probe, expected))
        self.assertFalse(torch.equal(probe, prepare_batch(self.data.images, self.data.labels, self.data.probe.dataset_indices,
                                                          self.data.permutations.for_task(3), input_dim=784, num_classes=10)[0]))

    def test_no_permuted_copy_of_the_dataset_is_kept(self):
        large = [name for name, value in vars(self.data).items() if isinstance(value, np.ndarray) and value.ndim == 2]
        self.assertEqual(large, ["images"], "only the stored uint8 images may be a two-dimensional dataset array")
        self.assertEqual(self.data.images.dtype, np.uint8)
        for _ in range(3):
            self.data.train_batch(self.data.stream("adaptation", 1).next_batch(), 4)
        self.assertEqual([n for n, v in vars(self.data).items() if isinstance(v, np.ndarray) and v.ndim == 2], ["images"])

    def test_construction_errors(self):
        good = synthetic_data(CFG, 42)
        split, probe, permutations = good.split, good.probe, good.permutations
        from cc001.mnist import TrainingData
        training = TrainingData(good.images, good.labels, tuple([60] * 10))
        with self.assertRaises(ConfigurationInconsistencyError):
            DataContext(CFG, (good.images, good.labels), split, probe, permutations, strict_protocol_sizes=False)
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "frozen protocol"):
            DataContext(CFG, training, split, probe, permutations, strict_protocol_sizes=True)
        with self.assertRaises(ConfigurationInconsistencyError):
            DataContext(CFG, TrainingData(good.images.astype(np.float32), good.labels, training.class_counts), split, probe, permutations, strict_protocol_sizes=False)
        with self.assertRaises(ConfigurationInconsistencyError):
            DataContext(CFG, TrainingData(good.images, good.labels[:-1], training.class_counts), split, probe, permutations, strict_protocol_sizes=False)
        stranger = generate_permutation_set(99, CFG.stream("permutation"), 8, 784)
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "neither an experimental seed"):
            DataContext(CFG, training, split, probe, stranger, strict_protocol_sizes=False)
        from cc001.splits import ProbeResult
        outside_probe = ProbeResult(positions=probe.positions, dataset_indices=split.train_indices[:50], per_class=5)
        with self.assertRaisesRegex(DatasetIsolationError, "probe"):
            DataContext(CFG, training, split, outside_probe, permutations, strict_protocol_sizes=False)
        with self.assertRaisesRegex(DatasetIsolationError, "outside the dataset"):
            from cc001.splits import SplitResult
            bad = SplitResult(np.array([0, 1, 10**6]), np.array([2, 3]), (1,), (1,), (1,))
            DataContext(CFG, training, bad, probe, permutations, strict_protocol_sizes=False)

    def test_the_locked_test_split_cannot_be_reached_from_a_context(self):
        with self.assertRaises(TestSplitLockedError):
            load_test_split(self.data)
        for name in ("test", "test_images", "test_labels", "test_split"):
            self.assertFalse(hasattr(self.data, name))


class OptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = build_seed_models(CFG, 42)

    def build(self, model=None):
        return build_optimizer(CFG.optimizer, model or build_seed_models(CFG, 42).students["B"])

    def test_adam_has_exactly_the_frozen_settings(self):
        model = build_seed_models(CFG, 42).students["B"]
        optimizer = build_optimizer(CFG.optimizer, model)
        self.assertIsInstance(optimizer, torch.optim.Adam)
        self.assertEqual(len(optimizer.param_groups), 1)
        group = optimizer.param_groups[0]
        self.assertEqual((group["lr"], tuple(group["betas"]), group["eps"], group["weight_decay"]), (0.001, (0.9, 0.999), 1e-08, 0.0))
        for flag in ("amsgrad", "maximize", "capturable", "differentiable", "decoupled_weight_decay"):
            self.assertIs(group[flag], False, flag)
        self.assertIsNone(group["foreach"])
        self.assertIsNone(group["fused"])
        self.assertEqual(len(group["params"]), 6)
        self.assertTrue(state_is_empty(optimizer))
        self.assertEqual(step_counts(optimizer), [0] * 6)
        verify_optimizer(optimizer, model, CFG.optimizer)

    def test_description_for_the_run_record(self):
        description = describe_optimizer(self.build())
        self.assertEqual(description["name"], "Adam")
        self.assertEqual((description["lr"], description["betas"], description["eps"]), (0.001, [0.9, 0.999], 1e-08))
        self.assertIn("single_tensor", description["resolved_implementation"])
        self.assertEqual(description["parameter_tensors"], 6)

    def test_optimizer_construction_is_reproducible(self):
        model = build_seed_models(CFG, 42).students["C"]
        first, second = build_optimizer(CFG.optimizer, model), build_optimizer(CFG.optimizer, model)
        self.assertEqual(describe_optimizer(first), describe_optimizer(second))
        self.assertEqual([id(p) for p in first.param_groups[0]["params"]], [id(p) for p in second.param_groups[0]["params"]])
        self.assertIsNot(first, second)

    def test_each_model_owns_an_independent_optimizer(self):
        built = build_seed_models(CFG, 42)
        models = {"A": built.teacher, **built.students}
        optimizers = {key: build_optimizer(CFG.optimizer, model) for key, model in models.items()}
        verify_independent(optimizers)
        for key, optimizer in optimizers.items():
            verify_optimizer(optimizer, models[key], CFG.optimizer)
            self.assertEqual({id(p) for p in optimizer.param_groups[0]["params"]}, {id(p) for p in models[key].parameters()})
        start = {key: state_sha256(model) for key, model in models.items()}
        inputs, labels = real_batch()
        training_step(models["B"], optimizers["B"], inputs, labels, ce_function)
        self.assertFalse(state_is_empty(optimizers["B"]))
        for key in ("A", "C", "D"):
            self.assertTrue(state_is_empty(optimizers[key]), f"stepping B must not create state for {key}")
            self.assertEqual(state_sha256(models[key]), start[key], f"stepping B must not change model {key}")
        self.assertNotEqual(state_sha256(models["B"]), start["B"])
        self.assertEqual(state_sha256(models["C"]), state_sha256(models["D"]))
        self.assertEqual(uniform_step_count(optimizers["B"]), 1)
        self.assertEqual(len({id(o.state) for o in optimizers.values()}), 4)

    def test_shared_parameters_between_optimizers_are_detected(self):
        model = build_seed_models(CFG, 42).students["B"]
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "share a parameter"):
            verify_independent({"one": build_optimizer(CFG.optimizer, model), "two": build_optimizer(CFG.optimizer, model)})

    def test_an_optimizer_bound_to_another_model_is_detected(self):
        built = build_seed_models(CFG, 42)
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "exactly this model"):
            verify_optimizer(build_optimizer(CFG.optimizer, built.students["B"]), built.students["C"], CFG.optimizer)

    def test_unsupported_or_incorrect_configurations_fail_explicitly(self):
        model = build_seed_models(CFG, 42).students["B"]
        variants = [
            dict(name="SGD"), dict(amsgrad=True), dict(maximize=True), dict(capturable=True), dict(differentiable=True),
            dict(decoupled_weight_decay=True), dict(weight_decay=0.01), dict(foreach="true"), dict(fused="true"),
            dict(gradient_clipping="norm"), dict(learning_rate_schedule="cosine"),
        ]
        for change in variants:
            with self.subTest(change=change):
                with self.assertRaises(ConfigurationInconsistencyError):
                    build_optimizer(dataclasses.replace(CFG.optimizer, **change), model)
        with self.assertRaises(ConfigurationInconsistencyError):
            build_optimizer({"lr": 0.001}, model)
        frozen = freeze(build_seed_models(CFG, 42).teacher)
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "frozen model"):
            build_optimizer(CFG.optimizer, frozen)
        with self.assertRaises(ConfigurationInconsistencyError):
            build_optimizer(CFG.optimizer, torch.nn.Sequential())
        wrong_lr = dataclasses.replace(CFG.optimizer, lr=0.01)
        optimizer = build_optimizer(CFG.optimizer, model)
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "lr"):
            verify_optimizer(optimizer, model, wrong_lr)

    def test_step_counts_follow_the_steps_actually_taken(self):
        model = build_seed_models(CFG, 42).students["B"]
        optimizer = build_optimizer(CFG.optimizer, model)
        for expected in range(1, 4):
            inputs, labels = real_batch(seed=expected)
            training_step(model, optimizer, inputs, labels, ce_function)
            self.assertEqual(uniform_step_count(optimizer), expected)
            self.assertEqual(set(step_counts(optimizer)), {expected})
        del optimizer.state[next(iter(optimizer.state))]
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "different step counts"):
            uniform_step_count(optimizer)

    def test_adam_moment_state_is_per_parameter_and_independent_of_other_optimizers(self):
        built = build_seed_models(CFG, 42)
        b, c = built.students["B"], built.students["C"]
        opt_b, opt_c = build_optimizer(CFG.optimizer, b), build_optimizer(CFG.optimizer, c)
        inputs, labels = real_batch()
        training_step(b, opt_b, inputs, labels, ce_function)
        training_step(c, opt_c, inputs, labels, ce_function)
        for p_b, p_c in zip(b.parameters(), c.parameters()):
            self.assertNotEqual(opt_b.state[p_b]["exp_avg"].data_ptr(), opt_c.state[p_c]["exp_avg"].data_ptr())
            self.assertTrue(torch.equal(opt_b.state[p_b]["exp_avg"], opt_c.state[p_c]["exp_avg"]), "identical start, batch, and loss give identical state")


class TrainingStepTests(unittest.TestCase):
    def setUp(self):
        self.model = build_seed_models(CFG, 42).students["B"]
        self.optimizer = build_optimizer(CFG.optimizer, self.model)
        self.inputs, self.labels = real_batch(32, seed=3)
        self.start = state_sha256(self.model)

    def assert_untouched(self):
        self.assertEqual(state_sha256(self.model), self.start, "a failed step must not change any parameter")
        self.assertTrue(state_is_empty(self.optimizer), "a failed step must not create optimizer state")

    def test_a_good_step_updates_parameters_and_reports_finite_values(self):
        result = training_step(self.model, self.optimizer, self.inputs, self.labels, ce_function, {"seed": 42})
        self.assertNotEqual(state_sha256(self.model), self.start)
        self.assertTrue(math.isfinite(result.loss) and math.isfinite(result.grad_norm))
        self.assertGreater(result.grad_norm, 0.0)
        self.assertEqual(uniform_step_count(self.optimizer), 1)
        manual = math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in self.model.parameters()))
        self.assertAlmostEqual(result.grad_norm, manual, places=10)
        self.assertAlmostEqual(gradient_norm(self.model), manual, places=10)

    def test_non_finite_loss_is_detected_before_any_update(self):
        def nan_loss(logits, labels):
            return logits.sum() * float("nan"), {}
        with self.assertRaises(NonFiniteLossError) as context:
            training_step(self.model, self.optimizer, self.inputs, self.labels, nan_loss, {"seed": 42, "model": "B"})
        self.assertEqual(context.exception.context["model"], "B")
        self.assertEqual(context.exception.context["loss"], "nan")
        self.assert_untouched()

    def test_non_finite_logits_are_detected_before_any_update(self):
        with torch.no_grad():
            self.model.layers[2].bias[0] = float("nan")
        self.start = state_sha256(self.model)
        with self.assertRaisesRegex(NonFiniteLossError, "non-finite logits"):
            training_step(self.model, self.optimizer, self.inputs, self.labels, ce_function, {"seed": 42})
        self.assertEqual(state_sha256(self.model), self.start)
        self.assertTrue(state_is_empty(self.optimizer))

    def test_non_finite_gradients_are_detected_before_the_optimizer_steps(self):
        class NanGradient(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value):
                return value.clone()

            @staticmethod
            def backward(ctx, grad):
                return grad * float("nan")

        def bad_gradient(logits, labels):
            return NanGradient.apply(logits).mean(), {}
        with self.assertRaisesRegex(NonFiniteGradientError, "non-finite gradient"):
            training_step(self.model, self.optimizer, self.inputs, self.labels, bad_gradient, {"seed": 42, "model": "B"})
        self.assert_untouched()

    def test_a_missing_gradient_is_a_failure(self):
        self.model.unused = torch.nn.Parameter(torch.zeros(3))
        self.optimizer = torch.optim.Adam(list(self.model.parameters()))
        with self.assertRaisesRegex(NonFiniteGradientError, "no gradient"):
            training_step(self.model, self.optimizer, self.inputs, self.labels, ce_function, {"seed": 42})

    def test_invalid_labels_and_loss_shapes_are_rejected(self):
        with self.assertRaisesRegex(BatchValidationError, "loss inputs were rejected"):
            training_step(self.model, self.optimizer, self.inputs, self.labels.float(), ce_function, {"seed": 42})
        with self.assertRaisesRegex(BatchValidationError, "scalar"):
            training_step(self.model, self.optimizer, self.inputs, self.labels, lambda l, y: (l.sum(dim=1), {}), {"seed": 42})
        self.assert_untouched()

    def test_batch_digest_identifies_batches(self):
        a = batch_digest(np.arange(128))
        self.assertEqual(len(a), 16)
        self.assertTrue(all(c in "0123456789abcdef" for c in a))
        self.assertEqual(a, batch_digest(np.arange(128, dtype=np.int32)))
        self.assertNotEqual(a, batch_digest(np.arange(1, 129)))
        self.assertNotEqual(a, batch_digest(np.arange(128)[::-1]))

    def test_unfreezing_restores_trainability_without_changing_values(self):
        teacher = build_seed_models(CFG, 42).teacher
        freeze(teacher)
        digest = state_sha256(teacher)
        self.assertTrue(is_frozen(teacher))
        returned = unfreeze_model(teacher)
        self.assertIs(returned, teacher)
        self.assertFalse(is_frozen(teacher))
        self.assertTrue(teacher.training)
        self.assertTrue(all(p.requires_grad for p in teacher.parameters()))
        self.assertEqual(state_sha256(teacher), digest)
        build_optimizer(CFG.optimizer, teacher)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.data = synthetic_data(CFG, 42)
        self.model = build_seed_models(CFG, 42).students["B"]

    def manual_counts(self, task):
        correct = 0
        with torch.no_grad():
            for inputs, labels in self.data.validation_chunks(task, 500):
                correct += int((self.model(inputs).argmax(dim=1) == labels).sum())
        return correct

    def test_counts_and_denominators(self):
        for task in range(8):
            with self.subTest(task=task):
                counts = evaluate_accuracy(self.model, self.data, task)
                self.assertEqual(counts.total, 100)
                self.assertEqual(counts.correct, self.manual_counts(task))
                self.assertTrue(0 <= counts.correct <= counts.total)
                self.assertEqual(counts.accuracy, counts.correct / counts.total)
        self.assertEqual(evaluate_accuracy(self.model, self.data, 0, chunk_size=7), evaluate_accuracy(self.model, self.data, 0))

    def test_a_perfectly_predicting_model_scores_one(self):
        class Oracle(torch.nn.Module):
            """Returns logits that put all weight on the true label of each chunk, in the order chunks are requested."""

            def __init__(self, chunks):
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.zeros(1))
                self.queue = list(chunks)

            def forward(self, inputs):
                labels = self.queue.pop(0)
                return torch.nn.functional.one_hot(labels, 10).float() * 10.0
        oracle = Oracle([labels for _, labels in self.data.validation_chunks(3, 500)])
        counts = evaluate_accuracy(oracle, self.data, 3)
        self.assertEqual((counts.correct, counts.total, counts.accuracy), (100, 100, 1.0))

    def test_evaluation_does_not_modify_parameters_optimizer_state_or_streams(self):
        optimizer = build_optimizer(CFG.optimizer, self.model)
        stream = self.data.stream("adaptation", 0)
        for _ in range(3):
            inputs, labels = self.data.train_batch(stream.next_batch(), 3)
            training_step(self.model, optimizer, inputs, labels, ce_function)
        digest = state_sha256(self.model)
        emitted = stream.batches_emitted
        moments = [(p, optimizer.state[p]["exp_avg"].clone(), optimizer.state[p]["exp_avg_sq"].clone(), optimizer.state[p]["step"].clone())
                   for p in self.model.parameters()]
        gradients = [p.grad.clone() for p in self.model.parameters()]
        rng_state = torch.get_rng_state().clone()
        numpy_state = np.random.get_state()[1].copy()
        for task in range(8):
            evaluate_accuracy(self.model, self.data, task)
        self.assertEqual(state_sha256(self.model), digest)
        self.assertEqual(stream.batches_emitted, emitted)
        for p, exp_avg, exp_avg_sq, step in moments:
            self.assertTrue(torch.equal(optimizer.state[p]["exp_avg"], exp_avg))
            self.assertTrue(torch.equal(optimizer.state[p]["exp_avg_sq"], exp_avg_sq))
            self.assertTrue(torch.equal(optimizer.state[p]["step"], step))
        for p, gradient in zip(self.model.parameters(), gradients):
            self.assertTrue(torch.equal(p.grad, gradient), "evaluation must not touch gradients")
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))
        self.assertTrue(np.array_equal(np.random.get_state()[1], numpy_state))
        self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(uniform_step_count(optimizer), 3)

    def test_evaluation_builds_no_graph(self):
        seen = []
        original = self.model.forward

        def spy(inputs):
            out = original(inputs)
            seen.append((torch.is_grad_enabled(), out.requires_grad, out.grad_fn))
            return out
        with mock.patch.object(self.model, "forward", spy):
            evaluate_accuracy(self.model, self.data, 0)
        self.assertTrue(seen)
        self.assertTrue(all(g is False and r is False and f is None for g, r, f in seen))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_training_mode_is_restored_exactly(self):
        for setup in ("train", "eval", "mixed"):
            with self.subTest(setup=setup):
                if setup == "train":
                    self.model.train()
                elif setup == "eval":
                    self.model.eval()
                else:
                    self.model.train()
                    self.model.layers[1].eval()
                    self.model.layers[2].eval()
                before = {name: m.training for name, m in self.model.named_modules()}
                evaluate_accuracy(self.model, self.data, 1)
                self.assertEqual({name: m.training for name, m in self.model.named_modules()}, before)

    def test_training_mode_is_restored_after_a_failure(self):
        self.model.train()
        with mock.patch.object(self.data, "validation_chunks", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                evaluate_accuracy(self.model, self.data, 0)
        self.assertTrue(all(m.training for m in self.model.modules()))
        with torch.no_grad():
            self.model.layers[2].bias[1] = float("inf")
        self.model.layers[1].eval()
        with self.assertRaises(NonFiniteLossError):
            evaluate_accuracy(self.model, self.data, 0)
        self.assertEqual([m.training for m in self.model.layers], [True, False, True])

    def test_evaluation_reads_only_validation_data(self):
        with mock.patch.object(self.data, "train_batch", side_effect=AssertionError("training data must not be used")), \
             mock.patch.object(self.data, "stream", side_effect=AssertionError("no stream may be used")):
            self.assertEqual(evaluate_accuracy(self.model, self.data, 2).total, 100)

    def test_invalid_tasks_are_rejected(self):
        for task in (-1, 8, True, 2.5):
            with self.subTest(task=task):
                with self.assertRaises(BatchValidationError):
                    evaluate_accuracy(self.model, self.data, task)


class BudgetAndRuntimeTests(unittest.TestCase):
    def test_protocol_budget_matches_the_frozen_configuration(self):
        budget = PipelineBudget.from_config(CFG)
        self.assertEqual((budget.source_updates_per_task, budget.adaptation_updates_per_task, budget.curve_updates,
                          budget.source_tasks, budget.adaptation_tasks, budget.protocol), (100, 100, (0, 10, 25, 50, 75, 100), 3, 5, True))
        self.assertEqual(budget.expected_updates(), {"A": 800, "B": 800, "C": 800, "D": 500})
        self.assertEqual(budget.expected_seed_total(), 2900)
        totals = protocol_update_totals(CFG)
        self.assertEqual((totals["per_seed"], totals["seeds"], totals["all_seeds"]), (2900, 5, 14500))
        budget.check_against(CFG)

    def test_reduced_budget_is_marked_and_validated(self):
        budget = PipelineBudget.reduced(CFG, 4, 5, [0, 1, 3, 5])
        self.assertFalse(budget.protocol)
        self.assertEqual(budget.curve_updates, (0, 1, 3, 5))
        self.assertEqual(budget.expected_updates(), {"A": 37, "B": 37, "C": 37, "D": 25})
        self.assertEqual(budget.expected_seed_total(), 136)
        budget.check_against(CFG)

    def test_invalid_budgets_are_rejected(self):
        for args in [(0, 5, (0, 5)), (4, 0, (0,)), (4, 5, (1, 5)), (4, 5, (0, 3)), (4, 5, (0, 3, 3, 5)), (4, 5, (5, 0)), (4, 5, ()),
                     (True, 5, (0, 5)), (4, 5.0, (0, 5))]:
            with self.subTest(args=args):
                with self.assertRaises(ConfigurationInconsistencyError):
                    PipelineBudget.reduced(CFG, *args)

    def test_a_tampered_protocol_budget_is_detected(self):
        tampered = dataclasses.replace(PipelineBudget.from_config(CFG), source_updates_per_task=99, curve_updates=(0, 10, 25, 50, 75, 100))
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "equal the frozen configuration"):
            tampered.check_against(CFG)
        with self.assertRaises(ConfigurationInconsistencyError):
            dataclasses.replace(PipelineBudget.reduced(CFG, 4, 5, (0, 5)), source_tasks=2).check_against(CFG)

    def test_runtime_settings_are_applied(self):
        runtime = configure_runtime(CFG)
        self.assertEqual((runtime["intra_op_threads"], runtime["inter_op_threads"], runtime["dataloader_workers"], runtime["device"]),
                         (2, 1, 0, "cpu"))
        self.assertTrue(runtime["deterministic_algorithms"])
        self.assertEqual(torch.get_num_threads(), 2)
        self.assertEqual(torch.get_num_interop_threads(), 1)
        self.assertTrue(torch.are_deterministic_algorithms_enabled())

    def test_an_unsettable_thread_count_is_a_resource_failure(self):
        with mock.patch.object(torch, "get_num_interop_threads", return_value=2), \
             mock.patch.object(torch, "set_num_interop_threads", side_effect=RuntimeError("too late")):
            with self.assertRaisesRegex(ResourceFailure, "inter-op"):
                configure_runtime(CFG)

    def test_configuration_changes_are_reflected_in_the_budget(self):
        other = support.make_config(lambda raw: (support.set_path(raw, ["training", "source_phase", "updates_per_task"], 50),
                                                 support.set_path(raw, ["training", "source_phase", "A", "total_updates"], 150),
                                                 support.set_path(raw, ["training", "source_phase", "B_and_C", "total_updates"], 150)))
        budget = PipelineBudget.from_config(other)
        self.assertEqual(budget.expected_updates()["A"], 150 + 500)


if __name__ == "__main__":
    unittest.main()
