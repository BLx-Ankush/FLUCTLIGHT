import gc
import itertools
import math
import unittest
import weakref
from unittest import mock

import numpy as np

import support

support.require_memory_for_torch()

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from cc001 import models  # noqa: E402
from cc001.batches import make_stream, sequence_sha256  # noqa: E402
from cc001.config import ModelSpec  # noqa: E402
from cc001.models import (  # noqa: E402
    MLP, ModelError, build_model, build_seed_models, canonical_student_state, count_trainable_parameters,
    freeze, get_state, is_frozen, make_torch_generator, set_state, state_sha256, teacher_initial_state,
)
from cc001.permutations import generate_permutation_set  # noqa: E402
from cc001.splits import SplitResult  # noqa: E402

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

CFG = support.make_config()


def batch(rows, features=784, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(rows, features, generator=generator)


def storage_pointers(model):
    return {name: (p.data_ptr(), p.untyped_storage().data_ptr()) for name, p in model.named_parameters()}


class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.built = build_seed_models(CFG, 42)

    def test_exact_teacher_parameter_count(self):
        teacher = self.built.teacher
        self.assertEqual(count_trainable_parameters(teacher), 269322)
        self.assertEqual([tuple(p.shape) for p in teacher.parameters()],
                         [(256, 784), (256,), (256, 256), (256,), (10, 256), (10,)])
        for layer in teacher.layers:
            self.assertEqual(len(list(layer.parameters())), 2, "each layer holds a weight and a bias")
        self.assertEqual(sum(p.numel() for p in teacher.parameters()), 200960 + 65792 + 2570)

    def test_exact_student_parameter_counts(self):
        for key, student in self.built.students.items():
            with self.subTest(model=key):
                self.assertEqual(count_trainable_parameters(student), 55050)
                self.assertEqual([tuple(p.shape) for p in student.parameters()],
                                 [(64, 784), (64,), (64, 64), (64,), (10, 64), (10,)])
                self.assertEqual(sum(p.numel() for p in student.parameters()), 50240 + 4160 + 650)

    def test_counts_agree_with_the_protocol_configuration(self):
        counts = {"A": count_trainable_parameters(self.built.teacher),
                  **{k: count_trainable_parameters(m) for k, m in self.built.students.items()}}
        for key, count in counts.items():
            self.assertEqual(count, CFG.models.spec(key).trainable_parameters, key)
        self.assertEqual(self.built.teacher.layer_sizes, (784, 256, 256, 10))

    def test_biases_are_enabled_and_every_parameter_is_trainable(self):
        for model in [self.built.teacher, *self.built.students.values()]:
            self.assertEqual(len(model.layers), 3)
            for layer in model.layers:
                self.assertIsNotNone(layer.bias)
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
            self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))

    def test_output_shape(self):
        self.assertEqual(tuple(self.built.teacher(batch(5)).shape), (5, 10))
        for student in self.built.students.values():
            self.assertEqual(tuple(student(batch(5)).shape), (5, 10))
            self.assertEqual(student(batch(5)).dtype, torch.float32)

    def test_hidden_activation_shapes(self):
        teacher_hidden = self.built.teacher.hidden_activations(batch(6))
        self.assertEqual([tuple(h.shape) for h in teacher_hidden], [(6, 256), (6, 256)])
        for student in self.built.students.values():
            self.assertEqual([tuple(h.shape) for h in student.hidden_activations(batch(6))], [(6, 64), (6, 64)])

    def test_hidden_activations_are_post_relu(self):
        student = self.built.students["B"]
        x = batch(32, seed=3)
        first, second = student.hidden_activations(x)
        expected_first = F.relu(student.layers[0](x))
        expected_second = F.relu(student.layers[1](expected_first))
        torch.testing.assert_close(first, expected_first)
        torch.testing.assert_close(second, expected_second)
        self.assertGreaterEqual(float(first.min()), 0.0)
        self.assertGreaterEqual(float(second.min()), 0.0)
        self.assertTrue(bool((first == 0).any()), "a ReLU layer on random inputs must zero some units")

    def test_outputs_are_raw_logits_without_a_softmax(self):
        student = self.built.students["B"]
        x = batch(16, seed=5)
        logits = student(x)
        manual = student.layers[2](F.relu(student.layers[1](F.relu(student.layers[0](x)))))
        torch.testing.assert_close(logits, manual)
        self.assertFalse(torch.allclose(logits.sum(dim=1), torch.ones(16)), "rows must not be probabilities")
        self.assertTrue(bool((logits < 0).any()), "raw logits can be negative")
        self.assertTrue({type(m) for m in student.modules()} == {MLP, nn.ModuleList, nn.Linear})

    def test_input_batch_sizes(self):
        student = self.built.students["C"]
        for rows in (1, 2, 7, 128, 1000):
            with self.subTest(rows=rows):
                out = student(batch(rows, seed=rows))
                self.assertEqual(tuple(out.shape), (rows, 10))
        x = batch(9, seed=11)
        whole = student(x)
        for i in range(9):
            torch.testing.assert_close(whole[i], student(x[i : i + 1])[0], rtol=1e-5, atol=1e-6)
        self.assertEqual(tuple(student(torch.zeros(0, 784)).shape), (0, 10))

    def test_invalid_inputs_are_rejected(self):
        student = self.built.students["B"]
        bad = [torch.zeros(784), torch.zeros(2, 783), torch.zeros(2, 785), torch.zeros(2, 784, 1),
               torch.zeros(2, 784, dtype=torch.float64), torch.zeros(2, 784, dtype=torch.int64), [[0.0] * 784], None]
        for value in bad:
            with self.subTest(kind=type(value).__name__, shape=getattr(value, "shape", None)):
                with self.assertRaises(ModelError):
                    student(value)
                with self.assertRaises(ModelError):
                    student.hidden_activations(value)

    def test_invalid_layer_sizes_are_rejected(self):
        generator = make_torch_generator([1, 2])
        for sizes in ([784], [], [784, 0, 10], [784, -1, 10], [784, True, 10], [784, 6.5, 10]):
            with self.subTest(sizes=sizes):
                with self.assertRaises(ModelError):
                    MLP(sizes, generator)

    def test_parameter_count_mismatch_with_the_protocol_is_an_error(self):
        wrong = ModelSpec(key="B", name="Distilled student", layer_sizes=(784, 64, 64, 10), trainable_parameters=55051, init_stream="student_init")
        with self.assertRaisesRegex(ModelError, "55050"):
            build_model(wrong, make_torch_generator([1, 2]))


class InitializationTests(unittest.TestCase):
    def test_teacher_initialization_is_deterministic(self):
        for seed in CFG.experimental_seeds:
            with self.subTest(seed=seed):
                first, second = teacher_initial_state(CFG, seed), teacher_initial_state(CFG, seed)
                self.assertEqual(state_sha256(first), state_sha256(second))
                for name in first:
                    self.assertTrue(torch.equal(first[name], second[name]), name)
        digests = {state_sha256(teacher_initial_state(CFG, s)) for s in CFG.experimental_seeds}
        self.assertEqual(len(digests), len(CFG.experimental_seeds), "different seeds give different teachers")

    def test_student_initialization_is_deterministic(self):
        for seed in CFG.experimental_seeds:
            with self.subTest(seed=seed):
                first, second = canonical_student_state(CFG, seed), canonical_student_state(CFG, seed)
                self.assertEqual(state_sha256(first), state_sha256(second))
        digests = {state_sha256(canonical_student_state(CFG, s)) for s in CFG.experimental_seeds}
        self.assertEqual(len(digests), len(CFG.experimental_seeds))
        again = build_seed_models(CFG, 44)
        self.assertEqual(again.record(), build_seed_models(CFG, 44).record())

    def test_b_c_and_d_start_from_identical_parameters(self):
        for seed in CFG.experimental_seeds:
            with self.subTest(seed=seed):
                built = build_seed_models(CFG, seed)
                canonical = canonical_student_state(CFG, seed)
                digests = {key: state_sha256(model) for key, model in built.students.items()}
                self.assertEqual(len(set(digests.values())), 1, digests)
                self.assertEqual(digests["B"], state_sha256(canonical))
                self.assertEqual(digests["B"], built.canonical_student_sha256)
                for key, model in built.students.items():
                    for name, tensor in model.state_dict().items():
                        self.assertTrue(torch.equal(tensor, canonical[name]), f"{key}.{name}")

    def test_the_teacher_start_is_not_the_student_start(self):
        built = build_seed_models(CFG, 42)
        self.assertNotEqual(built.teacher_sha256, built.canonical_student_sha256)
        self.assertEqual(built.teacher_sha256, state_sha256(teacher_initial_state(CFG, 42)))

    def test_default_linear_scheme_matches_pytorch(self):
        saved = torch.get_rng_state()
        try:
            torch.manual_seed(123)
            reference = [nn.Linear(784, 64), nn.Linear(64, 64), nn.Linear(64, 10)]
        finally:
            torch.set_rng_state(saved)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(123)
        model = MLP((784, 64, 64, 10), generator)
        for ours, theirs in zip(model.layers, reference):
            self.assertTrue(torch.equal(ours.weight, theirs.weight))
            self.assertTrue(torch.equal(ours.bias, theirs.bias))

    def test_initial_values_follow_the_default_bounds(self):
        built = build_seed_models(CFG, 43)
        for model in [built.teacher, built.students["B"]]:
            for layer in model.layers:
                bound = 1.0 / math.sqrt(layer.in_features)
                weight, bias = layer.weight.detach(), layer.bias.detach()
                self.assertLessEqual(float(weight.abs().max()), bound)
                self.assertLessEqual(float(bias.abs().max()), bound)
                self.assertAlmostEqual(float(weight.std()), bound / math.sqrt(3.0), delta=0.05 * bound)

    def test_student_storage_is_independent(self):
        built = build_seed_models(CFG, 42)
        models_ = {"A": built.teacher, **built.students}
        pointers = {key: storage_pointers(m) for key, m in models_.items()}
        for (key_one, one), (key_two, two) in itertools.combinations(pointers.items(), 2):
            for name in one:
                if name in two:
                    self.assertNotEqual(one[name][0], two[name][0], f"{key_one}/{key_two}.{name} share a tensor")
                    self.assertNotEqual(one[name][1], two[name][1], f"{key_one}/{key_two}.{name} share storage")
        for key in "BCD":
            self.assertEqual(len({s for _, s in pointers[key].values()}), len(pointers[key]), "no two parameters share storage")
        canonical = canonical_student_state(CFG, 42)
        for key in "BCD":
            for name, tensor in built.students[key].named_parameters():
                self.assertNotEqual(tensor.data_ptr(), canonical[name].data_ptr())

    def test_modifying_one_student_leaves_the_others_unchanged(self):
        built = build_seed_models(CFG, 42)
        start = built.canonical_student_sha256
        teacher_start = built.teacher_sha256
        with torch.no_grad():
            for parameter in built.students["B"].parameters():
                parameter.add_(1.0)
        self.assertNotEqual(state_sha256(built.students["B"]), start)
        self.assertEqual(state_sha256(built.students["C"]), start)
        self.assertEqual(state_sha256(built.students["D"]), start)
        self.assertEqual(state_sha256(built.teacher), teacher_start)
        built.students["C"].layers[0].weight.data.zero_()
        self.assertEqual(state_sha256(built.students["D"]), start)
        self.assertEqual(state_sha256(canonical_student_state(CFG, 42)), start, "the canonical state is regenerated, not shared")
        rebuilt = build_seed_models(CFG, 42)
        self.assertEqual(rebuilt.canonical_student_sha256, start)

    def test_model_d_is_untrained_and_trainable(self):
        built = build_seed_models(CFG, 42)
        self.assertEqual(state_sha256(built.students["D"]), built.canonical_student_sha256)
        self.assertTrue(all(p.requires_grad for p in built.students["D"].parameters()))
        self.assertTrue(all(p.grad is None for p in built.students["D"].parameters()))
        self.assertFalse(is_frozen(built.teacher), "the teacher is frozen only after its source training")

    def test_building_models_does_not_move_other_random_streams(self):
        global_before = torch.get_rng_state().clone()
        numpy_before = np.random.get_state()[1].copy()
        build_seed_models(CFG, 42)
        self.assertTrue(torch.equal(global_before, torch.get_rng_state()), "the global PyTorch generator moved")
        self.assertTrue(np.array_equal(numpy_before, np.random.get_state()[1]), "the global NumPy generator moved")

    def test_dataset_and_minibatch_streams_are_unaffected_by_model_initialization(self):
        order = np.random.default_rng(0).permutation(1500)
        split = SplitResult(np.sort(order[:1000]), np.sort(order[1000:1300]), (1500,), (1000,), (300,))
        before = sequence_sha256(make_stream(CFG, split, "source", 42, 0), 20)
        permutations_before = generate_permutation_set(42, CFG.stream("permutation"), 8, 784).checksums()
        for seed in CFG.experimental_seeds:
            build_seed_models(CFG, seed)
        self.assertEqual(sequence_sha256(make_stream(CFG, split, "source", 42, 0), 20), before)
        self.assertEqual(generate_permutation_set(42, CFG.stream("permutation"), 8, 784).checksums(), permutations_before)

    def test_model_initialization_is_unaffected_by_dataset_activity(self):
        start = build_seed_models(CFG, 45).record()
        order = np.random.default_rng(1).permutation(1500)
        split = SplitResult(np.sort(order[:1000]), np.sort(order[1000:1300]), (1500,), (1000,), (300,))
        for phase, count in (("source", 3), ("adaptation", 5)):
            for task in range(count):
                make_stream(CFG, split, phase, 45, task).take(30)
        generate_permutation_set(45, CFG.stream("permutation"), 8, 784)
        self.assertEqual(build_seed_models(CFG, 45).record(), start)

    def test_teacher_and_student_streams_are_independent(self):
        base_teacher = state_sha256(teacher_initial_state(CFG, 42))
        base_student = state_sha256(canonical_student_state(CFG, 42))
        other_teacher = support.make_config(lambda raw: support.set_path(raw, ["rng", "streams", "teacher_init", "entropy_template"], "[seed, 29]"))
        other_student = support.make_config(lambda raw: support.set_path(raw, ["rng", "streams", "student_init", "entropy_template"], "[seed, 28]"))
        self.assertNotEqual(state_sha256(teacher_initial_state(other_teacher, 42)), base_teacher)
        self.assertEqual(state_sha256(canonical_student_state(other_teacher, 42)), base_student)
        self.assertNotEqual(state_sha256(canonical_student_state(other_student, 42)), base_student)
        self.assertEqual(state_sha256(teacher_initial_state(other_student, 42)), base_teacher)

    def test_private_generators_repeat_and_do_not_share_state(self):
        one, two = make_torch_generator([42, 21]), make_torch_generator([42, 21])
        self.assertTrue(torch.equal(torch.rand(5, generator=one), torch.rand(5, generator=two)))
        self.assertFalse(torch.equal(torch.rand(5, generator=one), torch.rand(5, generator=make_torch_generator([42, 20]))))

    def test_invalid_seeds_are_rejected(self):
        for seed in (99, -1, True, "42", 42.0, None):
            with self.subTest(seed=seed):
                with self.assertRaises(ModelError):
                    build_seed_models(CFG, seed)

    def test_no_checkpoint_is_written(self):
        with mock.patch.object(torch, "save", side_effect=AssertionError("a checkpoint must not be written")):
            record = build_seed_models(CFG, 46).record()
        self.assertEqual(set(record), {"seed", "teacher_sha256", "canonical_student_sha256", "student_sha256", "trainable_parameters"})
        self.assertEqual(record["trainable_parameters"], {"A": 269322, "B": 55050, "C": 55050, "D": 55050})
        self.assertEqual(len(set(record["student_sha256"].values())), 1)


class StateTests(unittest.TestCase):
    def setUp(self):
        self.model = build_seed_models(CFG, 42).students["B"]

    def test_state_restoration(self):
        start = state_sha256(self.model)
        saved = get_state(self.model)
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.mul_(0.5).add_(0.25)
        self.assertNotEqual(state_sha256(self.model), start)
        set_state(self.model, saved)
        self.assertEqual(state_sha256(self.model), start)
        for name, tensor in self.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, saved[name]))

    def test_saved_state_has_independent_storage(self):
        saved = get_state(self.model)
        digest = state_sha256(saved)
        for name, tensor in self.model.state_dict().items():
            self.assertNotEqual(tensor.data_ptr(), saved[name].data_ptr())
        with torch.no_grad():
            self.model.layers[0].weight.add_(1.0)
        self.assertEqual(state_sha256(saved), digest, "changing the model must not change the saved state")
        set_state(self.model, saved)
        with torch.no_grad():
            self.model.layers[1].bias.add_(1.0)
        self.assertEqual(state_sha256(saved), digest, "restoring must copy values, not share tensors")

    def test_restoring_into_another_model_copies_values(self):
        other = build_seed_models(CFG, 43).students["B"]
        self.assertNotEqual(state_sha256(other), state_sha256(self.model))
        set_state(other, get_state(self.model))
        self.assertEqual(state_sha256(other), state_sha256(self.model))
        self.assertNotEqual(other.layers[0].weight.data_ptr(), self.model.layers[0].weight.data_ptr())

    def test_invalid_states_are_rejected_without_changing_the_model(self):
        start = state_sha256(self.model)
        good = get_state(self.model)
        missing = {k: v for k, v in good.items() if k != "layers.2.bias"}
        extra = {**good, "layers.3.weight": torch.zeros(1)}
        wrong_shape = {**good, "layers.0.weight": torch.zeros(64, 783)}
        wrong_dtype = {**good, "layers.0.bias": good["layers.0.bias"].double()}
        not_tensor = {**good, "layers.0.bias": [0.0] * 64}
        for label, bad in {"missing": missing, "extra": extra, "shape": wrong_shape, "dtype": wrong_dtype, "type": not_tensor}.items():
            with self.subTest(case=label):
                with self.assertRaises(ModelError):
                    set_state(self.model, bad)
                self.assertEqual(state_sha256(self.model), start, "a rejected state must leave the model unchanged")

    def test_checksum_properties(self):
        start = state_sha256(self.model)
        self.assertEqual(start, state_sha256(self.model))
        self.assertEqual(start, state_sha256(get_state(self.model)))
        self.assertEqual(len(start), 64)
        with torch.no_grad():
            weight = self.model.layers[0].weight
            original = weight[0, 0].item()
            weight[0, 0] = float(np.nextafter(np.float32(original), np.float32(1.0)))
        self.assertNotEqual(state_sha256(self.model), start, "a one-ulp change must change the digest")
        renamed = {("x" + k): v for k, v in get_state(build_seed_models(CFG, 42).students["B"]).items()}
        self.assertNotEqual(state_sha256(renamed), start, "names are part of the digest")
        with self.assertRaises(ModelError):
            state_sha256({"w": torch.zeros(2, dtype=torch.float64)})

    def test_checksum_ignores_memory_layout(self):
        strided = torch.arange(12, dtype=torch.float32).reshape(4, 3).t()
        self.assertFalse(strided.is_contiguous())
        rebuilt = torch.tensor(strided.tolist(), dtype=torch.float32)
        self.assertTrue(rebuilt.is_contiguous())
        self.assertTrue(torch.equal(strided, rebuilt))
        self.assertNotEqual(strided.stride(), rebuilt.stride())
        self.assertEqual(state_sha256({"w": strided}), state_sha256({"w": rebuilt}))
        self.assertNotEqual(state_sha256({"w": strided}), state_sha256({"w": strided.t().contiguous()}), "a different layout of values is a different tensor")


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.built = build_seed_models(CFG, 42)
        self.model = self.built.students["B"]

    def test_hidden_activation_access_does_not_modify_parameters(self):
        start = state_sha256(self.model)
        mode = self.model.training
        for _ in range(5):
            self.model.hidden_activations(batch(64, seed=2))
            self.model.forward_with_hidden(batch(64, seed=3))
        self.assertEqual(state_sha256(self.model), start)
        self.assertEqual(self.model.training, mode)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_hidden_activations_carry_no_graph_and_do_not_alias_parameters(self):
        with torch.enable_grad():
            activations = self.model.hidden_activations(batch(8, seed=4))
            logits, again = self.model.forward_with_hidden(batch(8, seed=4))
        for tensor in (*activations, logits, *again):
            self.assertFalse(tensor.requires_grad)
            self.assertIsNone(tensor.grad_fn)
        parameter_storage = {p.untyped_storage().data_ptr() for p in self.model.parameters()}
        for tensor in activations:
            self.assertNotIn(tensor.untyped_storage().data_ptr(), parameter_storage)
        before = state_sha256(self.model)
        for tensor in activations:
            tensor.zero_()
        self.assertEqual(state_sha256(self.model), before, "editing the returned tensors must not touch the model")

    def test_forward_with_hidden_agrees_with_the_separate_interfaces(self):
        x = batch(20, seed=6)
        logits, hidden = self.model.forward_with_hidden(x)
        torch.testing.assert_close(logits, self.model(x))
        for one, two in zip(hidden, self.model.hidden_activations(x)):
            torch.testing.assert_close(one, two)

    def test_repeated_access_does_not_accumulate_tensors(self):
        keys_before = set(self.model.__dict__)
        buffers_before = len(list(self.model.buffers()))
        references = []
        for round_ in range(20):
            activations = self.model.hidden_activations(batch(32, seed=round_))
            references.append([weakref.ref(t) for t in activations])
            del activations
        gc.collect()
        self.assertEqual(set(self.model.__dict__), keys_before, "the model must not store new attributes")
        self.assertEqual(len(list(self.model.buffers())), buffers_before)
        self.assertEqual(len(self.model._forward_hooks), 0)
        self.assertEqual(len(self.model._forward_pre_hooks), 0)
        alive = sum(1 for group in references for ref in group if ref() is not None)
        self.assertEqual(alive, 0, "returned activations must be freed once the caller drops them")

    def test_parameter_counting_respects_freezing(self):
        teacher = self.built.teacher
        self.assertEqual(count_trainable_parameters(teacher), 269322)
        self.assertEqual(sum(p.numel() for p in teacher.parameters()), 269322)
        freeze(teacher)
        self.assertEqual(count_trainable_parameters(teacher), 0)
        self.assertEqual(sum(p.numel() for p in teacher.parameters()), 269322)

    def test_freezing_a_teacher(self):
        teacher = self.built.teacher
        digest = state_sha256(teacher)
        returned = freeze(teacher)
        self.assertIs(returned, teacher)
        self.assertTrue(is_frozen(teacher))
        self.assertFalse(teacher.training)
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
        self.assertEqual(state_sha256(teacher), digest, "freezing must not change any value")
        self.assertFalse(is_frozen(self.built.students["B"]))
        out = teacher(batch(4))
        self.assertFalse(out.requires_grad)
        self.assertIsNone(out.grad_fn)


if __name__ == "__main__":
    unittest.main()
