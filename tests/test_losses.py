import math
import unittest

import support

support.require_memory_for_torch()

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from cc001.losses import (  # noqa: E402
    LossComponents, LossError, configured_distillation_loss, cross_entropy_loss,
    distillation_loss, infer_teacher_logits, validate_hyperparameters,
)
from cc001.models import build_seed_models, freeze, state_sha256  # noqa: E402

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

CFG = support.make_config()

# Independent reference values, computed with the standard-library math module only,
# from the definitions of softmax, cross-entropy, and KL(teacher || student).
STUDENT = [[2.0, -1.0, 0.5, 0.0], [0.3, 0.3, 0.3, 0.3], [-2.0, 1.5, 0.0, 3.0]]
TEACHER = [[1.0, 2.0, -1.0, 0.0], [0.0, 0.5, 1.0, 1.5], [3.0, -1.0, 0.0, 2.0]]
LABELS = [0, 2, 3]
REF = {
    "ce": 0.658411530339837,
    ("kl", 1.0): 1.589593774847446,
    ("kl", 2.0): 0.458363060358990,
    ("kl", 4.0): 0.118779394281905,
    ("reverse_kl", 2.0): 0.317256549769342,
    ("scaled_kl", 2.0): 1.833452241435960,
    ("scaled_kl", 4.0): 1.900470308510479,
    ("total", 2.0, 0.5): 1.245931885887899,
    ("total", 2.0, 0.0): 0.658411530339837,
    ("total", 2.0, 1.0): 1.833452241435960,
    ("total", 1.0, 0.5): 1.124002652593642,
    ("total", 4.0, 0.5): 1.279440919425158,
}


def tensors(dtype=torch.float32):
    return (torch.tensor(STUDENT, dtype=dtype, requires_grad=True), torch.tensor(TEACHER, dtype=dtype),
            torch.tensor(LABELS, dtype=torch.int64))


def loss(temperature=2.0, alpha=0.5, dtype=torch.float32):
    student, teacher, labels = tensors(dtype)
    return distillation_loss(student, teacher, labels, temperature=temperature, alpha=alpha), student


class NumericalReferenceTests(unittest.TestCase):
    def test_distillation_loss_matches_the_independent_reference(self):
        components, _ = loss(2.0, 0.5, torch.float64)
        self.assertAlmostEqual(float(components.total.detach()), REF[("total", 2.0, 0.5)], places=12)
        single, _ = loss(2.0, 0.5, torch.float32)
        self.assertAlmostEqual(float(single.total.detach()), REF[("total", 2.0, 0.5)], places=5)

    def test_components_match_the_reference(self):
        components, _ = loss(2.0, 0.5, torch.float64)
        self.assertAlmostEqual(float(components.ce), REF["ce"], places=12)
        self.assertAlmostEqual(float(components.kl), REF[("kl", 2.0)], places=12)
        self.assertAlmostEqual(float(components.scaled_kl), REF[("scaled_kl", 2.0)], places=12)
        self.assertAlmostEqual(float(components.weighted_ce), 0.5 * REF["ce"], places=12)
        self.assertAlmostEqual(float(components.weighted_kl), 0.5 * REF[("scaled_kl", 2.0)], places=12)
        self.assertAlmostEqual(float(components.total.detach()), float(components.weighted_ce) + float(components.weighted_kl), places=12)
        self.assertEqual((components.temperature, components.alpha), (2.0, 0.5))

    def test_components_as_floats(self):
        values = loss(2.0, 0.5, torch.float64)[0].as_floats()
        self.assertEqual(set(values), {"total", "ce", "kl", "scaled_kl", "weighted_ce", "weighted_kl", "temperature", "alpha"})
        self.assertTrue(all(isinstance(v, float) for v in values.values()))
        self.assertAlmostEqual(values["total"], REF[("total", 2.0, 0.5)], places=12)

    def test_kl_direction_is_teacher_to_student(self):
        components, _ = loss(2.0, 1.0, torch.float64)
        self.assertAlmostEqual(float(components.kl), REF[("kl", 2.0)], places=12)
        self.assertGreater(abs(float(components.kl) - REF[("reverse_kl", 2.0)]), 0.1, "the reverse direction gives a clearly different number")
        student, teacher, _ = tensors(torch.float64)
        reverse = F.kl_div(F.log_softmax(teacher / 2.0, dim=1), F.softmax(student.detach() / 2.0, dim=1), reduction="batchmean")
        self.assertAlmostEqual(float(reverse), REF[("reverse_kl", 2.0)], places=12)
        self.assertNotAlmostEqual(float(components.kl), float(reverse), places=3)

    def test_temperature_scaling(self):
        for temperature in (1.0, 2.0, 4.0):
            with self.subTest(temperature=temperature):
                components, _ = loss(temperature, 1.0, torch.float64)
                self.assertAlmostEqual(float(components.kl), REF[("kl", temperature)], places=12)
        student, teacher, _ = tensors(torch.float64)
        manual = F.kl_div(F.log_softmax(student.detach() / 2.0, dim=1), F.softmax(teacher / 2.0, dim=1), reduction="batchmean")
        unscaled = F.kl_div(F.log_softmax(student.detach(), dim=1), F.softmax(teacher, dim=1), reduction="batchmean")
        self.assertAlmostEqual(float(loss(2.0, 1.0, torch.float64)[0].kl), float(manual), places=12)
        self.assertNotAlmostEqual(float(manual), float(unscaled), places=3, msg="temperature must change the distributions")

    def test_t_squared_multiplier(self):
        for temperature in (1.0, 2.0, 4.0):
            with self.subTest(temperature=temperature):
                components, _ = loss(temperature, 1.0, torch.float64)
                self.assertAlmostEqual(float(components.scaled_kl), temperature**2 * float(components.kl), places=12)
                self.assertAlmostEqual(float(components.total.detach()), REF[("total", temperature, 1.0)] if ("total", temperature, 1.0) in REF else temperature**2 * REF[("kl", temperature)], places=12)
        self.assertAlmostEqual(float(loss(2.0, 1.0, torch.float64)[0].scaled_kl), 4.0 * REF[("kl", 2.0)], places=12)
        self.assertAlmostEqual(float(loss(4.0, 1.0, torch.float64)[0].scaled_kl), 16.0 * REF[("kl", 4.0)], places=12)

    def test_batchmean_reduction(self):
        components, _ = loss(2.0, 1.0, torch.float64)
        student, teacher, _ = tensors(torch.float64)
        per_example = F.kl_div(F.log_softmax(student.detach() / 2.0, dim=1), F.softmax(teacher / 2.0, dim=1), reduction="none").sum(dim=1)
        self.assertEqual(tuple(per_example.shape), (3,))
        self.assertAlmostEqual(float(components.kl), float(per_example.mean()), places=12, msg="mean over the batch")
        self.assertNotAlmostEqual(float(components.kl), float(per_example.sum()), places=3, msg="not a sum over the batch")
        elementwise = F.kl_div(F.log_softmax(student.detach() / 2.0, dim=1), F.softmax(teacher / 2.0, dim=1), reduction="none")
        self.assertEqual(tuple(elementwise.shape), (3, 4))
        self.assertAlmostEqual(float(elementwise.sum() / 3), float(components.kl), places=12, msg="the sum over classes and examples, divided by the batch size")
        self.assertNotAlmostEqual(float(components.kl), float(elementwise.mean()), places=3, msg="not the element-wise mean, which also divides by the class count")
        doubled_student = torch.cat([student.detach(), student.detach()])
        doubled_teacher = torch.cat([teacher, teacher])
        doubled_labels = torch.tensor(LABELS * 2)
        twice = distillation_loss(doubled_student, doubled_teacher, doubled_labels, temperature=2.0, alpha=1.0)
        self.assertAlmostEqual(float(twice.kl), float(components.kl), places=12, msg="duplicating the batch must not change a mean")

    def test_alpha_zero_recovers_cross_entropy(self):
        components, _ = loss(2.0, 0.0, torch.float64)
        self.assertAlmostEqual(float(components.total.detach()), REF["ce"], places=12)
        self.assertEqual(float(components.weighted_kl), 0.0)
        student, _, labels = tensors(torch.float64)
        self.assertAlmostEqual(float(cross_entropy_loss(student, labels).detach()), float(components.total.detach()), places=12)

    def test_alpha_zero_gradient_equals_cross_entropy_gradient(self):
        components, student = loss(2.0, 0.0, torch.float64)
        components.total.backward()
        reference = tensors(torch.float64)[0]
        F.cross_entropy(reference, tensors()[2]).backward()
        torch.testing.assert_close(student.grad, reference.grad, rtol=1e-12, atol=1e-14)

    def test_alpha_one_recovers_the_scaled_distillation_objective(self):
        components, _ = loss(2.0, 1.0, torch.float64)
        self.assertAlmostEqual(float(components.total.detach()), REF[("total", 2.0, 1.0)], places=12)
        self.assertEqual(float(components.weighted_ce), 0.0)
        self.assertAlmostEqual(float(components.total.detach()), 4.0 * REF[("kl", 2.0)], places=12)

    def test_intermediate_alpha_interpolates_linearly(self):
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            with self.subTest(alpha=alpha):
                expected = (1 - alpha) * REF["ce"] + alpha * REF[("scaled_kl", 2.0)]
                self.assertAlmostEqual(float(loss(2.0, alpha, torch.float64)[0].total.detach()), expected, places=12)

    def test_identical_logits_give_zero_kl(self):
        logits = torch.tensor(STUDENT, dtype=torch.float64, requires_grad=True)
        components = distillation_loss(logits, torch.tensor(STUDENT, dtype=torch.float64), torch.tensor(LABELS), temperature=2.0, alpha=1.0)
        self.assertAlmostEqual(float(components.kl), 0.0, places=12)
        self.assertAlmostEqual(float(components.total.detach()), 0.0, places=12)
        self.assertGreaterEqual(float(components.kl), -1e-15)

    def test_configured_loss_uses_the_frozen_protocol_values(self):
        student, teacher, labels = tensors(torch.float64)
        components = configured_distillation_loss(CFG, student, teacher, labels)
        self.assertEqual((components.temperature, components.alpha), (2.0, 0.5))
        self.assertAlmostEqual(float(components.total.detach()), REF[("total", 2.0, 0.5)], places=12)


class ExtremeAndShapeTests(unittest.TestCase):
    def test_finite_loss_and_gradients_for_extreme_finite_logits(self):
        for scale in (1e2, 1e3, 1e4, 3e4):
            with self.subTest(scale=scale):
                student = (torch.tensor(STUDENT) * scale).requires_grad_(True)
                teacher = torch.tensor(TEACHER) * scale
                components = distillation_loss(student, teacher, torch.tensor(LABELS), temperature=2.0, alpha=0.5)
                self.assertTrue(all(math.isfinite(v) for v in components.as_floats().values()))
                components.total.backward()
                self.assertTrue(bool(torch.isfinite(student.grad).all()))
        student = torch.tensor([[1e4, -1e4, 0.0], [-1e4, 1e4, 0.0]], requires_grad=True)
        teacher = torch.tensor([[-1e4, 1e4, 0.0], [1e4, -1e4, 0.0]])
        components = distillation_loss(student, teacher, torch.tensor([0, 1]), temperature=2.0, alpha=0.5)
        self.assertTrue(math.isfinite(float(components.total.detach())))
        self.assertGreater(float(components.total.detach()), 0.0)

    def test_nonfinite_logits_are_rejected(self):
        teacher, labels = torch.tensor(TEACHER), torch.tensor(LABELS)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                student = torch.tensor(STUDENT)
                student[0, 0] = bad
                with self.assertRaisesRegex(LossError, "NaN or infinite"):
                    distillation_loss(student, teacher, labels, temperature=2.0, alpha=0.5)
                with self.assertRaisesRegex(LossError, "NaN or infinite"):
                    distillation_loss(torch.tensor(STUDENT), student, labels, temperature=2.0, alpha=0.5)
                with self.assertRaises(LossError):
                    cross_entropy_loss(student, labels)

    def test_invalid_shapes_and_types_are_rejected(self):
        student, teacher, labels = torch.tensor(STUDENT), torch.tensor(TEACHER), torch.tensor(LABELS)
        cases = {
            "teacher batch differs": (student, teacher[:2], labels),
            "teacher classes differ": (student, teacher[:, :3], labels),
            "student is one-dimensional": (student[0], teacher, labels),
            "teacher is one-dimensional": (student, teacher[0], labels),
            "three-dimensional student": (student.unsqueeze(0), teacher, labels),
            "single class": (student[:, :1], teacher[:, :1], labels * 0),
            "empty batch": (student[:0], teacher[:0], labels[:0]),
            "integer logits": (student.long(), teacher, labels),
            "student not a tensor": (student.tolist(), teacher, labels),
            "teacher not a tensor": (student, teacher.tolist(), labels),
            "labels too short": (student, teacher, labels[:2]),
            "labels two-dimensional": (student, teacher, labels.unsqueeze(1)),
            "float labels": (student, teacher, labels.float()),
            "int32 labels": (student, teacher, labels.int()),
            "bool labels": (student, teacher, labels.bool()),
            "label out of range": (student, teacher, torch.tensor([0, 2, 4])),
            "negative label": (student, teacher, torch.tensor([0, -1, 3])),
            "labels not a tensor": (student, teacher, [0, 2, 3]),
            "one-hot labels": (student, teacher, F.one_hot(labels, 4)),
        }
        for label, (s, t, y) in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(LossError):
                    distillation_loss(s, t, y, temperature=2.0, alpha=0.5)

    def test_teacher_logits_with_a_graph_are_rejected(self):
        weight = torch.ones(4, requires_grad=True)
        with self.assertRaisesRegex(LossError, "autograd graph"):
            distillation_loss(torch.tensor(STUDENT), torch.tensor(TEACHER) * weight, torch.tensor(LABELS), temperature=2.0, alpha=0.5)

    def test_invalid_temperature_and_alpha_are_rejected(self):
        student, teacher, labels = torch.tensor(STUDENT), torch.tensor(TEACHER), torch.tensor(LABELS)
        for temperature in (0.0, -1.0, -1e-9, float("nan"), float("inf"), float("-inf"), "2.0", None, True, [2.0], torch.tensor(2.0)):
            with self.subTest(temperature=temperature):
                with self.assertRaises(LossError):
                    distillation_loss(student, teacher, labels, temperature=temperature, alpha=0.5)
        for alpha in (-0.001, 1.001, 2.0, -1.0, float("nan"), float("inf"), "0.5", None, False, [0.5]):
            with self.subTest(alpha=alpha):
                with self.assertRaises(LossError):
                    distillation_loss(student, teacher, labels, temperature=2.0, alpha=alpha)
        with self.assertRaises(LossError):
            validate_hyperparameters(0.0, 0.5)
        self.assertEqual(validate_hyperparameters(2, 1), (2.0, 1.0))
        self.assertEqual(validate_hyperparameters(0.5, 0), (0.5, 0.0))

    def test_hyperparameters_have_no_defaults(self):
        student, teacher, labels = torch.tensor(STUDENT), torch.tensor(TEACHER), torch.tensor(LABELS)
        with self.assertRaises(TypeError):
            distillation_loss(student, teacher, labels)
        with self.assertRaises(TypeError):
            distillation_loss(student, teacher, labels, temperature=2.0)
        with self.assertRaises(TypeError):
            distillation_loss(student, teacher, labels, alpha=0.5)

    def test_error_messages_are_descriptive(self):
        student, teacher, labels = torch.tensor(STUDENT), torch.tensor(TEACHER), torch.tensor(LABELS)
        with self.assertRaisesRegex(LossError, r"temperature must be greater than 0, found -1\.0"):
            distillation_loss(student, teacher, labels, temperature=-1.0, alpha=0.5)
        with self.assertRaisesRegex(LossError, r"alpha must be in the closed interval \[0, 1\]"):
            distillation_loss(student, teacher, labels, temperature=2.0, alpha=1.5)
        with self.assertRaisesRegex(LossError, "same shape"):
            distillation_loss(student, teacher[:2], labels, temperature=2.0, alpha=0.5)
        with self.assertRaisesRegex(LossError, "torch.int64"):
            distillation_loss(student, teacher, labels.float(), temperature=2.0, alpha=0.5)
        with self.assertRaisesRegex(LossError, r"lie in \[0, 3\]"):
            distillation_loss(student, teacher, torch.tensor([0, 2, 7]), temperature=2.0, alpha=0.5)


class GradientAndIsolationTests(unittest.TestCase):
    def test_student_gradients_match_the_analytic_expression(self):
        components, student = loss(2.0, 0.5, torch.float64)
        components.total.backward()
        self.assertIsNotNone(student.grad)
        self.assertGreater(float(student.grad.abs().sum()), 0.0)
        probs_s = F.softmax(student.detach() / 2.0, dim=1)
        probs_t = F.softmax(torch.tensor(TEACHER, dtype=torch.float64) / 2.0, dim=1)
        one_hot = F.one_hot(torch.tensor(LABELS), 4).double()
        grad_ce = (F.softmax(student.detach(), dim=1) - one_hot) / 3.0
        grad_kl = (probs_s - probs_t) / (2.0 * 3.0)
        analytic = 0.5 * grad_ce + 0.5 * (2.0**2) * grad_kl
        torch.testing.assert_close(student.grad, analytic, rtol=1e-10, atol=1e-12)

    def test_gradient_scale_is_comparable_across_temperatures(self):
        magnitudes = {}
        for temperature in (1.0, 2.0, 4.0, 8.0):
            components, student = loss(temperature, 1.0, torch.float64)
            components.total.backward()
            magnitudes[temperature] = float(student.grad.abs().mean())
        self.assertLess(max(magnitudes.values()) / min(magnitudes.values()), 4.0, magnitudes)

    def test_no_teacher_gradients_and_the_teacher_is_unchanged(self):
        built = build_seed_models(CFG, 42)
        teacher, student = freeze(built.teacher), built.students["B"]
        before = state_sha256(teacher)
        before_values = {k: v.clone() for k, v in teacher.state_dict().items()}
        generator = torch.Generator().manual_seed(7)
        inputs = torch.rand(16, 784, generator=generator)
        labels = torch.randint(0, 10, (16,), generator=generator)
        teacher_out = infer_teacher_logits(teacher, inputs)
        self.assertFalse(teacher_out.requires_grad)
        self.assertIsNone(teacher_out.grad_fn)
        components = distillation_loss(student(inputs), teacher_out, labels, temperature=2.0, alpha=0.5)
        components.total.backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()), "no gradient may reach the teacher")
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in student.parameters()))
        self.assertTrue(all(float(p.grad.abs().sum()) > 0 for p in student.parameters()), "every student parameter receives a gradient")
        self.assertEqual(state_sha256(teacher), before)
        for name, tensor in teacher.state_dict().items():
            self.assertTrue(torch.equal(tensor, before_values[name]), name)
        self.assertFalse(teacher.training)
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))

    def test_loss_functions_never_update_any_model(self):
        built = build_seed_models(CFG, 43)
        teacher, student = freeze(built.teacher), built.students["B"]
        sibling_before = {k: state_sha256(m) for k, m in built.students.items()}
        inputs = torch.rand(8, 784, generator=torch.Generator().manual_seed(1))
        labels = torch.randint(0, 10, (8,), generator=torch.Generator().manual_seed(2))
        for _ in range(3):
            components = distillation_loss(student(inputs), infer_teacher_logits(teacher, inputs), labels, temperature=2.0, alpha=0.5)
            components.total.backward()
        self.assertEqual({k: state_sha256(m) for k, m in built.students.items()}, sibling_before, "gradients accumulate but values never change")
        cross_entropy_loss(built.students["C"](inputs), labels)
        self.assertEqual(state_sha256(built.students["C"]), sibling_before["C"])

    def test_teacher_inference_builds_no_graph_even_when_grad_is_enabled(self):
        built = build_seed_models(CFG, 44)
        teacher = freeze(built.teacher)
        inputs = torch.rand(4, 784, generator=torch.Generator().manual_seed(3), requires_grad=True)
        with torch.enable_grad():
            out = infer_teacher_logits(teacher, inputs)
        self.assertFalse(out.requires_grad)
        self.assertIsNone(out.grad_fn)

    def test_an_unfrozen_teacher_is_refused(self):
        built = build_seed_models(CFG, 42)
        inputs = torch.rand(2, 784, generator=torch.Generator().manual_seed(4))
        with self.assertRaisesRegex(LossError, "frozen"):
            infer_teacher_logits(built.teacher, inputs)
        for parameter in built.teacher.parameters():
            parameter.requires_grad_(False)
        built.teacher.train()
        with self.assertRaisesRegex(LossError, "evaluation mode"):
            infer_teacher_logits(built.teacher, inputs)
        built.teacher.eval()
        self.assertEqual(tuple(infer_teacher_logits(built.teacher, inputs).shape), (2, 10))

    def test_logged_components_hold_no_autograd_graph(self):
        components, _ = loss(2.0, 0.5, torch.float64)
        self.assertTrue(components.total.requires_grad, "only the total keeps its graph, so it can be back-propagated")
        for name in ("ce", "kl", "scaled_kl", "weighted_ce", "weighted_kl"):
            with self.subTest(component=name):
                tensor = getattr(components, name)
                self.assertFalse(tensor.requires_grad)
                self.assertIsNone(tensor.grad_fn)
        values = components.as_floats()
        self.assertTrue(all(isinstance(v, float) for v in values.values()))
        self.assertIsInstance(components, LossComponents)

    def test_components_stay_valid_after_backward_releases_the_graph(self):
        components, _ = loss(2.0, 0.5, torch.float64)
        expected = components.as_floats()
        components.total.backward()
        self.assertEqual(components.as_floats()["ce"], expected["ce"])
        self.assertEqual(components.as_floats()["kl"], expected["kl"])


class ControlLossTests(unittest.TestCase):
    def test_supervised_control_matches_the_reference(self):
        student, _, labels = tensors(torch.float64)
        self.assertAlmostEqual(float(cross_entropy_loss(student, labels).detach()), REF["ce"], places=12)
        student32, _, labels32 = tensors(torch.float32)
        torch.testing.assert_close(cross_entropy_loss(student32, labels32), F.cross_entropy(student32, labels32))

    def test_control_loss_has_no_teacher_term_or_auxiliary_objective(self):
        student, _, labels = tensors(torch.float64)
        loss_value = cross_entropy_loss(student, labels)
        loss_value.backward()
        expected = (F.softmax(student.detach(), dim=1) - F.one_hot(labels, 4).double()) / 3.0
        torch.testing.assert_close(student.grad, expected, rtol=1e-12, atol=1e-14)
        import inspect
        self.assertEqual(list(inspect.signature(cross_entropy_loss).parameters), ["student_logits", "targets"])

    def test_control_loss_is_a_mean_over_the_batch(self):
        student, _, labels = tensors(torch.float64)
        per_example = F.cross_entropy(student.detach(), labels, reduction="none")
        self.assertAlmostEqual(float(cross_entropy_loss(student, labels).detach()), float(per_example.mean()), places=12)
        self.assertAlmostEqual(float(cross_entropy_loss(student.detach().repeat(2, 1), labels.repeat(2))), float(per_example.mean()), places=12)

    def test_control_loss_validates_its_inputs(self):
        student, _, labels = tensors(torch.float32)
        for s, y in ((student[0], labels), (student, labels[:2]), (student, labels.float()), (student, torch.tensor([0, 2, 9])),
                     (student.long(), labels), (student.tolist(), labels)):
            with self.assertRaises(LossError):
                cross_entropy_loss(s, y)

    def test_model_c_loss_equals_distillation_with_alpha_zero_on_real_models(self):
        built = build_seed_models(CFG, 42)
        student = built.students["C"]
        generator = torch.Generator().manual_seed(9)
        inputs = torch.rand(12, 784, generator=generator)
        labels = torch.randint(0, 10, (12,), generator=generator)
        teacher_out = infer_teacher_logits(freeze(built.teacher), inputs)
        logits = student(inputs)
        torch.testing.assert_close(
            distillation_loss(logits, teacher_out, labels, temperature=2.0, alpha=0.0).total,
            cross_entropy_loss(logits, labels),
        )


if __name__ == "__main__":
    unittest.main()
