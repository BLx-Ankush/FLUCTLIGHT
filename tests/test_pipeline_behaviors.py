"""Pipeline behavior on reduced synthetic data: repeatability, ordering, failures, observers, isolation."""

import dataclasses
import json
import random
import unittest
from unittest import mock

import support

support.require_memory_for_torch()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cc001 import pipeline as pipeline_module  # noqa: E402
from cc001.batches import MinibatchStream, sequence_sha256  # noqa: E402
from cc001.datacontext import DataContext  # noqa: E402
from cc001.failures import (  # noqa: E402
    BatchValidationError, ConfigurationInconsistencyError, DatasetIsolationError, NonFiniteGradientError,
    NonFiniteLossError, ObserverMutationError, PhaseOrderError, PipelineError, ResourceFailure,
    TeacherMutationError, UpdateCountError,
)
from cc001.models import build_seed_models, is_frozen, state_sha256  # noqa: E402
from cc001.pipeline import PipelineObserver, SeedPipeline  # noqa: E402
from cc001.train import PipelineBudget, StepResult  # noqa: E402
from pipeline_support import make_pipeline, reduced_budget, synthetic_data  # noqa: E402

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

CFG = support.make_config()


class NanGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad * float("nan")


class RepeatabilityTests(unittest.TestCase):
    def test_a_reduced_pipeline_is_deterministic(self):
        first, second = make_pipeline(CFG, 42).run(), make_pipeline(CFG, 42).run()
        self.assertEqual(first.digest(), second.digest())
        self.assertEqual(first.checksums, second.checksums)
        self.assertEqual([u.loss for u in first.updates], [u.loss for u in second.updates])
        self.assertEqual([u.grad_norm for u in first.updates], [u.grad_norm for u in second.updates])
        self.assertEqual([(e.correct, e.total) for e in first.evaluations], [(e.correct, e.total) for e in second.evaluations])

    def test_a_different_seed_gives_a_different_result(self):
        self.assertNotEqual(make_pipeline(CFG, 42).run().digest(), make_pipeline(CFG, 43).run().digest())

    def test_digest_ignores_timings_only(self):
        result = make_pipeline(CFG, 42).run()
        before = result.digest()
        result.timings["A"]["source"] += 100.0
        self.assertEqual(result.digest(), before)
        result.updates[0] = dataclasses.replace(result.updates[0], loss=result.updates[0].loss + 1e-3)
        self.assertNotEqual(result.digest(), before)


class RandomStreamIndependenceTests(unittest.TestCase):
    def test_a_full_run_does_not_move_any_global_generator(self):
        torch_state = torch.get_rng_state().clone()
        numpy_state = np.random.get_state()[1].copy()
        python_state = random.getstate()
        make_pipeline(CFG, 42).run()
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        self.assertTrue(np.array_equal(np.random.get_state()[1], numpy_state))
        self.assertEqual(random.getstate(), python_state)

    def test_dataset_permutation_minibatch_and_model_streams_are_unaffected(self):
        data = synthetic_data(CFG, 42)
        split_before = data.split.checksums()
        permutations_before = data.permutations.checksums()
        stream_before = [sequence_sha256(data.stream(p, t), 6) for p, n in (("source", 3), ("adaptation", 5)) for t in range(n)]
        models_before = build_seed_models(CFG, 42).record()
        make_pipeline(CFG, 42).run()
        data_after = synthetic_data(CFG, 42)
        self.assertEqual(data_after.split.checksums(), split_before)
        self.assertEqual(data_after.permutations.checksums(), permutations_before)
        self.assertEqual([sequence_sha256(data_after.stream(p, t), 6) for p, n in (("source", 3), ("adaptation", 5)) for t in range(n)], stream_before)
        self.assertEqual(build_seed_models(CFG, 42).record(), models_before)

    def test_results_do_not_depend_on_which_seeds_ran_before(self):
        alone = make_pipeline(CFG, 42).run().digest()
        make_pipeline(CFG, 44).run()
        make_pipeline(CFG, 43).run()
        self.assertEqual(make_pipeline(CFG, 42).run().digest(), alone)

    def test_evaluation_consumes_no_minibatch_stream_and_training_consumes_exact_counts(self):
        pipeline = make_pipeline(CFG, 42)
        result = pipeline.run()
        self.assertEqual(sum(result.streams_consumed.values()), 136, "one batch per optimizer update, and none for evaluation")


class PhaseOrderTests(unittest.TestCase):
    def test_phases_cannot_run_out_of_order(self):
        pipeline = make_pipeline(CFG, 42)
        for call in (pipeline.train_student_source, pipeline.transition_to_adaptation, pipeline.adapt, pipeline.result):
            with self.assertRaises(PhaseOrderError):
                call()
        self.assertEqual(pipeline.completed_phase, "created")
        pipeline.train_teacher_source()
        self.assertEqual(pipeline.completed_phase, "teacher_source")
        for call in (pipeline.train_teacher_source, pipeline.transition_to_adaptation, pipeline.adapt, pipeline.result):
            with self.assertRaises(PhaseOrderError):
                call()
        pipeline.train_student_source()
        with self.assertRaises(PhaseOrderError):
            pipeline.adapt()
        pipeline.transition_to_adaptation()
        with self.assertRaises(PhaseOrderError):
            pipeline.train_student_source()
        pipeline.adapt()
        self.assertEqual(pipeline.completed_phase, "adaptation")
        self.assertEqual(pipeline.result().seed, 42)

    def test_a_completed_pipeline_is_not_run_again(self):
        pipeline = make_pipeline(CFG, 42)
        pipeline.run()
        with self.assertRaises(PhaseOrderError):
            pipeline.run()

    def test_phase_by_phase_execution_equals_a_single_run(self):
        stepwise = make_pipeline(CFG, 42)
        stepwise.train_teacher_source()
        stepwise.train_student_source()
        stepwise.transition_to_adaptation()
        stepwise.adapt()
        self.assertEqual(stepwise.result().digest(), make_pipeline(CFG, 42).run().digest())


class FailureHandlingTests(unittest.TestCase):
    def assert_failed_cleanly(self, pipeline, error, phase, completed):
        report = pipeline.failure
        self.assertIsNotNone(report)
        self.assertEqual(report["type"], type(error).__name__)
        self.assertEqual(error.context["seed"], 42)
        self.assertEqual(error.context["pipeline_phase"], phase)
        self.assertEqual(pipeline.completed_phase, completed)
        self.assertLess(len(json.dumps(report)), 1500)
        self.assertLess(len(json.dumps(error.context)), 1500)
        updates_before, evaluations_before = len(pipeline.updates), len(pipeline.evaluations)
        with self.assertRaisesRegex(PhaseOrderError, "never restarted"):
            pipeline.run()
        self.assertEqual((len(pipeline.updates), len(pipeline.evaluations)), (updates_before, evaluations_before), "nothing is retried")

    def test_non_finite_logits_stop_the_run_before_any_update(self):
        pipeline = make_pipeline(CFG, 42)
        with torch.no_grad():
            pipeline.runs["A"].model.layers[2].bias[0] = float("nan")
        with self.assertRaises(NonFiniteLossError) as raised:
            pipeline.run()
        error = raised.exception
        self.assertEqual((error.context["model"], error.context["phase"], error.context["task_index"],
                          error.context["task_update"], error.context["total_update"]), ("A", "source", 0, 1, 1))
        self.assertEqual(len(error.context["batch_sha256"]), 16)
        self.assertEqual(pipeline.updates, [])
        self.assert_failed_cleanly(pipeline, error, "teacher_source", "created")

    def test_non_finite_loss_is_reported_with_context(self):
        pipeline = make_pipeline(CFG, 42)
        with mock.patch.object(pipeline_module, "cross_entropy_loss", lambda logits, labels: logits.sum() * float("nan")):
            with self.assertRaises(NonFiniteLossError) as raised:
                pipeline.run()
        self.assertEqual(raised.exception.context["loss"], "nan")
        self.assertEqual(pipeline.updates, [])
        self.assert_failed_cleanly(pipeline, raised.exception, "teacher_source", "created")

    def test_non_finite_gradients_stop_the_run_before_the_optimizer_steps(self):
        pipeline = make_pipeline(CFG, 42)
        digest = state_sha256(pipeline.runs["A"].model)
        with mock.patch.object(pipeline_module, "cross_entropy_loss", lambda logits, labels: NanGradient.apply(logits).mean()):
            with self.assertRaises(NonFiniteGradientError) as raised:
                pipeline.run()
        self.assertEqual(state_sha256(pipeline.runs["A"].model), digest, "no parameter may change after a non-finite gradient")
        self.assertEqual(len(pipeline.runs["A"].optimizer.state), 0)
        self.assert_failed_cleanly(pipeline, raised.exception, "teacher_source", "created")

    def test_a_failure_in_a_later_phase_keeps_earlier_work_and_stops(self):
        pipeline = make_pipeline(CFG, 42)
        pipeline.train_teacher_source()
        kept = len(pipeline.updates)
        self.assertEqual(kept, 12)
        original = pipeline_module.cross_entropy_loss
        calls = {"n": 0}

        def failing(logits, labels):
            calls["n"] += 1
            return logits.sum() * float("nan") if calls["n"] == 3 else original(logits, labels)
        # In the student phase, B uses the distillation loss, so only C calls the patched function.
        with mock.patch.object(pipeline_module, "cross_entropy_loss", failing):
            with self.assertRaises(NonFiniteLossError) as raised:
                pipeline.train_student_source()
        context = raised.exception.context
        self.assertEqual((context["model"], context["phase"], context["task_index"], context["task_update"], context["total_update"]),
                         ("C", "source", 2, 1, 3))
        self.assertEqual(context["pipeline_phase"], "student_source")
        self.assertEqual(pipeline.completed_phase, "teacher_source", "the failed phase is not marked complete")
        self.assertEqual([r.model for r in pipeline.updates[kept:]], ["B"] * 12 + ["C"] * 2, "earlier work is preserved, never discarded")
        with self.assertRaisesRegex(PhaseOrderError, "never restarted"):
            pipeline.train_student_source()

    def test_teacher_mutation_during_distillation_is_detected(self):
        for label, tamper, expected in (
            ("weight change", lambda teacher: teacher.layers[0].weight.data.add_(1e-3), "state changed"),
            ("received gradient", lambda teacher: setattr(teacher.layers[0].weight, "grad", torch.zeros_like(teacher.layers[0].weight)), "received a gradient"),
            ("unfrozen", lambda teacher: teacher.layers[0].weight.requires_grad_(True), "not frozen"),
        ):
            with self.subTest(case=label):
                pipeline = make_pipeline(CFG, 42)
                original = pipeline_module.infer_teacher_logits

                def tampering(teacher, inputs, original=original, tamper=tamper):
                    out = original(teacher, inputs)
                    tamper(teacher)
                    return out
                with mock.patch.object(pipeline_module, "infer_teacher_logits", tampering):
                    with self.assertRaisesRegex(TeacherMutationError, expected) as raised:
                        pipeline.run()
                self.assertEqual(raised.exception.context["model"], "B")
                self.assertEqual(pipeline.completed_phase, "teacher_source")

    def test_dataset_isolation_violation_is_detected(self):
        pipeline = make_pipeline(CFG, 42)
        split = pipeline.data.split
        leaking = np.concatenate([split.train_indices[:100], split.validation_indices[:28]])
        with mock.patch.object(pipeline.data, "stream", lambda phase, task: MinibatchStream(leaking, 128, (1, 2))):
            with self.assertRaises(DatasetIsolationError) as raised:
                pipeline.run()
        self.assertEqual(pipeline.updates, [])
        self.assert_failed_cleanly(pipeline, raised.exception, "teacher_source", "created")

    def test_invalid_batch_shape_is_detected(self):
        pipeline = make_pipeline(CFG, 42)
        with mock.patch.object(pipeline.data, "stream", lambda phase, task: MinibatchStream(pipeline.data.split.train_indices, 64, (1, 2))):
            with self.assertRaisesRegex(BatchValidationError, "128 examples"):
                pipeline.run()
        self.assertEqual(pipeline.updates, [])

    def test_a_skipped_update_is_caught_by_the_update_counters(self):
        pipeline = make_pipeline(CFG, 42)
        original, calls = pipeline._update, {"n": 0}

        def skipping(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] != 3:
                return original(*args, **kwargs)
        with mock.patch.object(pipeline, "_update", skipping):
            with self.assertRaisesRegex(UpdateCountError, "made 3 updates on source task 0, expected 4") as raised:
                pipeline.run()
        self.assert_failed_cleanly(pipeline, raised.exception, "teacher_source", "created")

    def test_an_optimizer_that_does_not_step_is_caught_by_adam_s_own_counter(self):
        pipeline = make_pipeline(CFG, 42)

        def no_step(model, optimizer, inputs, labels, loss_function, context=None):
            optimizer.zero_grad(set_to_none=True)
            loss, extras = loss_function(model(inputs), labels)
            loss.backward()
            return StepResult(loss=float(loss.detach()), grad_norm=1.0, extras=extras)
        with mock.patch.object(pipeline_module, "training_step", no_step):
            with self.assertRaisesRegex(UpdateCountError, "took 0 steps"):
                pipeline.run()

    def test_configuration_inconsistencies_are_rejected_at_construction(self):
        data = synthetic_data(CFG, 42)
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "frozen protocol sizes|protocol sizes"):
            SeedPipeline(CFG, data, PipelineBudget.from_config(CFG), free_memory_fn=lambda: None)
        other = dataclasses.replace(CFG, config_sha256="1" * 64)
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "different configuration"):
            SeedPipeline(other, data, reduced_budget(other), free_memory_fn=lambda: None)
        with self.assertRaisesRegex(ConfigurationInconsistencyError, "task counts"):
            SeedPipeline(CFG, data, dataclasses.replace(reduced_budget(CFG), source_tasks=2), free_memory_fn=lambda: None)

    def test_low_memory_is_a_resource_failure(self):
        with self.assertRaises(ResourceFailure) as raised:
            make_pipeline(CFG, 42, free_memory_fn=lambda: 100 * 2**20)
        self.assertEqual(raised.exception.context["free_mib"], 100)
        self.assertEqual(raised.exception.context["floor_mib"], 1024)

    def test_memory_that_drops_during_a_run_stops_it(self):
        readings = iter([2000 * 2**20, 100 * 2**20, 100 * 2**20])
        pipeline = make_pipeline(CFG, 42, free_memory_fn=lambda: next(readings))
        with self.assertRaises(ResourceFailure) as raised:
            pipeline.run()
        self.assert_failed_cleanly(pipeline, raised.exception, "teacher_source", "created")
        self.assertEqual(pipeline.updates, [])

    def test_unexpected_exceptions_become_pipeline_errors_with_context(self):
        pipeline = make_pipeline(CFG, 42)
        with mock.patch.object(pipeline_module, "evaluate_accuracy", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(PipelineError, "unexpected failure in teacher_source: RuntimeError: boom") as raised:
                pipeline.run()
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)
        self.assertEqual(pipeline.failure["type"], "PipelineError")
        self.assertEqual(pipeline.failure["context"]["seed"], 42)

    def test_failure_context_never_contains_tensors(self):
        pipeline = make_pipeline(CFG, 42)
        with torch.no_grad():
            pipeline.runs["A"].model.layers[0].weight[0, 0] = float("inf")
        with self.assertRaises(PipelineError) as raised:
            pipeline.run()
        for value in raised.exception.context.values():
            self.assertTrue(value is None or isinstance(value, (bool, int, float, str, list)), type(value))


class ObserverTests(unittest.TestCase):
    class Recorder(PipelineObserver):
        def __init__(self):
            self.updates = self.evaluations = 0
            self.boundaries = []
            self.frozen_at = {}
            self.probe_shapes = set()

        def on_update(self, record):
            self.updates += 1

        def on_evaluation(self, record):
            self.evaluations += 1

        def on_boundary(self, record, model, data):
            self.boundaries.append((record.model, record.boundary))
            self.frozen_at[(record.model, record.boundary)] = is_frozen(model)
            self.probe_shapes.add(tuple(data.probe_inputs().shape))

    def test_observers_receive_every_record_and_see_the_model_lifecycle(self):
        recorder = self.Recorder()
        result = make_pipeline(CFG, 42, observers=[recorder]).run()
        self.assertEqual((recorder.updates, recorder.evaluations, len(recorder.boundaries)), (136, 229, 29))
        self.assertEqual((len(result.updates), len(result.evaluations), len(result.boundaries)), (136, 229, 29))
        self.assertEqual(recorder.probe_shapes, {(50, 784)}, "the diagnostic probe is available at every boundary")
        self.assertTrue(recorder.frozen_at[("A", "source_task_2")] is False)
        self.assertTrue(recorder.frozen_at[("A", "pre_adaptation")], "the teacher is still frozen at the pre-adaptation boundary")
        self.assertFalse(recorder.frozen_at[("A", "adaptation_task_1")], "the teacher is unfrozen once adaptation begins")
        self.assertEqual(len([b for b in recorder.boundaries if b[1] == "pre_adaptation"]), 4)

    def test_default_observer_hooks_do_nothing(self):
        observer = PipelineObserver()
        self.assertIsNone(observer.on_update(None))
        self.assertIsNone(observer.on_evaluation(None))
        self.assertIsNone(observer.on_boundary(None, None, None))
        self.assertEqual(make_pipeline(CFG, 42, observers=[observer]).run().digest(), make_pipeline(CFG, 42).run().digest(),
                         "an observer that does nothing cannot change the result")

    def test_an_observer_that_changes_a_model_is_stopped(self):
        class Mutating(PipelineObserver):
            def on_boundary(self, record, model, data):
                with torch.no_grad():
                    next(model.parameters()).add_(1e-3)
        with self.assertRaises(ObserverMutationError) as raised:
            make_pipeline(CFG, 42, observers=[Mutating()]).run()
        self.assertEqual(raised.exception.context["model"], "A")


class IsolationTests(unittest.TestCase):
    def test_the_pipeline_never_fetches_data_or_touches_the_test_split(self):
        from cc001 import mnist
        guards = [
            mock.patch("urllib.request.urlopen", side_effect=AssertionError("the pipeline must not use the network")),
            mock.patch.object(mnist, "ensure_file", side_effect=AssertionError("no download")),
            mock.patch.object(mnist, "ensure_training_files", side_effect=AssertionError("no download")),
            mock.patch.object(mnist, "verify_training_files", side_effect=AssertionError("no file access")),
            mock.patch.object(mnist, "load_training_data", side_effect=AssertionError("no loading")),
            mock.patch.object(mnist, "load_test_split", side_effect=AssertionError("the test split must not be touched")),
        ]
        for guard in guards:
            guard.start()
        try:
            result = make_pipeline(CFG, 42).run()
        finally:
            for guard in reversed(guards):
                guard.stop()
        self.assertEqual(len(result.updates), 136)

    def test_every_training_batch_comes_from_the_training_subset_only(self):
        seen = []
        original = DataContext.train_batch

        def spy(self, indices, task_index):
            seen.append(np.asarray(indices).copy())
            return original(self, indices, task_index)
        with mock.patch.object(DataContext, "train_batch", spy):
            pipeline = make_pipeline(CFG, 42)
            pipeline.run()
        split, probe = pipeline.data.split, pipeline.data.probe
        self.assertEqual(len(seen), 136)
        used = np.unique(np.concatenate(seen))
        self.assertTrue(np.isin(used, split.train_indices).all())
        self.assertEqual(np.intersect1d(used, split.validation_indices).size, 0)
        self.assertEqual(np.intersect1d(used, probe.dataset_indices).size, 0)
        self.assertTrue(all(batch.shape == (128,) for batch in seen))

    def test_evaluation_only_ever_reads_validation_data(self):
        chunks = []
        original = DataContext.validation_chunks

        def spy(self, task_index, chunk_size=500):
            for inputs, labels in original(self, task_index, chunk_size):
                chunks.append(labels.shape[0])
                yield inputs, labels
        with mock.patch.object(DataContext, "validation_chunks", spy):
            make_pipeline(CFG, 42).run()
        self.assertEqual(len(chunks), 229)
        self.assertEqual(set(chunks), {100})

    def test_no_teacher_guidance_outside_model_b_source_training(self):
        calls = []
        original = pipeline_module.infer_teacher_logits

        def spy(teacher, inputs):
            calls.append(1)
            return original(teacher, inputs)
        with mock.patch.object(pipeline_module, "infer_teacher_logits", spy):
            result = make_pipeline(CFG, 42).run()
        self.assertEqual(len(calls), 12, "only model B's 12 source updates use the teacher")
        self.assertEqual([r.model for r in result.updates if r.kl is not None], ["B"] * 12)

    def test_source_optimizers_are_released_before_adaptation(self):
        pipeline = make_pipeline(CFG, 42)
        pipeline.run()
        self.assertEqual(len(pipeline._discarded_optimizers), 3)
        self.assertTrue(all(ref() is None for ref in pipeline._discarded_optimizers))


class TeacherLifecycleTests(unittest.TestCase):
    def test_teacher_is_frozen_with_a_recorded_checksum_before_students_train(self):
        pipeline = make_pipeline(CFG, 42)
        pipeline.train_teacher_source()
        teacher = pipeline.runs["A"].model
        self.assertTrue(is_frozen(teacher))
        self.assertFalse(teacher.training)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertEqual(pipeline.checksums["teacher_frozen"], state_sha256(teacher))
        self.assertIsNone(pipeline.runs["A"].optimizer)
        for key in "BCD":
            self.assertEqual(state_sha256(pipeline.runs[key].model), pipeline.canonical_student_sha256)
        pipeline.train_student_source()
        self.assertEqual(state_sha256(teacher), pipeline.checksums["teacher_frozen"])
        self.assertEqual(state_sha256(pipeline.runs["D"].model), pipeline.canonical_student_sha256)
        self.assertEqual((pipeline.runs["D"].total_updates, pipeline.runs["D"].optimizer), (0, None))


if __name__ == "__main__":
    unittest.main()
