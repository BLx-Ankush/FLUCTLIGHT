import json
import unittest
from unittest import mock

import numpy as np

import support
import run_suite
from cc001.failures import (
    BatchValidationError, NonFiniteLossError, PipelineError, ResourceFailure, failure_report, sanitize_context,
)
from cc001.records import (
    BoundaryRecord, EvaluationRecord, LedgerError, TrainingLedger, UpdateRecord,
)


class LedgerTests(unittest.TestCase):
    def test_sequential_teacher_ledger(self):
        ledger = TrainingLedger("A", "sequential")
        for task in range(3):
            ledger.begin(task, "source")
            self.assertFalse(ledger.has_trained(task), "a task in progress is not trained")
            ledger.add_updates(task, 4)
            ledger.complete(task, f"source_task_{task}")
        self.assertEqual(ledger.trained_tasks(), (0, 1, 2))
        self.assertEqual([ledger.first_boundary(t) for t in range(3)], ["source_task_0", "source_task_1", "source_task_2"])
        self.assertEqual(ledger.updates_on(1), 4)

    def test_round_robin_students_complete_all_source_tasks_at_one_boundary(self):
        ledger = TrainingLedger("B", "round_robin")
        for task in range(3):
            ledger.begin(task, "source")
        for update in range(12):
            ledger.add_updates(update % 3)
        self.assertEqual(ledger.trained_tasks(), (), "nothing counts as trained until the boundary")
        self.assertEqual(ledger.in_progress(), (0, 1, 2))
        for task in range(3):
            ledger.complete(task, "source_end")
        self.assertEqual({ledger.first_boundary(t) for t in range(3)}, {"source_end"})
        self.assertEqual(ledger.in_progress(), ())

    def test_fresh_student_can_never_have_source_tasks(self):
        ledger = TrainingLedger("D", "none")
        with self.assertRaisesRegex(LedgerError, "no source training"):
            ledger.begin(0, "source")
        self.assertEqual(ledger.trained_tasks(), ())
        for task in (3, 4):
            self.assertFalse(ledger.has_trained(task))
        ledger.begin(3, "adaptation")
        ledger.add_updates(3)
        ledger.complete(3, "adaptation_task_1")
        self.assertEqual(ledger.trained_tasks(), (3,))
        for source_task in (0, 1, 2):
            self.assertFalse(ledger.has_trained(source_task), "an untrained source task must never become eligible")
            self.assertIsNone(ledger.first_boundary(source_task))

    def test_invalid_operations_are_rejected(self):
        ledger = TrainingLedger("A", "sequential")
        with self.assertRaises(LedgerError):
            TrainingLedger("A", "parallel")
        with self.assertRaises(LedgerError):
            ledger.begin(0, "warmup")
        with self.assertRaises(LedgerError):
            ledger.add_updates(0)
        with self.assertRaises(LedgerError):
            ledger.complete(0, "x")
        ledger.begin(0, "source")
        with self.assertRaises(LedgerError):
            ledger.begin(0, "source")
        with self.assertRaisesRegex(LedgerError, "without any update"):
            ledger.complete(0, "x")
        ledger.add_updates(0)
        ledger.complete(0, "x")
        with self.assertRaisesRegex(LedgerError, "already completed"):
            ledger.complete(0, "y")
        with self.assertRaisesRegex(LedgerError, "already completed"):
            ledger.add_updates(0)

    def test_ledger_is_json_ready(self):
        ledger = TrainingLedger("C", "round_robin")
        ledger.begin(0, "source")
        ledger.add_updates(0, 2)
        ledger.complete(0, "source_end")
        restored = json.loads(json.dumps(ledger.to_dict()))
        self.assertEqual(restored["trained_tasks"], [0])
        self.assertEqual(restored["tasks"][0], {"task_index": 0, "phase": "source", "first_boundary": "source_end", "updates": 2, "completed": True})


class RecordTests(unittest.TestCase):
    def test_records_are_json_ready_and_carry_identity_and_counts(self):
        update = UpdateRecord(event=1, seed=42, model="B", phase="source", task_index=2, task_update=3, total_update=9,
                              loss=0.5, grad_norm=1.25, batch_sha256="ab" * 8, ce=0.4, kl=0.1, scaled_kl=0.4)
        evaluation = EvaluationRecord(event=2, seed=42, model="B", phase="adaptation", kind="curve_point", boundary=None,
                                      task_index=3, correct=70, total=100, accuracy=0.7, training_task_index=3,
                                      task_update=0, total_update=12, trained_before=False)
        boundary = BoundaryRecord(event=3, seed=42, model="D", phase="adaptation", boundary="adaptation_task_1",
                                  kind="adaptation_task_end", after_task=3, total_update=5, state_sha256="0" * 64,
                                  tasks_evaluated=(3,), trained_tasks=(3,), source_style="none", optimizer_generation=1, optimizer_steps=5)
        for record in (update, evaluation, boundary):
            self.assertEqual(json.loads(json.dumps(record.to_dict())), json.loads(json.dumps(record.to_dict())))
        self.assertEqual(update.to_dict()["task_update"], 3)
        self.assertEqual(update.to_dict()["total_update"], 9)
        self.assertEqual(boundary.to_dict()["tasks_evaluated"], [3])
        self.assertEqual(evaluation.to_dict()["correct"] / evaluation.to_dict()["total"], evaluation.accuracy)
        with self.assertRaises(Exception):
            update.loss = 1.0


class FailureTests(unittest.TestCase):
    def test_context_never_holds_arrays_or_tensors(self):
        context = {"seed": 42, "loss": float("nan"), "big": np.zeros((1000, 1000)), "shape": (2, 3), "name": "x" * 1000,
                   "obj": object(), "none": None, "ok": True}
        cleaned = sanitize_context(context)
        self.assertEqual(cleaned["seed"], 42)
        self.assertEqual(cleaned["loss"], "nan")
        self.assertTrue(cleaned["big"].startswith("<array shape=(1000, 1000)"))
        self.assertEqual(cleaned["shape"], [2, 3])
        self.assertLessEqual(len(cleaned["name"]), 303)
        self.assertEqual(cleaned["obj"], "<object>")
        self.assertLess(len(json.dumps(cleaned)), 1000)

    def test_errors_carry_a_small_json_report(self):
        error = NonFiniteLossError("non-finite loss", {"seed": 42, "model": "B", "loss": float("inf"), "tensor": np.ones(100000)})
        report = failure_report(error)
        self.assertEqual(report["type"], "NonFiniteLossError")
        self.assertEqual(report["context"]["loss"], "inf")
        self.assertLess(len(json.dumps(report)), 1000)
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_with_context_adds_only_missing_values(self):
        error = ResourceFailure("low memory", {"seed": 42})
        error.with_context(seed=99, model="A")
        self.assertEqual(error.context["seed"], 42)
        self.assertEqual(error.context["model"], "A")

    def test_failure_types_share_one_base(self):
        for cls in (BatchValidationError, NonFiniteLossError, ResourceFailure):
            self.assertTrue(issubclass(cls, PipelineError))


class MemorySkipSemanticsTests(unittest.TestCase):
    def test_low_memory_skips_with_a_recognizable_reason(self):
        with mock.patch.object(support, "free_physical_memory_bytes", return_value=512 * 2**20):
            with self.assertRaises(unittest.SkipTest) as context:
                support.require_memory_for_torch()
        self.assertTrue(support.is_memory_skip(str(context.exception)))
        self.assertIn("512 MiB", str(context.exception))

    def test_enough_memory_or_unknown_memory_does_not_skip(self):
        for value in (1024 * 2**20, 4000 * 2**20, None):
            with self.subTest(free=value):
                with mock.patch.object(support, "free_physical_memory_bytes", return_value=value):
                    support.require_memory_for_torch()

    def test_other_skips_are_not_memory_skips(self):
        self.assertFalse(support.is_memory_skip("this platform has no drive letters"))
        self.assertTrue(support.is_memory_skip("INSUFFICIENT_MEMORY: only 700 MiB"))

    def test_a_memory_skip_is_reported_separately_and_is_never_a_pass(self):
        result = mock.Mock()
        result.testsRun, result.failures, result.errors = 10, [], []
        result.skip_records = [("t.a", "INSUFFICIENT_MEMORY: only 700 MiB"), ("t.b", "no drive letters")]
        summary = run_suite.summarize(result)
        self.assertEqual((summary["passed"], summary["skipped_memory"], summary["skipped_other"]), (8, 1, 1))
        self.assertEqual(run_suite.exit_code(summary), 3, "a memory skip means validation is incomplete")

    def test_exit_codes(self):
        base = {"failed": 0, "errors": 0, "skipped_memory": 0}
        self.assertEqual(run_suite.exit_code(base), 0)
        self.assertEqual(run_suite.exit_code({**base, "failed": 1}), 1)
        self.assertEqual(run_suite.exit_code({**base, "errors": 1, "skipped_memory": 2}), 1)
        self.assertEqual(run_suite.exit_code({**base, "skipped_memory": 1}), 3)


if __name__ == "__main__":
    unittest.main()
