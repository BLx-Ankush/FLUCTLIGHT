"""Assertions about one complete reduced synthetic run of the Stage 4 pipeline.

The frozen configuration is used unchanged. Only the update budget is reduced, through an explicit
non-protocol budget object: 4 source updates per task, 5 adaptation updates per task, and curve
points at 0, 1, 3, 5. Expected counts are therefore 37 for A, B, and C and 25 for D, 136 in total.
"""

import json
import unittest

import support

support.require_memory_for_torch()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cc001.models import is_frozen  # noqa: E402
from cc001.train import batch_digest  # noqa: E402
from pipeline_support import ADAPTATION_UPDATES, CURVE, SOURCE_UPDATES, make_pipeline, synthetic_data  # noqa: E402

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

CFG = support.make_config()
SEED = 42
TASKS = 8
SOURCE_TOTAL = 3 * SOURCE_UPDATES
ADAPTATION_TOTAL = 5 * ADAPTATION_UPDATES


def by(records, **conditions):
    return [r for r in records if all(getattr(r, key) == value for key, value in conditions.items())]


class FullRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = make_pipeline(CFG, SEED)
        cls.result = cls.pipeline.run()
        cls.updates, cls.evaluations, cls.boundaries = cls.result.updates, cls.result.evaluations, cls.result.boundaries

    def digests_of(self, model, phase, task):
        return [r.batch_sha256 for r in by(self.updates, model=model, phase=phase, task_index=task)]

    def stream_digests(self, phase, local_task, count):
        stream = synthetic_data(CFG, SEED).stream(phase, local_task)
        return [batch_digest(stream.next_batch()) for _ in range(count)]

    # ---- 8. exact update counts

    def test_exact_update_counts_for_every_model(self):
        counts = self.result.update_counts
        self.assertEqual({k: v["total"] for k, v in counts.items()}, {"A": 37, "B": 37, "C": 37, "D": 25})
        for key in "ABC":
            self.assertEqual((counts[key]["source"], counts[key]["adaptation"]), (SOURCE_TOTAL, ADAPTATION_TOTAL))
        self.assertEqual((counts["D"]["source"], counts["D"]["adaptation"]), (0, ADAPTATION_TOTAL))
        self.assertEqual(sum(v["total"] for v in counts.values()), 136)
        self.assertEqual(len(self.updates), 136)
        for key, want in {"A": 37, "B": 37, "C": 37, "D": 25}.items():
            records = by(self.updates, model=key)
            self.assertEqual(len(records), want)
            self.assertEqual([r.total_update for r in records], list(range(1, want + 1)), "total counter runs 1..n without gaps")

    def test_optimizer_step_counters_agree_with_the_update_counters(self):
        steps = self.result.optimizer_steps
        for key in "ABC":
            self.assertEqual(steps[key], {"source": SOURCE_TOTAL, "adaptation": ADAPTATION_TOTAL})
        self.assertEqual(steps["D"], {"source": 0, "adaptation": ADAPTATION_TOTAL})

    def test_task_local_counters(self):
        for key in "ABCD":
            for phase, tasks, per_task in (("source", range(3), SOURCE_UPDATES), ("adaptation", range(3, 8), ADAPTATION_UPDATES)):
                for task in tasks:
                    records = by(self.updates, model=key, phase=phase, task_index=task)
                    if key == "D" and phase == "source":
                        self.assertEqual(records, [])
                    else:
                        self.assertEqual([r.task_update for r in records], list(range(1, per_task + 1)), (key, phase, task))

    def test_streams_were_consumed_exactly(self):
        consumed = self.result.streams_consumed
        for key in "ABC":
            for task in range(3):
                self.assertEqual(consumed[f"{key}:source:{task}"], SOURCE_UPDATES)
        for key in "ABCD":
            for task in range(3, 8):
                self.assertEqual(consumed[f"{key}:adaptation:{task}"], ADAPTATION_UPDATES)
        self.assertFalse(any(k.startswith("D:source") for k in consumed))

    # ---- 4, 5. training order

    def test_teacher_trains_sequentially_on_source_tasks_in_order(self):
        records = by(self.updates, model="A", phase="source")
        self.assertEqual([r.task_index for r in records], [0] * 4 + [1] * 4 + [2] * 4)
        self.assertEqual([r.total_update for r in records], list(range(1, 13)))
        self.assertTrue(all(r.ce is None and r.kl is None for r in records), "the teacher uses plain cross-entropy")

    def test_students_use_balanced_round_robin_source_order(self):
        for key in "BC":
            records = by(self.updates, model=key, phase="source")
            self.assertEqual([r.task_index for r in records], [0, 1, 2] * 4)
            self.assertEqual([r.task_update for r in records], [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
            self.assertEqual([r.total_update for r in records], list(range(1, 13)))

    # ---- 6, 7. matched minibatches

    def test_students_receive_identical_source_minibatches(self):
        for task in range(3):
            expected = self.stream_digests("source", task, SOURCE_UPDATES)
            self.assertEqual(self.digests_of("B", "source", task), expected)
            self.assertEqual(self.digests_of("C", "source", task), expected)
            self.assertEqual(self.digests_of("A", "source", task), expected, "the teacher uses the same per-task sequences")
        self.assertEqual([r.batch_sha256 for r in by(self.updates, model="B", phase="source")],
                         [r.batch_sha256 for r in by(self.updates, model="C", phase="source")])

    def test_all_models_receive_identical_adaptation_minibatches(self):
        for index in range(5):
            task = 3 + index
            expected = self.stream_digests("adaptation", index, ADAPTATION_UPDATES)
            for key in "ABCD":
                self.assertEqual(self.digests_of(key, "adaptation", task), expected, (key, task))

    def test_distinct_tasks_use_distinct_batches(self):
        first = {self.digests_of("B", "source", t)[0] for t in range(3)}
        self.assertEqual(len(first), 3)

    # ---- losses

    def test_only_model_b_uses_the_distillation_objective_in_source_training(self):
        for r in by(self.updates, model="B", phase="source"):
            self.assertIsNotNone(r.ce)
            self.assertIsNotNone(r.kl)
            self.assertAlmostEqual(r.loss, 0.5 * r.ce + 0.5 * r.scaled_kl, places=5)
            self.assertAlmostEqual(r.scaled_kl, 4.0 * r.kl, places=5)
        for key in "AC":
            self.assertTrue(all(r.ce is None and r.kl is None for r in by(self.updates, model=key)))
        for key in "ABCD":
            self.assertTrue(all(r.ce is None and r.kl is None for r in by(self.updates, model=key, phase="adaptation")),
                            "adaptation uses cross-entropy only, with no teacher guidance")

    def test_controlled_difference_starts_from_identical_models_and_batches(self):
        first_b, first_c = by(self.updates, model="B", phase="source")[0], by(self.updates, model="C", phase="source")[0]
        self.assertEqual(first_b.batch_sha256, first_c.batch_sha256)
        self.assertEqual(first_b.ce, first_c.loss, "the cross-entropy part of B's first loss equals C's first loss exactly")
        self.assertNotEqual(first_b.loss, first_c.loss)

    def test_losses_and_gradient_norms_are_finite_and_recorded_before_the_step(self):
        for r in self.updates:
            self.assertTrue(np.isfinite(r.loss) and np.isfinite(r.grad_norm))
            self.assertGreater(r.grad_norm, 0.0)
            self.assertGreater(r.loss, 0.0)
            self.assertEqual(len(r.batch_sha256), 16)

    # ---- 9, 10, 11. model lifecycle

    def test_frozen_teacher_state_is_preserved_through_student_training(self):
        checks = self.result.checksums
        self.assertEqual(checks["teacher_frozen"], checks["teacher_after_student_training"])
        self.assertEqual(checks["teacher_frozen"], checks["pre_adaptation"]["A"])
        source_a = by(self.updates, model="A", phase="source")
        student_updates = [r for r in self.updates if r.model in ("B", "C") and r.phase == "source"]
        self.assertLess(source_a[-1].event, student_updates[0].event, "the teacher finishes before any student trains")
        last_teacher_boundary = by(self.boundaries, model="A", boundary="source_task_2")[0]
        self.assertEqual(last_teacher_boundary.state_sha256, checks["teacher_frozen"])
        self.assertNotEqual(checks["teacher_frozen"], checks["initial"]["A"])

    def test_fresh_student_is_untouched_before_adaptation(self):
        checks = self.result.checksums
        self.assertEqual(checks["initial"]["D"], checks["canonical_student"])
        self.assertEqual(checks["pre_adaptation"]["D"], checks["canonical_student"])
        self.assertEqual(by(self.updates, model="D", phase="source"), [])
        pre = by(self.boundaries, model="D", boundary="pre_adaptation")[0]
        self.assertEqual(pre.state_sha256, checks["canonical_student"])
        self.assertEqual((pre.total_update, pre.trained_tasks, pre.optimizer_steps), (0, (), None))
        for key in "BC":
            self.assertEqual(checks["initial"][key], checks["canonical_student"], "B and C also begin from the canonical state")
            self.assertNotEqual(checks["pre_adaptation"][key], checks["canonical_student"])

    def test_teacher_is_unfrozen_for_its_own_adaptation(self):
        teacher = self.pipeline.runs["A"].model
        self.assertFalse(is_frozen(teacher))
        self.assertTrue(teacher.training)
        self.assertTrue(all(p.requires_grad for p in teacher.parameters()))
        records = by(self.updates, model="A", phase="adaptation")
        self.assertEqual(len(records), ADAPTATION_TOTAL)
        self.assertNotEqual(self.result.checksums["final"]["A"], self.result.checksums["pre_adaptation"]["A"])

    # ---- 12, 13, 14. optimizer lifecycle

    def test_optimizer_is_reset_at_the_adaptation_transition(self):
        for key in "ABC":
            source = by(self.boundaries, model=key, phase="source")
            adaptation = by(self.boundaries, model=key, phase="adaptation")
            self.assertTrue(all(b.optimizer_generation == 1 for b in source), key)
            self.assertTrue(all(b.optimizer_generation == 2 for b in adaptation), key)
            self.assertEqual(adaptation[0].optimizer_steps, ADAPTATION_UPDATES, "a surviving source state would show 17, not 5")
            self.assertNotEqual(adaptation[0].optimizer_steps, SOURCE_TOTAL + ADAPTATION_UPDATES)
        d = by(self.boundaries, model="D", phase="adaptation")
        self.assertTrue(all(b.optimizer_generation == 1 for b in d))
        self.assertEqual(d[0].optimizer_steps, ADAPTATION_UPDATES)
        self.assertEqual(self.result.optimizer_steps["A"], {"source": 12, "adaptation": 25})

    def test_model_parameters_survive_the_optimizer_reset(self):
        checks = self.result.checksums
        self.assertEqual(checks["post_transition"], checks["pre_adaptation"])
        for key in "ABCD":
            self.assertEqual(by(self.boundaries, model=key, boundary="pre_adaptation")[0].state_sha256, checks["pre_adaptation"][key])
        first_adaptation_boundary = by(self.boundaries, model="B", boundary="adaptation_task_1")[0]
        self.assertNotEqual(first_adaptation_boundary.state_sha256, checks["pre_adaptation"]["B"])

    def test_optimizer_state_persists_across_adaptation_tasks(self):
        for key in "ABCD":
            boundaries = by(self.boundaries, model=key, phase="adaptation")
            self.assertEqual([b.optimizer_steps for b in boundaries], [5, 10, 15, 20, 25], key)
            self.assertEqual(len({b.optimizer_generation for b in boundaries}), 1, "one optimizer serves all five tasks")
            self.assertEqual([b.total_update for b in boundaries], [b.optimizer_steps + (0 if key == "D" else 12) for b in boundaries])

    # ---- 15, 16. evaluation schedule

    def test_adaptation_curve_schedule(self):
        for key in "ABCD":
            for task in range(3, 8):
                points = by(self.evaluations, model=key, phase="adaptation", kind="curve_point", task_index=task)
                self.assertEqual([p.task_update for p in points], list(CURVE), (key, task))
                self.assertTrue(all(p.training_task_index == task and p.boundary is None for p in points))
        self.assertEqual(len(by(self.evaluations, kind="curve_point")), 4 * 5 * len(CURVE))

    def test_update_zero_is_evaluated_before_the_first_update_of_each_task(self):
        for key in "ABCD":
            base = 0 if key == "D" else SOURCE_TOTAL
            for index in range(5):
                task = 3 + index
                task_base = base + index * ADAPTATION_UPDATES
                updates = by(self.updates, model=key, phase="adaptation", task_index=task)
                points = by(self.evaluations, model=key, kind="curve_point", task_index=task)
                zero = points[0]
                self.assertEqual(zero.task_update, 0)
                self.assertLess(zero.event, updates[0].event, (key, task))
                self.assertEqual(zero.total_update, task_base, "no update of this task had been made")
                for point in points:
                    made = sum(1 for u in updates if u.event < point.event)
                    self.assertEqual(made, point.task_update, (key, task, point.task_update))
                    self.assertEqual(point.total_update, task_base + point.task_update)

    def test_accuracy_records_carry_counts_and_denominators(self):
        for r in self.evaluations:
            self.assertEqual(r.total, 100)
            self.assertTrue(0 <= r.correct <= r.total)
            self.assertEqual(r.accuracy, r.correct / r.total)
            self.assertEqual(r.seed, SEED)
            self.assertIn(r.model, "ABCD")

    # ---- 19. trained-task eligibility

    def test_boundary_evaluation_tasks_follow_the_ledger(self):
        for k in range(3):
            self.assertEqual(by(self.boundaries, model="A", boundary=f"source_task_{k}")[0].tasks_evaluated, tuple(range(k + 1)))
        for key in "BC":
            source = by(self.boundaries, model=key, phase="source")
            self.assertEqual([b.boundary for b in source], ["source_end"], "round-robin students have exactly one source boundary")
            self.assertEqual(source[0].tasks_evaluated, (0, 1, 2))
            self.assertEqual(source[0].kind, "source_end")
            self.assertIsNone(source[0].after_task)
        for key in "ABCD":
            pre = by(self.boundaries, model=key, boundary="pre_adaptation")
            self.assertEqual(len(pre), 1)
            self.assertEqual(pre[0].tasks_evaluated, tuple(range(8)))
        for key in "ABC":
            for k in range(5):
                boundary = by(self.boundaries, model=key, boundary=f"adaptation_task_{k + 1}")[0]
                self.assertEqual(boundary.tasks_evaluated, tuple(range(3 + k + 1)), (key, k))
                self.assertEqual(boundary.trained_tasks, boundary.tasks_evaluated)
        for k in range(5):
            boundary = by(self.boundaries, model="D", boundary=f"adaptation_task_{k + 1}")[0]
            self.assertEqual(boundary.tasks_evaluated, tuple(range(3, 3 + k + 1)), "D never trained on a source task")
            self.assertFalse(set(boundary.tasks_evaluated) & {0, 1, 2})

    def test_ledgers_record_which_tasks_each_model_actually_trained_on(self):
        ledgers = self.result.ledgers
        self.assertEqual(ledgers["A"]["source_style"], "sequential")
        self.assertEqual({k: ledgers[k]["source_style"] for k in "BCD"}, {"B": "round_robin", "C": "round_robin", "D": "none"})
        for key in "ABC":
            self.assertEqual(ledgers[key]["trained_tasks"], list(range(8)))
        self.assertEqual(ledgers["D"]["trained_tasks"], [3, 4, 5, 6, 7])
        first = {key: {t["task_index"]: t["first_boundary"] for t in ledgers[key]["tasks"]} for key in "ABCD"}
        self.assertEqual([first["A"][t] for t in range(3)], ["source_task_0", "source_task_1", "source_task_2"])
        for key in "BC":
            self.assertEqual([first[key][t] for t in range(3)], ["source_end"] * 3, "no historical per-task boundary is invented")
        self.assertEqual(set(first["D"]), {3, 4, 5, 6, 7})
        for key in "ABCD":
            for task in range(3, 8):
                self.assertEqual(first[key][task], f"adaptation_task_{task - 2}")

    def test_pre_adaptation_flags_show_which_tasks_a_model_has_trained_on(self):
        for key, trained in (("A", {0, 1, 2}), ("B", {0, 1, 2}), ("C", {0, 1, 2}), ("D", set())):
            records = by(self.evaluations, model=key, kind="pre_adaptation")
            self.assertEqual(len(records), 8)
            self.assertEqual({r.task_index for r in records if r.trained_before}, trained, key)

    # ---- 22. phase ordering

    def test_phases_run_in_the_required_order(self):
        events = [(r.event, r) for r in [*self.updates, *self.evaluations, *self.boundaries]]
        self.assertEqual(sorted(e for e, _ in events), list(range(len(events))), "one shared, gap-free event counter")
        first = lambda condition: min(r.event for r in [*self.updates, *self.evaluations, *self.boundaries] if condition(r))
        last = lambda condition: max(r.event for r in [*self.updates, *self.evaluations, *self.boundaries] if condition(r))
        a_source_end = last(lambda r: r.model == "A" and r.phase == "source")
        b_source = (first(lambda r: r.model == "B" and r.phase == "source"), last(lambda r: r.model == "B" and r.phase == "source"))
        c_source = (first(lambda r: r.model == "C" and r.phase == "source"), last(lambda r: r.model == "C" and r.phase == "source"))
        transition = (first(lambda r: r.phase == "transition"), last(lambda r: r.phase == "transition"))
        adaptation_first = first(lambda r: r.phase == "adaptation")
        self.assertLess(a_source_end, b_source[0])
        self.assertLess(b_source[1], c_source[0])
        self.assertLess(c_source[1], transition[0])
        self.assertLess(transition[1], adaptation_first)
        order = [first(lambda r, k=k: r.model == k and r.phase == "adaptation") for k in "ABCD"]
        self.assertEqual(order, sorted(order), "adaptation runs one model at a time, in the order A, B, C, D")
        for k, next_key in zip("ABC", "BCD"):
            self.assertLess(last(lambda r, k=k: r.model == k and r.phase == "adaptation"), first(lambda r, n=next_key: r.model == n and r.phase == "adaptation"))

    # ---- result form

    def test_result_is_json_ready_and_tensor_free(self):
        text = json.dumps(self.result.to_dict(include_timings=True))
        self.assertLess(len(text), 400_000)
        restored = json.loads(text)
        self.assertEqual(len(restored["updates"]), 136)
        self.assertEqual(restored["budget"]["protocol"], False)
        self.assertEqual(restored["seed"], SEED)
        self.assertEqual(restored["optimizer"]["name"], "Adam")
        self.assertEqual(restored["runtime"]["intra_op_threads"], 2)
        self.assertEqual(restored["runtime"]["inter_op_threads"], 1)
        self.assertTrue(restored["runtime"]["deterministic_algorithms"])
        self.assertEqual(set(restored["timings"]), set("ABCD"))
        self.assertTrue(all(v >= 0 for t in restored["timings"].values() for v in t.values()))

    def test_final_checksums_match_the_last_boundaries(self):
        for key in "ABCD":
            self.assertEqual(self.result.checksums["final"][key], by(self.boundaries, model=key, boundary="adaptation_task_5")[0].state_sha256)
            self.assertEqual(len(self.result.checksums["final"][key]), 64)
        self.assertEqual(len(set(self.result.checksums["final"].values())), 4)

    def test_the_result_is_marked_as_a_non_protocol_run(self):
        self.assertFalse(self.result.budget["protocol"])
        self.assertEqual(self.result.budget["source_updates_per_task"], SOURCE_UPDATES)


if __name__ == "__main__":
    unittest.main()
