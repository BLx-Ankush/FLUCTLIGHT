"""A reduced synthetic seed, end to end: pipeline, diagnostics, bundle, stored files, and aggregation.

The frozen configuration is used unchanged. Only the update budget is reduced, through an explicit
non-protocol budget, and the data are random synthetic pixels. Nothing here is a result of the experiment.
Needs PyTorch, so the module is skipped when too little memory is free, and that counts as incomplete validation.
"""

import statistics
import unittest
from pathlib import Path

import support

support.require_memory_for_torch()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cc001.aggregate import aggregate_run  # noqa: E402
from cc001.failures import PipelineError  # noqa: E402
from cc001.metrics import row_value  # noqa: E402
from cc001.pipeline import PipelineObserver  # noqa: E402
from cc001.results import ResultStore, load_seed_directory, parse_json, parse_jsonl, verify_directory  # noqa: E402
from cc001.seedmetrics import compute_seed_metrics  # noqa: E402
from cc001.seedrun import run_seed, run_seed_safely  # noqa: E402
from pipeline_support import ADAPTATION_UPDATES, CURVE, make_pipeline, reduced_budget, synthetic_data  # noqa: E402

try:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

CFG = support.make_config()
ANALYSIS = CFG.analysis
SEED = 42
FREE = lambda: None  # noqa: E731  (no memory probe: the tests control memory themselves)


def rows(metrics, table, **conditions):
    return [r for r in metrics.tables[table] if all(r[k] == v for k, v in conditions.items())]


class SyntheticSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = run_seed(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), free_memory_fn=FREE, command="test")
        cls.metrics = compute_seed_metrics(cls.bundle.metric_input(), ANALYSIS)

    def test_the_bundle_is_complete_and_labeled_synthetic(self):
        self.assertEqual((self.bundle.status, self.bundle.protocol, self.bundle.seed), ("complete", False, SEED))
        self.assertIsNone(self.bundle.failure)
        self.assertFalse(self.bundle.reproducibility["budget"]["protocol"])
        self.assertFalse(self.metrics.protocol)
        self.assertFalse(self.metrics.summary["protocol"])

    def test_record_counts_match_the_reduced_budget(self):
        raw = self.bundle.raw
        self.assertEqual(len(raw["updates"]), 136)
        self.assertEqual(len(raw["evaluations"]), 229)
        self.assertEqual(len(raw["boundaries"]), 29)
        self.assertEqual(len(raw["diagnostics"]), 4 * 6 * 2)
        counts = raw["record"]["update_counts"]
        self.assertEqual({k: v["total"] for k, v in counts.items()}, {"A": 37, "B": 37, "C": 37, "D": 25})

    def test_gradient_norms_are_recorded_for_every_update_and_are_finite(self):
        norms = [u["grad_norm"] for u in self.bundle.raw["updates"]]
        self.assertEqual(len(norms), 136)
        self.assertTrue(all(np.isfinite(n) and n > 0 for n in norms))
        self.assertEqual(sum(1 for r in self.metrics.tables["grad_norm_summary"] if r["statistic"] == "mean" and r["level"] == "task"), 4 * 5 + 3 * 3)

    def test_reproducibility_record_has_identity_and_checksums_but_no_machine_data(self):
        repro = self.bundle.reproducibility
        for key in ("experiment", "protocol_revision", "config_sha256", "budget", "dataset", "model_state_checksums", "trainable_parameters"):
            self.assertIn(key, repro)
        self.assertEqual(repro["protocol_revision"], 2)
        self.assertEqual(repro["trainable_parameters"], {"A": 269322, "B": 55050, "C": 55050, "D": 55050})
        dataset = repro["dataset"]
        self.assertEqual(len(dataset["permutations"]), 8)
        self.assertEqual(sorted(dataset["split"]), sorted(synthetic_data(CFG, SEED).split.checksums()))
        self.assertEqual(sorted(dataset["compressed_source_files_expected_sha256"]), ["train_images", "train_labels"])
        self.assertFalse(dataset["protocol_sizes"])
        self.assertEqual(sorted(repro["model_state_checksums"]), sorted(["initial", "canonical_student", "teacher_frozen",
                                                                         "teacher_after_student_training", "pre_adaptation",
                                                                         "post_transition", "final"]))
        text = str(repro)
        self.assertNotIn("test", " ".join(dataset["compressed_source_files_expected_sha256"]))
        self.assertNotIn("t10k", text)
        runtime = self.bundle.runtime
        for key in ("software", "recorded_at_utc", "wall_clock_seconds", "threads", "training_seconds"):
            self.assertIn(key, runtime)
        self.assertEqual(runtime["software"]["torch"], torch.__version__)
        self.assertEqual(runtime["threads"]["intra_op_threads"], 2)
        for key in ("software", "threads", "recorded_at_utc", "training_seconds"):
            self.assertNotIn(key, repro)

    def test_lauc_matches_an_independent_numpy_trapezoid_reference(self):
        evaluations = self.bundle.raw["evaluations"]
        for model in "ABCD":
            per_task = []
            for k in range(1, 6):
                task = 2 + k
                points = sorted((e["task_update"], e["accuracy"]) for e in evaluations
                                if e["model"] == model and e["kind"] == "curve_point" and e["task_index"] == task)
                self.assertEqual([u for u, _ in points], list(CURVE))
                reference = float(np.trapezoid([a for _, a in points], [u for u, _ in points])) / ADAPTATION_UPDATES
                got = [r for r in rows(self.metrics, "task_metrics", model=model, adaptation_task=k, metric="lauc")][0]
                self.assertAlmostEqual(got["value"], reference, places=12)
                per_task.append(reference)
            model_value = rows(self.metrics, "model_metrics", model=model, metric="lauc")[0]["value"]
            self.assertAlmostEqual(model_value, statistics.fmean(per_task), places=12)
        self.assertTrue(all(CURVE[i + 1] - CURVE[i] > 0 for i in range(len(CURVE) - 1)))
        self.assertNotEqual(len({CURVE[i + 1] - CURVE[i] for i in range(len(CURVE) - 1)}), 1)   # the grid is unequally spaced

    def test_the_curve_starts_at_the_state_after_the_previous_task(self):
        evaluations = self.bundle.raw["evaluations"]
        for model in "ABCD":
            for k in range(2, 6):
                start = [e for e in evaluations if e["model"] == model and e["kind"] == "curve_point"
                         and e["task_index"] == 2 + k and e["task_update"] == 0][0]
                self.assertEqual(start["total_update"], [b for b in self.bundle.raw["boundaries"]
                                                         if b["model"] == model and b["boundary"] == f"adaptation_task_{k - 1}"][0]["total_update"])

    def test_adjusted_lauc_initial_final_and_the_identity(self):
        self.assertLess(abs(self.metrics.summary["adjusted_identity_residual"]), 1e-12)
        for model in "ABCD":
            for k in range(1, 6):
                curve = {e["task_update"]: e["accuracy"] for e in self.bundle.raw["evaluations"]
                         if e["model"] == model and e["kind"] == "curve_point" and e["task_index"] == 2 + k}
                lauc = rows(self.metrics, "task_metrics", model=model, adaptation_task=k, metric="lauc")[0]["value"]
                adjusted = rows(self.metrics, "task_metrics", model=model, adaptation_task=k, metric="adjusted_lauc")[0]["value"]
                self.assertAlmostEqual(adjusted, lauc - curve[0], places=12)
                self.assertEqual(rows(self.metrics, "task_metrics", model=model, adaptation_task=k, metric="initial_accuracy")[0]["value"], curve[0])
                self.assertEqual(rows(self.metrics, "task_metrics", model=model, adaptation_task=k, metric="final_accuracy")[0]["value"], curve[CURVE[-1]])

    def test_boundary_forgetting_and_retention_tables_are_complete(self):
        for model in "ABCD":
            labels = [r["boundary"] for r in rows(self.metrics, "forgetting_groups", model=model, task_group="source")]
            expected = (["source_task_0", "source_task_1"] if model == "A" else []) + ["pre_adaptation"] + [f"adaptation_task_{k}" for k in range(1, 6)]
            self.assertEqual(labels, expected, model)
        self.assertFalse([r for r in rows(self.metrics, "forgetting_tasks", model="D") if r["task_index"] < 3])
        retention = rows(self.metrics, "retention", model="D", adaptation_task=1)[0]
        self.assertEqual(retention["status"], "undefined")
        self.assertEqual(rows(self.metrics, "retention", model="B", adaptation_task=5)[0]["n_previous_tasks"], 7)

    def test_source_comparability_uses_the_reduced_denominator(self):
        row = self.metrics.tables["source_comparability"][0]
        self.assertEqual(row["total"], 300)
        self.assertEqual(row["limit_correct"], 6.0)
        self.assertEqual(row["correct_b"] - row["correct_c"], row["difference_correct"])

    def test_diagnostics_use_one_probe_for_every_model_and_moment(self):
        records = self.bundle.raw["diagnostics"]
        self.assertEqual(len({r["probe_sha256"] for r in records}), 1)
        self.assertEqual(self.metrics.summary["probe_input_sha256"], records[0]["probe_sha256"])
        self.assertEqual(self.bundle.reproducibility["dataset"]["probe_input_sha256"], records[0]["probe_sha256"])
        self.assertEqual({r["probe_examples"] for r in records}, {50})
        self.assertTrue(all(0.0 <= r["dead_fraction"] <= 1.0 and np.isfinite(r["effective_rank"]) for r in records))

    def test_the_run_is_deterministic(self):
        again = run_seed(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), free_memory_fn=FREE)
        self.assertEqual(again.digest(), self.bundle.digest())
        self.assertEqual(again.raw["diagnostics"], self.bundle.raw["diagnostics"])
        other = run_seed(CFG, synthetic_data(CFG, 43), reduced_budget(CFG), free_memory_fn=FREE)
        self.assertNotEqual(other.digest(), self.bundle.digest())

    def test_pipeline_records_are_carried_into_the_bundle_unchanged(self):
        plain = make_pipeline(CFG, SEED).run()
        self.assertEqual([u.loss for u in plain.updates], [u["loss"] for u in self.bundle.raw["updates"]])
        self.assertEqual([e.accuracy for e in plain.evaluations], [e["accuracy"] for e in self.bundle.raw["evaluations"]])
        self.assertEqual(plain.checksums, self.bundle.reproducibility["model_state_checksums"])


class StoredSyntheticRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = support.scratch_dir()
        cls.store = ResultStore(Path(cls.scratch.name), protocol=False, run_id="synthetic-integration")
        cls.store.open_run(config_sha256=CFG.config_sha256, protocol_revision=2, required_seeds=list(CFG.experimental_seeds))
        cls.bundle = run_seed(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), free_memory_fn=FREE)
        cls.path = cls.store.write_seed(cls.bundle, ANALYSIS)

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def test_files_verify_and_say_what_they_are(self):
        manifest = verify_directory(self.path)
        self.assertEqual((manifest["status"], manifest["result_class"], manifest["scientific_evidence"]), ("complete", "synthetic", False))
        self.assertIn("synthetic", self.path.parts)
        self.assertNotIn("protocol", self.path.parts)

    def test_raw_records_round_trip(self):
        for name in ("updates", "evaluations", "boundaries", "diagnostics"):
            self.assertEqual(parse_jsonl((self.path / "raw" / f"{name}.jsonl").read_bytes()), self.bundle.raw[name])

    def test_tables_read_back_equal_a_fresh_computation(self):
        loaded = load_seed_directory(self.path)
        fresh = compute_seed_metrics(self.bundle.metric_input(), ANALYSIS)
        self.assertEqual(loaded.tables, fresh.tables)

    def test_the_stored_digest_is_the_digest_of_the_raw_records(self):
        repro = parse_json((self.path / "metadata" / "reproducibility.json").read_bytes())
        self.assertEqual(repro["scientific_digest"], self.bundle.digest())

    def test_a_single_synthetic_seed_aggregates_as_descriptive(self):
        aggregate = aggregate_run(self.store.run_dir, ANALYSIS, name="aggregate-one")
        primary = parse_json((aggregate / "primary_paired_lauc.json").read_bytes())["result"]
        self.assertEqual(primary["n"], 1)
        self.assertTrue(primary["descriptive_only"])
        self.assertEqual(primary["seeds_with_value"], [SEED])
        self.assertEqual(primary["mean"], row_value(rows_of(self.path, "paired_seed_metrics", metric="lauc", quantity="B_minus_C")))
        self.assertEqual(parse_json((aggregate / "primary_paired_lauc.json").read_bytes())["scientific_evidence"], False)


def rows_of(path, table, **conditions):
    loaded = parse_json((Path(path) / "processed" / f"{table}.json").read_bytes())["rows"]
    found = [r for r in loaded if all(r[k] == v for k, v in conditions.items())]
    assert len(found) == 1
    return found[0]


class FailureBundleTests(unittest.TestCase):
    def test_a_start_failure_returns_a_failed_bundle_with_no_records(self):
        bundle = run_seed_safely(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), free_memory_fn=lambda: 100 * 2**20)
        self.assertEqual(bundle.status, "failed")
        self.assertEqual(bundle.failure["type"], "ResourceFailure")
        self.assertIn("100 MiB", bundle.failure["message"])
        self.assertEqual((bundle.raw["updates"], bundle.raw["evaluations"], bundle.raw["boundaries"]), ([], [], []))
        self.assertFalse(bundle.protocol)

    def test_a_failure_in_a_later_phase_keeps_the_partial_records(self):
        calls = []

        def memory():
            calls.append(1)
            # checks: start, teacher source, student source pass. The fourth, before the transition, fails.
            return 2**30 * 4 if len(calls) < 4 else 100 * 2**20

        bundle = run_seed_safely(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), free_memory_fn=memory)
        self.assertEqual(bundle.status, "failed")
        self.assertEqual(bundle.failure["type"], "ResourceFailure")
        self.assertEqual(len(bundle.raw["updates"]), 12 + 24)         # teacher, then B and C, but not the adaptation
        self.assertTrue(bundle.raw["boundaries"])
        self.assertTrue(all(b["phase"] == "source" for b in bundle.raw["boundaries"]))
        self.assertEqual(bundle.raw["record"]["completed_phase"], "student_source")
        self.assertIn("model_state_checksums_so_far", bundle.reproducibility)
        self.assertEqual(bundle.raw["diagnostics"], [])               # no diagnostic moment was reached

    def test_an_observer_failure_is_reported_as_a_failed_seed_with_a_sanitized_message(self):
        class Breaks(PipelineObserver):
            def on_boundary(self, record, model, data):
                if record.boundary == "adaptation_task_2":
                    raise RuntimeError(r"cannot open Z:\sample\folder\file.bin")

        bundle = run_seed_safely(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), observers=[Breaks()], free_memory_fn=FREE)
        self.assertEqual(bundle.status, "failed")
        self.assertNotIn("sample", str(bundle.failure))
        self.assertTrue(bundle.raw["updates"])
        self.assertTrue(any(r["boundary"] == "adaptation_task_1" for r in bundle.raw["diagnostics"]))

    def test_run_seed_raises_instead(self):
        with self.assertRaises(PipelineError):
            run_seed(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), free_memory_fn=lambda: 100 * 2**20)

    def test_a_failed_bundle_is_stored_with_its_failure_and_aggregated_as_failed(self):
        with support.scratch_dir() as folder:
            store = ResultStore(Path(folder), protocol=False, run_id="synthetic-failure")
            store.open_run(config_sha256=CFG.config_sha256, protocol_revision=2, required_seeds=list(CFG.experimental_seeds))
            bundle = run_seed_safely(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), free_memory_fn=lambda: 100 * 2**20)
            path = store.write_seed(bundle, ANALYSIS)
            self.assertEqual(verify_directory(path)["status"], "failed")
            self.assertEqual(store.seed_state(SEED), "failed")
            aggregate = aggregate_run(store.run_dir, ANALYSIS)
            status = parse_json((aggregate / "seed_status.json").read_bytes())
            self.assertIn("ResourceFailure", status["failed_seeds"]["42"])


class DiagnosticObserverIsolationTests(unittest.TestCase):
    def test_extra_observers_do_not_change_the_result(self):
        class Recorder(PipelineObserver):
            def __init__(self):
                self.events = 0

            def on_update(self, record):
                self.events += 1

            def on_evaluation(self, record):
                self.events += 1

        recorder = Recorder()
        with_observers = run_seed(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), observers=[recorder], free_memory_fn=FREE)
        plain = run_seed(CFG, synthetic_data(CFG, SEED), reduced_budget(CFG), free_memory_fn=FREE)
        self.assertEqual(with_observers.digest(), plain.digest())
        self.assertEqual(recorder.events, 136 + 229)


if __name__ == "__main__":
    unittest.main()
