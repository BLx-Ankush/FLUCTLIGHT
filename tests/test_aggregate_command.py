"""Aggregation of stored seed results without retraining. No PyTorch is imported."""

import contextlib
import io
import os
import shutil
import statistics
import subprocess
import sys
import unittest
from pathlib import Path

import support
from cc001.aggregate import aggregate_run, main
from cc001.results import IntegrityError, OverwriteError, ResultError, parse_json, verify_directory
from metric_fixtures import SOURCE_TASKS, default_level
from result_support import ANALYSIS, CFG, SEEDS, RunFixture, failed_bundle, make_bundle, reference_delta

TOTAL = 100        # synthetic fixtures use a reduced validation size, and are labeled as such


def read(directory, name):
    return parse_json((Path(directory) / name).read_bytes())


class FullPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = RunFixture(run_id="five")
        cls.fixture.add_all()
        cls.before = {p: p.read_bytes() for p in cls.fixture.run_dir.rglob("*") if p.is_file()}
        cls.path = aggregate_run(cls.fixture.run_dir, ANALYSIS)
        cls.primary = read(cls.path, "primary_paired_lauc.json")["result"]

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def test_paired_differences_match_an_independent_reference(self):
        deltas = [reference_delta(seed, TOTAL) for seed in SEEDS]
        by_seed = {entry["seed"]: entry["value"] for entry in self.primary["per_seed"]}
        for seed, expected in zip(SEEDS, deltas):
            self.assertAlmostEqual(by_seed[seed], expected, places=12, msg=seed)

    def test_mean_sd_and_interval_match_the_standard_library(self):
        deltas = [reference_delta(seed, TOTAL) for seed in SEEDS]
        mean, sd = statistics.fmean(deltas), statistics.stdev(deltas)
        half = 2.7764451 * sd / 5 ** 0.5
        self.assertAlmostEqual(self.primary["mean"], mean, places=12)
        self.assertAlmostEqual(self.primary["sd"], sd, places=12)
        self.assertAlmostEqual(self.primary["standard_error"], sd / 5 ** 0.5, places=12)
        interval = self.primary["confidence_interval"]
        self.assertAlmostEqual(interval["lower"], mean - half, places=12)
        self.assertAlmostEqual(interval["upper"], mean + half, places=12)
        self.assertTrue(self.primary["complete"])
        self.assertEqual((self.primary["n"], self.primary["degrees_of_freedom"]), (5, 4))
        self.assertEqual(self.primary["statistical_unit"], "experimental_seed")

    def test_the_four_reporting_statements_are_stored_separately(self):
        reporting = self.primary["reporting"]
        for key in ("observed_direction", "direction_uncertainty", "observed_practical_magnitude", "practical_magnitude_uncertainty"):
            self.assertIn("statement", reporting[key], key)
        interval = self.primary["confidence_interval"]
        for field in ("contains_zero", "excludes_zero", "crosses_negative_threshold", "crosses_positive_threshold"):
            self.assertIsInstance(interval[field], bool, field)
        self.assertEqual(interval["contains_zero"], not interval["excludes_zero"])
        self.assertIn("No statistical equivalence is claimed", " ".join(reporting["limits"]))

    def test_direction_magnitude_and_uncertainty_are_reported_separately(self):
        self.assertIn(self.primary["direction"]["sign_of_mean"], ("negative", "positive", "zero"))
        self.assertIn(self.primary["practical_magnitude"]["point_estimate_position"],
                      ("below_negative_bound", "within_bounds", "above_positive_bound"))
        self.assertIn("position", self.primary["confidence_interval"])
        self.assertEqual(self.primary["threshold_bounds"], [-0.02, 0.02])

    def test_output_is_sealed_labeled_and_checksummed(self):
        manifest = verify_directory(self.path)
        self.assertEqual(manifest["kind"], "aggregate")
        self.assertEqual(manifest["result_class"], "synthetic")
        self.assertFalse(manifest["scientific_evidence"])
        self.assertEqual(sorted(manifest["files"]), ["inputs.json", "primary_paired_lauc.json", "secondary_paired.json",
                                                     "seed_status.json", "source_comparability.json", "summaries.json"])
        inputs = read(self.path, "inputs.json")
        self.assertEqual(sorted(inputs["seed_manifests"]), [str(s) for s in SEEDS])
        self.assertEqual(inputs["config_sha256"], CFG.config_sha256)

    def test_inputs_are_not_modified(self):
        after = {p: p.read_bytes() for p in self.fixture.run_dir.rglob("*") if p.is_file() and "aggregate" not in p.parts}
        for path, data in after.items():
            self.assertEqual(self.before[path], data, path)

    def test_a_second_aggregate_never_overwrites_the_first(self):
        files = {p.name: p.read_bytes() for p in self.path.iterdir()}
        with self.assertRaises(OverwriteError):
            aggregate_run(self.fixture.run_dir, ANALYSIS)
        self.assertEqual(files, {p.name: p.read_bytes() for p in self.path.iterdir()})
        second = aggregate_run(self.fixture.run_dir, ANALYSIS, name="aggregate-2")
        self.assertEqual(read(second, "primary_paired_lauc.json"), read(self.path, "primary_paired_lauc.json"))
        shutil.rmtree(second)

    def test_aggregate_names_are_validated(self):
        for bad in ("", "seed_1", "../x", "a/b", ".x"):
            with self.subTest(name=bad):
                with self.assertRaises(ResultError):
                    aggregate_run(self.fixture.run_dir, ANALYSIS, name=bad)

    def test_secondary_metrics_are_descriptive_and_include_every_model(self):
        secondary = read(self.path, "secondary_paired.json")["metrics"]
        self.assertEqual(secondary["lauc"]["role"], "primary")
        for metric in ("adjusted_lauc", "initial_accuracy", "final_accuracy", "improvement", "retention_headline",
                       "forgetting_source_headline", "forgetting_adaptation_headline"):
            self.assertEqual(secondary[metric]["role"], "secondary", metric)
            self.assertIn("Descriptive", secondary[metric]["note"])
            self.assertNotIn("confidence_interval", secondary[metric]["B_minus_C"])
        summaries = read(self.path, "summaries.json")["tables"]
        models = {row["model"] for row in summaries["model_metrics"]}
        self.assertEqual(models, {"A", "B", "C", "D"})
        lauc_a = [r for r in summaries["model_metrics"] if r["model"] == "A" and r["metric"] == "lauc"][0]
        self.assertEqual(lauc_a["n_seeds_defined"], 5)
        self.assertEqual(sorted(summaries), ["diagnostics_summary", "forgetting_groups", "grad_norm_summary", "learning_curves",
                                             "model_metrics", "retention", "source_accuracy", "task_metrics"])

    def test_forgetting_is_never_pooled_across_groups(self):
        groups = {(r["task_group"]) for r in read(self.path, "summaries.json")["tables"]["forgetting_groups"]}
        self.assertEqual(groups, {"source", "adaptation"})

    def test_source_comparability_is_reported_per_seed(self):
        report = read(self.path, "source_comparability.json")
        self.assertEqual(report["n_seeds_reported"], 5)
        self.assertEqual(report["n_within_tolerance"], 5)
        self.assertEqual(report["seeds_outside_tolerance"], [])
        self.assertIn("no seed is excluded", report["rule"])
        self.assertEqual([r["seed"] for r in report["per_seed"]], list(SEEDS))
        self.assertTrue(all(r["difference_correct"] == 6 for r in report["per_seed"]))     # 3 x 100 validation examples, limit 6

    def test_status_names_every_seed(self):
        status = read(self.path, "seed_status.json")
        self.assertTrue(status["all_required_complete"])
        self.assertEqual(status["complete_seeds"], list(SEEDS))
        self.assertEqual((status["failed_seeds"], status["absent_seeds"]), ({}, []))
        self.assertEqual(len(status["scientific_digests"]), 5)


class IncompleteRunTests(unittest.TestCase):
    def make(self, run_id):
        run = RunFixture(run_id=run_id)
        self.addCleanup(run.cleanup)
        return run

    def test_missing_seeds_give_a_descriptive_result_and_no_interval(self):
        run = self.make("three")
        run.add_all((42, 43, 44))
        primary = read(aggregate_run(run.run_dir, ANALYSIS), "primary_paired_lauc.json")["result"]
        self.assertFalse(primary["complete"])
        self.assertTrue(primary["descriptive_only"])
        self.assertEqual(primary["seeds_with_value"], [42, 43, 44])
        self.assertEqual(primary["seeds_without_value"], [45, 46])
        self.assertEqual(primary["n"], 3)
        self.assertEqual(primary["confidence_interval"]["lower"]["status"], "undefined")
        self.assertIn("all 5 required seeds", primary["confidence_interval"]["lower"]["reason"])
        self.assertIsInstance(primary["mean"], float)
        absent = {e["seed"]: e["value"] for e in primary["per_seed"] if e["seed"] in (45, 46)}
        self.assertEqual(absent[45]["reason"], "the seed has not been run")

    def test_a_single_seed_is_descriptive(self):
        run = self.make("one")
        run.add(42)
        path = aggregate_run(run.run_dir, ANALYSIS)
        primary = read(path, "primary_paired_lauc.json")["result"]
        self.assertEqual(primary["n"], 1)
        self.assertAlmostEqual(primary["mean"], reference_delta(42, TOTAL), places=12)
        self.assertEqual(primary["sd"]["status"], "undefined")
        self.assertEqual(primary["standard_error"]["status"], "undefined")
        self.assertEqual(primary["confidence_interval"]["position"]["status"], "undefined")
        self.assertEqual(read(path, "seed_status.json")["absent_seeds"], [43, 44, 45, 46])

    def test_no_seed_at_all(self):
        run = self.make("none")
        primary = read(aggregate_run(run.run_dir, ANALYSIS), "primary_paired_lauc.json")["result"]
        self.assertEqual(primary["n"], 0)
        self.assertEqual(primary["mean"]["status"], "undefined")

    def test_a_failed_seed_is_listed_with_its_reason_and_the_interval_is_withheld(self):
        run = self.make("failed")
        for seed in (42, 43, 44, 46):
            run.add(seed)
        run.store.write_seed(failed_bundle(45), ANALYSIS)
        path = aggregate_run(run.run_dir, ANALYSIS)
        primary = read(path, "primary_paired_lauc.json")["result"]
        self.assertFalse(primary["complete"])
        self.assertEqual(primary["seeds_without_value"], [45])
        self.assertIn("ResourceFailure", primary["seed_failure_reasons"]["45"])
        self.assertIn("900 MiB", primary["seed_failure_reasons"]["45"])
        status = read(path, "seed_status.json")
        self.assertEqual(sorted(status["failed_seeds"]), ["45"])
        self.assertFalse(status["all_required_complete"])

    def test_an_incomplete_seed_directory_is_reported_not_used(self):
        run = self.make("partial")
        for seed in (42, 43, 44, 45):
            run.add(seed)
        (run.run_dir / "seed_46").mkdir()
        (run.run_dir / "seed_46" / "raw.part").write_bytes(b"x")
        path = aggregate_run(run.run_dir, ANALYSIS)
        status = read(path, "seed_status.json")
        self.assertEqual(status["incomplete_directories"], [46])
        self.assertEqual(status["complete_seeds"], [42, 43, 44, 45])
        primary = read(path, "primary_paired_lauc.json")["result"]
        self.assertIn("incomplete", primary["seed_failure_reasons"]["46"])

    def test_a_seed_with_an_undefined_difference_is_listed_with_the_reason(self):
        run = self.make("undefined")
        for seed in (42, 44, 45, 46):
            run.add(seed)
        bundle = make_bundle(43)
        bundle.raw["evaluations"] = [e for e in bundle.raw["evaluations"] if not (
            e["kind"] == "curve_point" and e["model"] == "B" and e["task_index"] == 6 and e["task_update"] == 75)]
        run.store.write_seed(bundle, ANALYSIS)
        primary = read(aggregate_run(run.run_dir, ANALYSIS), "primary_paired_lauc.json")["result"]
        self.assertEqual(primary["seeds_without_value"], [43])
        self.assertIn("incomplete learning curve", primary["seed_failure_reasons"]["43"])
        self.assertFalse(primary["complete"])

    def test_an_unexpected_seed_directory_is_ignored_and_named(self):
        run = self.make("unexpected")
        run.add_all()
        extra = run.add(99)
        self.assertTrue(extra.exists())
        status = read(aggregate_run(run.run_dir, ANALYSIS), "seed_status.json")
        self.assertEqual(status["unexpected_seed_directories_ignored"], [99])
        self.assertEqual(status["complete_seeds"], list(SEEDS))


class SourceToleranceTests(unittest.TestCase):
    def test_a_seed_outside_the_tolerance_stays_in_the_primary_analysis(self):
        run = RunFixture(run_id="tolerance")
        self.addCleanup(run.cleanup)

        def level(model, task, boundary):
            base = default_level(model, task, boundary)
            lowered = model == "C" and task in SOURCE_TASKS and boundary in ("source_end", "pre_adaptation")
            return base - 0.10 if lowered else base

        for seed in SEEDS:
            run.add(seed, **({"level": level} if seed == 44 else {}))
        path = aggregate_run(run.run_dir, ANALYSIS)
        report = read(path, "source_comparability.json")
        self.assertEqual(report["seeds_outside_tolerance"], [44])
        self.assertEqual(report["n_within_tolerance"], 4)
        primary = read(path, "primary_paired_lauc.json")["result"]
        self.assertTrue(primary["complete"])
        self.assertEqual(primary["n"], 5)
        self.assertIn(44, primary["seeds_with_value"])


class RefusalTests(unittest.TestCase):
    def test_results_of_different_classes_are_never_mixed(self):
        protocol = RunFixture(protocol=True, run_id="mix")
        synthetic = RunFixture(protocol=False, run_id="mix")
        self.addCleanup(protocol.cleanup)
        self.addCleanup(synthetic.cleanup)
        protocol_seed = protocol.add(42)
        shutil.copytree(protocol_seed, synthetic.run_dir / "seed_42")
        with self.assertRaisesRegex(IntegrityError, "never mixed"):
            aggregate_run(synthetic.run_dir, ANALYSIS)

    def test_seeds_from_another_configuration_are_refused(self):
        run = RunFixture(run_id="config")
        self.addCleanup(run.cleanup)
        bundle = make_bundle(42)
        bundle.reproducibility = {**bundle.reproducibility, "config_sha256": "f" * 64}
        run.store.write_seed(bundle, ANALYSIS)
        with self.assertRaisesRegex(IntegrityError, "configuration checksum"):
            aggregate_run(run.run_dir, ANALYSIS)

    def test_a_tampered_seed_is_refused(self):
        run = RunFixture(run_id="tamper")
        self.addCleanup(run.cleanup)
        path = run.add(42)
        target = path / "raw" / "updates.jsonl"
        target.write_bytes(target.read_bytes().replace(b'"loss"', b'"loss "', 1))
        with self.assertRaises(IntegrityError):
            aggregate_run(run.run_dir, ANALYSIS)

    def test_a_directory_that_is_not_a_run_is_refused(self):
        scratch = support.scratch_dir()
        self.addCleanup(scratch.cleanup)
        with self.assertRaisesRegex(ResultError, "not a run directory"):
            aggregate_run(scratch.name, ANALYSIS)


class CommandLineTests(unittest.TestCase):
    def test_command_writes_an_aggregate_and_reports_the_headline(self):
        run = RunFixture(run_id="cli")
        self.addCleanup(run.cleanup)
        run.add_all()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--run-dir", str(run.run_dir), "--config", str(support.CONFIG_PATH), "--name", "cli-out"])
        self.assertEqual(code, 0)
        self.assertIn("aggregate written: cli-out", output.getvalue())
        self.assertIn("mean Delta:", output.getvalue())
        self.assertIn("descriptive interval: [", output.getvalue())
        for heading in ("Observed direction:", "Uncertainty about direction:", "Observed practical magnitude:",
                        "Uncertainty about practical magnitude:"):
            self.assertIn(heading, output.getvalue())
        self.assertIn("No statistical equivalence is claimed", output.getvalue())
        self.assertTrue((run.run_dir / "cli-out" / MANIFEST).is_file())

    def test_command_reports_a_missing_interval_for_an_incomplete_run(self):
        run = RunFixture(run_id="cli2")
        self.addCleanup(run.cleanup)
        run.add(42)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["--run-dir", str(run.run_dir), "--config", str(support.CONFIG_PATH)]), 0)
        self.assertIn("not computed", output.getvalue())

    def test_command_returns_an_error_status_instead_of_a_traceback(self):
        scratch = support.scratch_dir()
        self.addCleanup(scratch.cleanup)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            code = main(["--run-dir", scratch.name, "--config", str(support.CONFIG_PATH)])
        self.assertEqual(code, 2)
        self.assertIn("error:", errors.getvalue())
        with contextlib.redirect_stderr(errors):
            self.assertEqual(main(["--run-dir", scratch.name, "--config", str(Path(scratch.name) / "missing.toml")]), 2)

    def test_aggregation_modules_need_no_pytorch(self):
        code = ("import sys; import cc001.aggregate, cc001.results, cc001.seedmetrics, cc001.aggregation, "
                "cc001.metrics, cc001.activation_metrics, cc001.records; "
                "print('torch' in sys.modules)")
        environment = dict(os.environ, PYTHONPATH=str(support.PACKAGE_ROOT), PYTHONDONTWRITEBYTECODE="1")
        process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=environment)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip(), "False")


MANIFEST = "MANIFEST.json"

if __name__ == "__main__":
    unittest.main()
