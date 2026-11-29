"""Result recording: serialization round trips, non-finite rejection, overwrite protection, integrity,
and the separation of synthetic from protocol results. No PyTorch is imported."""

import csv
import io
import unittest
from pathlib import Path

import support
from cc001.metrics import Undefined
from cc001.results import (
    MANIFEST_NAME, IntegrityError, OverwriteError, ResultError, ResultStore, SealedDirectory, SealedError, SeedBundle,
    check_json_ready, csv_bytes, decode_tree, default_results_root, json_bytes, jsonl_bytes, load_seed_directory,
    parse_json, parse_jsonl, scrub_text, verify_directory,
)
from cc001.seedmetrics import TABLE_COLUMNS, compute_seed_metrics
from result_support import ANALYSIS, CFG, RunFixture, failed_bundle, make_bundle


class EncodingTests(unittest.TestCase):
    def test_json_is_sorted_ascii_and_ends_with_a_newline(self):
        data = json_bytes({"b": 1, "a": [1, 2.5, None, True], "c": "caf\u00e9"})
        self.assertTrue(data.endswith(b"\n"))
        self.assertNotIn(b"\r", data)
        data.decode("ascii")
        self.assertLess(data.index(b'"a"'), data.index(b'"b"'))
        self.assertEqual(parse_json(data), {"a": [1, 2.5, None, True], "b": 1, "c": "caf\u00e9"})

    def test_floats_survive_exactly(self):
        values = [0.1, 1 / 3, 2.7764451, 1e-300, 123456789.123456789, -0.0, 5e-324, 1.7976931348623157e308]
        self.assertEqual(parse_json(json_bytes(values)), values)
        self.assertEqual(parse_jsonl(jsonl_bytes([{"x": v} for v in values])), [{"x": v} for v in values])

    def test_undefined_values_are_explicit_and_round_trip(self):
        tree = {"mean": Undefined("needs two seeds"), "nested": [{"v": Undefined("x")}, 1.5], "n": 3}
        data = json_bytes(tree)
        parsed = parse_json(data)
        self.assertEqual(parsed["mean"], {"status": "undefined", "value": None, "reason": "needs two seeds"})
        self.assertEqual(decode_tree(parsed), tree)
        self.assertNotIn(b"NaN", data)
        self.assertNotIn(b"Infinity", data)

    def test_non_finite_numbers_are_rejected_everywhere(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            for tree in ({"a": bad}, [1, [2, {"b": bad}]], {"x": {"y": [bad]}}):
                with self.subTest(tree=repr(tree)):
                    with self.assertRaises(ResultError):
                        json_bytes(tree)
                    with self.assertRaises(ResultError):
                        jsonl_bytes([tree])
            with self.assertRaises(ResultError):
                csv_bytes([{"v": bad}], ["v"])
        with self.assertRaisesRegex(ResultError, r"\$\.a\.b\[1\]"):
            json_bytes({"a": {"b": [0.0, float("nan")]}})

    def test_non_finite_constants_in_files_are_rejected_on_reading(self):
        for text in (b'{"a": NaN}', b'{"a": Infinity}', b'[-Infinity]'):
            with self.assertRaises(ResultError):
                parse_json(text)
        with self.assertRaises(ResultError):
            parse_json(b"not json")

    def test_other_types_are_rejected(self):
        for bad in ({1: "a"}, {"a": {1, 2}}, {"a": object()}, {"a": b"x"}):
            with self.assertRaises(ResultError):
                check_json_ready(bad)

    def test_csv_has_an_empty_cell_and_a_status_for_undefined_values(self):
        rows = [{"seed": 42, "flag": True, "tasks": [0, 1], "value": 0.5, "status": "defined", "reason": None},
                {"seed": 43, "flag": False, "tasks": [], "value": None, "status": "undefined", "reason": "no data"}]
        columns = ["seed", "flag", "tasks", "value", "status", "reason"]
        parsed = list(csv.reader(io.StringIO(csv_bytes(rows, columns).decode("utf-8"))))
        self.assertEqual(parsed[0], columns)
        self.assertEqual(parsed[1], ["42", "true", "0;1", "0.5", "defined", ""])
        self.assertEqual(parsed[2], ["43", "false", "", "", "undefined", "no data"])
        self.assertNotIn(b"nan", csv_bytes(rows, columns).lower())
        with self.assertRaises(ResultError):
            csv_bytes([{"seed": 1}], ["seed", "value"])

    def test_scrub_text_removes_paths(self):
        text = scrub_text(r"cannot open Z:\sample\folder\x.gz and /sample/folder/x.gz now")
        self.assertNotIn("sample", text)
        self.assertNotIn("/sample", text)
        self.assertIn("<path>", text)
        self.assertEqual(scrub_text("3 / 4 of x/y"), "3 / 4 of x/y")
        self.assertLessEqual(len(scrub_text("a" * 1000)), 303)


class SealedDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.scratch = support.scratch_dir()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)

    def test_files_are_created_exclusively_and_the_directory_seals(self):
        directory = SealedDirectory(self.root / "d")
        directory.write("raw/a.txt", b"hello")
        with self.assertRaises(OverwriteError):
            directory.write("raw/a.txt", b"other")
        directory.write_json("b.json", {"x": 1})
        manifest = directory.seal({"kind": "test"})
        self.assertEqual(sorted(manifest["files"]), ["b.json", "raw/a.txt"])
        with self.assertRaises(SealedError):
            directory.write("c.txt", b"late")
        with self.assertRaises(SealedError):
            directory.seal({"kind": "test"})
        self.assertEqual((self.root / "d" / "raw" / "a.txt").read_bytes(), b"hello")
        self.assertEqual(verify_directory(self.root / "d")["kind"], "test")

    def test_an_existing_directory_is_never_reused(self):
        (self.root / "taken").mkdir()
        with self.assertRaises(OverwriteError):
            SealedDirectory(self.root / "taken")
        SealedDirectory(self.root / "once")
        with self.assertRaises(OverwriteError):
            SealedDirectory(self.root / "once")

    def test_an_existing_file_on_disk_is_not_overwritten(self):
        directory = SealedDirectory(self.root / "d")
        (self.root / "d" / "x.txt").write_bytes(b"old")
        with self.assertRaises(OverwriteError):
            directory.write("x.txt", b"new")
        self.assertEqual((self.root / "d" / "x.txt").read_bytes(), b"old")

    def test_unsafe_names_are_rejected(self):
        directory = SealedDirectory(self.root / "d")
        for name in ("../x", "/abs", "a/../b", "", MANIFEST_NAME, "a\\b", ".hidden", "a//b", "C:/x", "x y"):
            with self.subTest(name=name):
                with self.assertRaises(ResultError):
                    directory.write(name, b"x")
        self.assertEqual([p for p in (self.root / "d").iterdir()], [])

    def test_verification_detects_tampering_missing_and_extra_files(self):
        directory = SealedDirectory(self.root / "d")
        directory.write("a.txt", b"one")
        directory.write("sub/b.txt", b"two")
        directory.seal({"kind": "test"})
        verify_directory(self.root / "d")
        (self.root / "d" / "a.txt").write_bytes(b"ONE")
        with self.assertRaisesRegex(IntegrityError, "checksum"):
            verify_directory(self.root / "d")
        (self.root / "d" / "a.txt").write_bytes(b"one")
        verify_directory(self.root / "d")
        (self.root / "d" / "extra.txt").write_bytes(b"x")
        with self.assertRaisesRegex(IntegrityError, "unlisted"):
            verify_directory(self.root / "d")
        (self.root / "d" / "extra.txt").unlink()
        (self.root / "d" / "sub" / "b.txt").unlink()
        with self.assertRaisesRegex(IntegrityError, "missing"):
            verify_directory(self.root / "d")

    def test_a_directory_without_a_manifest_is_incomplete(self):
        SealedDirectory(self.root / "d").write("a.txt", b"x")
        with self.assertRaisesRegex(IntegrityError, "no manifest"):
            verify_directory(self.root / "d")


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.run = RunFixture()
        self.addCleanup(self.run.cleanup)

    def test_layout_separates_raw_processed_and_metadata(self):
        path = self.run.add(42)
        files = sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file())
        self.assertIn("MANIFEST.json", files)
        raw = [f for f in files if f.startswith("raw/")]
        self.assertEqual(raw, ["raw/boundaries.jsonl", "raw/diagnostics.jsonl", "raw/evaluations.jsonl", "raw/seed_record.json", "raw/updates.jsonl"])
        processed = {f for f in files if f.startswith("processed/")}
        self.assertEqual(processed, {f"processed/{t}.{e}" for t in TABLE_COLUMNS for e in ("json", "csv")} | {"processed/seed_summary.json"})
        self.assertIn("metadata/reproducibility.json", files)
        self.assertIn("metadata/runtime.json", files)
        self.assertNotIn("failure.json", files)
        self.assertEqual(verify_directory(path)["status"], "complete")

    def test_raw_records_round_trip_unmodified(self):
        bundle = make_bundle(42)
        path = self.run.store.write_seed(bundle, ANALYSIS)
        for name in ("updates", "evaluations", "boundaries", "diagnostics"):
            self.assertEqual(parse_jsonl((path / "raw" / f"{name}.jsonl").read_bytes()), bundle.raw[name], name)
        self.assertEqual(parse_json((path / "raw" / "seed_record.json").read_bytes()), bundle.raw["record"])

    def test_processed_tables_round_trip_and_match_a_fresh_computation(self):
        bundle = make_bundle(42)
        path = self.run.store.write_seed(bundle, ANALYSIS)
        loaded = load_seed_directory(path)
        fresh = compute_seed_metrics(bundle.metric_input(), ANALYSIS)
        self.assertEqual(loaded.tables, fresh.tables)
        self.assertEqual(loaded.summary, fresh.summary)
        for name in TABLE_COLUMNS:
            document = parse_json((path / "processed" / f"{name}.json").read_bytes())
            self.assertEqual(document["columns"], list(TABLE_COLUMNS[name]))
            self.assertTrue(document["derived_from"], name)
            self.assertTrue(all(source.startswith("raw/") for source in document["derived_from"]))
            self.assertTrue(all((path / source).is_file() for source in document["derived_from"]))

    def test_csv_copies_match_the_json_tables(self):
        path = self.run.add(42)
        for name in ("task_metrics", "forgetting_tasks", "paired_seed_metrics"):
            rows = parse_json((path / "processed" / f"{name}.json").read_bytes())["rows"]
            parsed = list(csv.DictReader(io.StringIO((path / "processed" / f"{name}.csv").read_text(encoding="utf-8"))))
            self.assertEqual(len(parsed), len(rows))
            for csv_row, row in zip(parsed, rows):
                self.assertEqual(csv_row["status"], row["status"])
                if row["status"] == "undefined":
                    self.assertEqual(csv_row["value"], "")
                else:
                    self.assertEqual(float(csv_row["value"]), row["value"])
        text = (path / "processed" / "forgetting_tasks.csv").read_text(encoding="utf-8")
        self.assertNotIn("nan", text.lower())
        self.assertNotIn("inf", text.lower())

    def test_undefined_summary_values_round_trip(self):
        bundle = make_bundle(42)
        bundle.raw["evaluations"] = [e for e in bundle.raw["evaluations"] if not (
            e["kind"] == "curve_point" and e["model"] == "C" and e["task_index"] == 4 and e["task_update"] == 50)]
        loaded = load_seed_directory(self.run.store.write_seed(bundle, ANALYSIS))
        self.assertEqual(loaded.status, "complete")
        self.assertIsInstance(loaded.summary["delta_B_minus_C"], Undefined)
        self.assertIn("incomplete learning curve", loaded.summary["delta_B_minus_C"].reason)

    def test_deterministic_data_and_runtime_metadata_are_separate_files(self):
        path = self.run.add(42)
        repro = parse_json((path / "metadata" / "reproducibility.json").read_bytes())
        runtime = parse_json((path / "metadata" / "runtime.json").read_bytes())
        for key in ("seed", "config_sha256", "protocol_revision", "protocol", "result_class", "scientific_digest", "status"):
            self.assertIn(key, repro)
        self.assertNotIn("software", repro)
        self.assertIn("software", runtime)
        self.assertEqual(repro["scientific_digest"], make_bundle(42).digest())

    def test_the_digest_ignores_runtime_metadata_but_not_measurements(self):
        first, second = make_bundle(42), make_bundle(42)
        second.runtime = {"software": {"python": "different"}, "timings_seconds": {"A": 99.0}}
        self.assertEqual(first.digest(), second.digest())
        second.raw["updates"][0]["loss"] += 1e-9
        self.assertNotEqual(first.digest(), second.digest())

    def test_a_completed_seed_is_never_overwritten(self):
        path = self.run.add(42)
        before = {p.name: p.read_bytes() for p in path.rglob("*") if p.is_file()}
        with self.assertRaises(OverwriteError):
            self.run.add(42)
        after = {p.name: p.read_bytes() for p in path.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(self.run.store.seed_state(42), "complete")

    def test_states_of_a_seed_directory(self):
        store = self.run.store
        self.assertEqual(store.seed_state(43), "absent")
        (self.run.run_dir / "seed_43").mkdir()
        (self.run.run_dir / "seed_43" / "partial.txt").write_bytes(b"x")
        self.assertEqual(store.seed_state(43), "incomplete")
        with self.assertRaises(OverwriteError):
            self.run.add(43)                      # an interrupted directory is not reused or deleted
        self.assertTrue((self.run.run_dir / "seed_43" / "partial.txt").exists())
        self.run.add(44)
        self.assertEqual(store.seed_state(44), "complete")
        store.write_seed(failed_bundle(45), ANALYSIS)
        self.assertEqual(store.seed_state(45), "failed")

    def test_a_tampered_seed_is_detected_when_state_or_load_is_requested(self):
        path = self.run.add(42)
        target = path / "processed" / "task_metrics.json"
        target.write_bytes(target.read_bytes().replace(b"0.", b"1.", 1))
        with self.assertRaises(IntegrityError):
            self.run.store.seed_state(42)
        with self.assertRaises(IntegrityError):
            load_seed_directory(path)

    def test_a_failed_seed_keeps_partial_raw_records_and_the_failure(self):
        path = self.run.store.write_seed(failed_bundle(45), ANALYSIS)
        manifest = verify_directory(path)
        self.assertEqual(manifest["status"], "failed")
        files = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
        self.assertIn("failure.json", files)
        self.assertIn("raw/updates.jsonl", files)
        self.assertFalse([f for f in files if f.startswith("processed/")])
        loaded = load_seed_directory(path)
        self.assertEqual(loaded.status, "failed")
        self.assertEqual(loaded.failure["type"], "ResourceFailure")
        self.assertIsNone(loaded.summary)
        repro = parse_json((path / "metadata" / "reproducibility.json").read_bytes())
        self.assertEqual(repro["status"], "failed")

    def test_a_complete_bundle_that_cannot_be_assembled_is_stored_as_failed(self):
        bundle = make_bundle(42, models=("A", "B", "C"))           # model D has no adaptation records
        path = self.run.store.write_seed(bundle, ANALYSIS)
        loaded = load_seed_directory(path)
        self.assertEqual(loaded.status, "failed")
        self.assertEqual(loaded.failure["type"], "IncompleteSeedError")
        self.assertIn("model D", loaded.failure["message"])
        self.assertFalse((path / "processed").exists())
        self.assertTrue((path / "raw" / "evaluations.jsonl").exists())

    def test_a_non_finite_value_fails_before_anything_is_written(self):
        bundle = make_bundle(42)
        bundle.raw["updates"][3]["loss"] = float("nan")
        with self.assertRaises(ResultError):
            self.run.store.write_seed(bundle, ANALYSIS)
        self.assertFalse((self.run.run_dir / "seed_42").exists())
        bundle = make_bundle(42)
        bundle.runtime["timings_seconds"] = {"A": float("inf")}
        with self.assertRaises(ResultError):
            self.run.store.write_seed(bundle, ANALYSIS)
        self.assertFalse((self.run.run_dir / "seed_42").exists())
        self.run.add(42)         # the seed can still be written afterwards

    def test_bundle_validation(self):
        bundle = make_bundle(42)
        with self.assertRaises(ResultError):
            SeedBundle(42, False, "unknown", bundle.raw, {}, {})
        with self.assertRaises(ResultError):
            SeedBundle(42, False, "failed", bundle.raw, {}, {})
        with self.assertRaises(ResultError):
            SeedBundle(42, False, "complete", {"updates": []}, {}, {})

    def test_run_identity_is_fixed_once_written(self):
        store = self.run.store
        again = store.open_run(config_sha256=CFG.config_sha256, protocol_revision=2, required_seeds=list(CFG.experimental_seeds))
        self.assertEqual(again["run_id"], "test-run")
        with self.assertRaises(ResultError):
            store.open_run(config_sha256="1" * 64, protocol_revision=2, required_seeds=list(CFG.experimental_seeds))
        with self.assertRaises(ResultError):
            store.open_run(config_sha256=CFG.config_sha256, protocol_revision=2, required_seeds=[42, 43])

    def test_invalid_run_ids_and_seeds(self):
        for bad in ("", "../x", "a/b", ".hidden", "x" * 65, "a b", None, 5):
            with self.subTest(run_id=bad):
                with self.assertRaises(ResultError):
                    ResultStore(self.run.root, protocol=False, run_id=bad)
        for bad in (-1, True, 1.5, "42"):
            with self.assertRaises(ResultError):
                self.run.store.seed_path(bad)

    def test_stored_files_have_lf_line_endings_and_no_private_paths(self):
        path = self.run.add(42)
        for file in path.rglob("*"):
            if file.is_file():
                data = file.read_bytes()
                self.assertNotIn(b"\r", data, file.name)
                self.assertNotIn(str(self.run.root).encode(), data, file.name)
                self.assertNotIn(b"Users", data, file.name)


class SyntheticIsolationTests(unittest.TestCase):
    def setUp(self):
        self.scratch = support.scratch_dir()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)

    def test_synthetic_and_protocol_results_live_in_different_folders(self):
        synthetic = ResultStore(self.root, protocol=False, run_id="r")
        protocol = ResultStore(self.root, protocol=True, run_id="r")
        self.assertEqual(synthetic.run_dir, self.root.resolve() / "synthetic" / "r")
        self.assertEqual(protocol.run_dir, self.root.resolve() / "protocol" / "r")

    def test_a_store_refuses_the_other_kind_of_bundle(self):
        synthetic = ResultStore(self.root, protocol=False, run_id="r")
        protocol = ResultStore(self.root, protocol=True, run_id="r")
        for store in (synthetic, protocol):
            store.open_run(config_sha256=CFG.config_sha256, protocol_revision=2, required_seeds=[42])
        with self.assertRaisesRegex(ResultError, "protocol and synthetic results are kept apart"):
            synthetic.write_seed(make_bundle(42, protocol=True), ANALYSIS)
        with self.assertRaisesRegex(ResultError, "protocol and synthetic results are kept apart"):
            protocol.write_seed(make_bundle(42, protocol=False), ANALYSIS)
        self.assertFalse((synthetic.run_dir / "seed_42").exists())
        self.assertFalse((protocol.run_dir / "seed_42").exists())

    def test_everything_written_is_labeled(self):
        for protocol in (False, True):
            run = RunFixture(protocol=protocol, run_id=f"labeled-{protocol}")
            self.addCleanup(run.cleanup)
            path = run.add(42)
            label = "protocol" if protocol else "synthetic"
            run_json = parse_json((run.run_dir / "run.json").read_bytes())
            manifest = parse_json((path / MANIFEST_NAME).read_bytes())
            repro = parse_json((path / "metadata" / "reproducibility.json").read_bytes())
            summary = parse_json((path / "processed" / "seed_summary.json").read_bytes())
            for document in (run_json, manifest, repro):
                self.assertEqual(document["result_class"], label)
                self.assertEqual(document["scientific_evidence"], protocol)
            self.assertEqual(summary["protocol"], protocol)
            self.assertIn("evidence" if not protocol else "Protocol", run_json["label"])

    def test_synthetic_results_cannot_go_inside_the_tracked_results_folder(self):
        tracked = self.root / "tracked_results"
        tracked.mkdir()
        with self.assertRaisesRegex(ResultError, "tracked results folder"):
            ResultStore(tracked, protocol=False, run_id="r", tracked_results_dir=tracked)
        with self.assertRaises(ResultError):
            ResultStore(tracked / "deeper", protocol=False, run_id="r", tracked_results_dir=tracked)
        ResultStore(self.root / "elsewhere", protocol=False, run_id="r", tracked_results_dir=tracked)
        ResultStore(tracked, protocol=True, run_id="r", tracked_results_dir=tracked)

    def test_the_tracked_results_folder_is_protected_by_default(self):
        from cc001.results import TRACKED_RESULTS_DIR

        self.assertEqual(TRACKED_RESULTS_DIR, support.PACKAGE_ROOT.resolve() / "results")
        with self.assertRaisesRegex(ResultError, "tracked results folder"):
            ResultStore(TRACKED_RESULTS_DIR, protocol=False, run_id="r")
        with self.assertRaisesRegex(ResultError, "tracked results folder"):
            ResultStore(TRACKED_RESULTS_DIR / "anything" / "deeper", protocol=False, run_id="r")
        ResultStore(self.root, protocol=False, run_id="r")             # a folder elsewhere is fine
        protocol = ResultStore(TRACKED_RESULTS_DIR, protocol=True, run_id="r")
        self.assertEqual(protocol.run_dir, TRACKED_RESULTS_DIR / "protocol" / "r")

    def test_default_roots(self):
        repo, work = Path("repo"), Path("work")
        self.assertEqual(default_results_root(True, repo_root=repo, work_root=work), repo / "experiments" / "CC-001" / "results")
        self.assertEqual(default_results_root(False, repo_root=repo, work_root=work), work / "synthetic_results")
        self.assertNotIn("experiments", default_results_root(False, repo_root=repo, work_root=work).parts)


if __name__ == "__main__":
    unittest.main()
