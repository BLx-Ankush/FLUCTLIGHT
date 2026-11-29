import os
import re
import tempfile
import unittest
from pathlib import Path

import support
from cc001 import resources
from cc001.config import StorageConfig
from cc001.resources import ResourceError, ResourcePaths

DATA, WORK = "FLUCTLIGHT_DATA_ROOT", "FLUCTLIGHT_WORK_ROOT"


def storage(forbid=False, free=0.001):
    return StorageConfig(data_root_env=DATA, work_root_env=WORK, forbid_system_drive=forbid, min_free_gib=free)


class ResolveRootsTests(unittest.TestCase):
    def test_valid_roots_are_created_and_returned(self):
        with support.scratch_dir() as base:
            env = {DATA: str(Path(base) / "data"), WORK: str(Path(base) / "work")}
            paths = resources.resolve_roots(storage(), env)
            self.assertTrue(paths.data_root.is_dir() and paths.work_root.is_dir())
            self.assertEqual(paths.data_root, (Path(base) / "data").resolve())
            leftovers = [p for p in paths.data_root.iterdir()]
            self.assertEqual(leftovers, [], "the writability probe must leave nothing behind")

    def test_missing_variable_is_an_error_with_no_default(self):
        with support.scratch_dir() as base:
            with self.assertRaisesRegex(ResourceError, DATA):
                resources.resolve_roots(storage(), {WORK: str(Path(base) / "work")})
            with self.assertRaisesRegex(ResourceError, WORK):
                resources.resolve_roots(storage(), {DATA: str(Path(base) / "data")})

    def test_blank_variable_is_an_error(self):
        with support.scratch_dir() as base:
            with self.assertRaisesRegex(ResourceError, DATA):
                resources.resolve_roots(storage(), {DATA: "   ", WORK: str(Path(base) / "work")})

    def test_relative_paths_are_rejected(self):
        with support.scratch_dir() as base:
            with self.assertRaisesRegex(ResourceError, "absolute"):
                resources.resolve_roots(storage(), {DATA: "relative/data", WORK: str(Path(base) / "work")})

    def test_system_drive_is_rejected_when_forbidden(self):
        with support.scratch_dir() as base:
            drive = Path(base).resolve().drive
            if not drive:
                self.skipTest("this platform has no drive letters")
            env = {DATA: str(Path(base) / "data"), WORK: str(Path(base) / "work"), "SystemDrive": drive}
            with self.assertRaisesRegex(ResourceError, "system drive"):
                resources.resolve_roots(storage(forbid=True), env)
            self.assertFalse((Path(base) / "data").exists(), "nothing may be created on a forbidden drive")
            env["SystemDrive"] = "Q:"
            self.assertTrue(resources.resolve_roots(storage(forbid=True), env).data_root.is_dir())
            env["SystemDrive"] = drive
            self.assertTrue(resources.resolve_roots(storage(forbid=False), env).data_root.is_dir())

    def test_insufficient_free_space_is_rejected(self):
        with support.scratch_dir() as base:
            env = {DATA: str(Path(base) / "data"), WORK: str(Path(base) / "work")}
            with self.assertRaisesRegex(ResourceError, "free"):
                resources.resolve_roots(storage(free=1e9), env)

    def test_unwritable_or_non_directory_roots_are_rejected(self):
        with support.scratch_dir() as base:
            blocker = Path(base) / "afile"
            blocker.write_text("x", encoding="utf-8")
            env = {DATA: str(blocker), WORK: str(Path(base) / "work")}
            with self.assertRaises(ResourceError):
                resources.resolve_roots(storage(), env)

    def test_roots_must_differ(self):
        with support.scratch_dir() as base:
            same = str(Path(base) / "same")
            with self.assertRaisesRegex(ResourceError, "different"):
                resources.resolve_roots(storage(), {DATA: same, WORK: same})

    def test_system_drive_is_read_from_the_environment_only(self):
        self.assertEqual(resources.system_drive({"SystemDrive": "c:\\"}), "C:")
        self.assertIsNone(resources.system_drive({}))


class TempRedirectTests(unittest.TestCase):
    def test_temp_variables_point_under_the_work_root(self):
        with support.scratch_dir() as base:
            paths = ResourcePaths(data_root=Path(base) / "d", work_root=Path(base) / "w")
            paths.work_root.mkdir()
            before = tempfile.tempdir
            environ = {}
            result = resources.redirect_temp(paths, environ)
            self.assertEqual(before, tempfile.tempdir, "a private mapping must not change tempfile.tempdir")
            for name in ("TMP", "TEMP", "TMPDIR"):
                self.assertEqual(Path(environ[name]), paths.work_root / "tmp")
            self.assertTrue(result.temp_dir.is_dir())
            self.assertIn(paths.work_root, result.temp_dir.parents)


class MemoryProbeTests(unittest.TestCase):
    def test_probes_return_integers_or_none(self):
        memory = resources.process_memory()
        if memory is not None:
            self.assertGreater(memory["peak_working_set_bytes"], 0)
            self.assertGreaterEqual(memory["peak_working_set_bytes"], memory["working_set_bytes"])
        free = resources.free_physical_memory_bytes()
        self.assertTrue(free is None or free > 0)

    def test_disk_free_is_positive(self):
        with support.scratch_dir() as base:
            self.assertGreater(resources.disk_free_bytes(base), 0)


class SourceHygieneTests(unittest.TestCase):
    def test_no_drive_letter_paths_are_hardcoded_in_source(self):
        pattern = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]")
        offenders = []
        for path in sorted(support.SOURCE_DIR.glob("*.py")):
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if pattern.search(line):
                    offenders.append(f"{path.name}:{number}: {line.strip()}")
        self.assertEqual(offenders, [])

    def test_source_names_no_user_or_machine_specific_paths(self):
        for path in sorted(support.SOURCE_DIR.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\\Users\\", text, path.name)
            self.assertNotIn("/home/", text, path.name)


if __name__ == "__main__":
    unittest.main()
