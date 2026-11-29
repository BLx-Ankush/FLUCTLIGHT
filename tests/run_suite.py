"""Run the whole test suite sequentially and report passed, failed, errors, and skipped separately.

    <project interpreter> tests/run_suite.py [--warnings-as-errors]

Exit status: 0 when every test passed or was skipped for a non-memory reason, 1 for any failure
or error, and 3 when a test module was skipped because too little memory was free. A memory skip
means the validation is incomplete. It is reported on its own line and never counted as a pass.
"""

import sys
import time
import unittest
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import support  # noqa: E402  (also puts the package on the path)
from cc001.resources import free_physical_memory_bytes, process_memory  # noqa: E402


class CollectingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.skip_records = []

    def addSkip(self, test, reason):
        self.skip_records.append((test.id(), str(reason)))
        super().addSkip(test, reason)


def summarize(result):
    """Counts of passed, failed, errored, memory-skipped, and other skipped tests."""
    memory = [r for r in result.skip_records if support.is_memory_skip(r[1])]
    other = [r for r in result.skip_records if not support.is_memory_skip(r[1])]
    failed, errors = len(result.failures), len(result.errors)
    passed = result.testsRun - failed - errors - len(result.skip_records)
    return {"run": result.testsRun, "passed": passed, "failed": failed, "errors": errors,
            "skipped_other": len(other), "skipped_memory": len(memory), "memory_skips": memory, "other_skips": other}


def exit_code(summary):
    if summary["failed"] or summary["errors"]:
        return 1
    if summary["skipped_memory"]:
        return 3
    return 0


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if "--warnings-as-errors" in arguments:
        warnings.simplefilter("error")
    free = free_physical_memory_bytes()
    print(f"free physical memory at start: {free // 2**20 if free else 'unknown'} MiB "
          f"(floor {support.TORCH_MIN_FREE_MIB}, preferred {support.TORCH_PREFERRED_FREE_MIB})")
    suite = unittest.defaultTestLoader.discover(str(HERE))
    runner = unittest.TextTestRunner(verbosity=1, stream=sys.stdout, resultclass=CollectingResult)
    started = time.perf_counter()
    result = runner.run(suite)
    summary = summarize(result)
    memory = process_memory()
    print("=" * 70)
    print(f"tests run:        {summary['run']}")
    print(f"passed:           {summary['passed']}")
    print(f"failed:           {summary['failed']}")
    print(f"errors:           {summary['errors']}")
    print(f"skipped (other):  {summary['skipped_other']}")
    print(f"skipped (memory): {summary['skipped_memory']}")
    for test_id, reason in summary["other_skips"]:
        print(f"  skipped: {test_id}: {reason}")
    for test_id, reason in summary["memory_skips"]:
        print(f"  MEMORY SKIP: {test_id}: {reason}")
    if summary["skipped_memory"]:
        print("VALIDATION INCOMPLETE: required tests were skipped for lack of memory. This is not a pass.")
    print(f"elapsed seconds:  {time.perf_counter() - started:.1f}")
    print(f"peak process memory: {round(memory['peak_working_set_bytes'] / 2**20, 1) if memory else 'unknown'} MiB")
    return exit_code(summary)


if __name__ == "__main__":
    sys.exit(main())
