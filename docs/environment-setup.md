# Environment and dataset setup

How to reproduce the CC-001A software environment and prepare its dataset. Experimental parameters are in [`experiments/CC-001/configs/baseline.toml`](../experiments/CC-001/configs/baseline.toml). The protocol is in the [CC-001 protocol](../experiments/CC-001/README.md).

## Reference environment

Recorded under `environment` in the configuration, and measured on 2026-11-29.

| Item | Value | Source |
| --- | --- | --- |
| Python | 3.11.9 (CPython, 64-bit) | A Python 3.11.9 base interpreter |
| PyTorch | `2.15.0+cpu`, CPU-only build (`torch.version.cuda` is `None`) | `https://download.pytorch.org/whl/cpu`, installed with `pip --index-url` |
| NumPy | `2.4.6` | PyPI, the default pip index |
| Virtual environment | `.venv/` in the repository root, system site packages disabled | `python -m venv` |

Transitive packages in the reference environment: `filelock==4.2.4`, `fsspec==2026.9.0`, `Jinja2==3.1.6`, `MarkupSafe==3.0.3`, `mpmath==1.3.0`, `networkx==3.6.1`, `setuptools==78.1.0`, `sympy==1.14.0`, `typing_extensions==4.16.0`.

Only `torch` and `numpy` are direct dependencies, and they are pinned in [`requirements.txt`](../requirements.txt). Stage 1 uses the standard library for configuration (`tomllib`), tests (`unittest`), and MNIST handling (`gzip`, `struct`, `urllib`, `hashlib`, `ctypes`). No other package is installed.

## Create the environment

These commands create a new environment. They are not needed for an environment that already matches the table above, and the existing environment was not reinstalled.

```
# Windows (PowerShell). Use a Python 3.11 interpreter.
<path-to-python-3.11>\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt

# macOS and Linux
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
```

Call the project interpreter explicitly. Do not rely on a `python` command found on the PATH. The `--no-cache-dir` option keeps the pip cache off a nearly full system drive.

Check an installation without changing it:

```
.\.venv\Scripts\python.exe -c "import sys, numpy, torch; print(sys.version.split()[0], torch.__version__, torch.version.cuda, numpy.__version__)"
.\.venv\Scripts\python.exe -m pip install --dry-run --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Expected: `3.11.9 2.15.0+cpu None 2.4.6`, every requirement already satisfied, and no broken requirements.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `FLUCTLIGHT_DATA_ROOT` | Directory for downloaded datasets. Required. No default. |
| `FLUCTLIGHT_WORK_ROOT` | Directory for temporary and working files. Required. No default. |

Both must be absolute paths on a drive that is not the operating-system drive, each with at least the free space set by `resources.storage.min_free_gib` in the configuration. The two directories must differ. The code creates them when they are missing and checks that they are writable. Temporary file locations (`TMP`, `TEMP`, `TMPDIR`) are redirected to a `tmp` folder under the work root while the preparation command runs.

```
# Windows (PowerShell): absolute paths on a non-system drive, outside the repository
$env:FLUCTLIGHT_DATA_ROOT = "<data-directory>"
$env:FLUCTLIGHT_WORK_ROOT = "<work-directory>"
```

## Dataset source and integrity

- **Source.** `https://ossci-datasets.s3.amazonaws.com/mnist/`, over https only.
- **Files before the test split is unlocked.** `train-images-idx3-ubyte.gz` and `train-labels-idx1-ubyte.gz`. The two test files are listed in the configuration for later use and are not downloaded, parsed, or read. The official test split stays locked. See the unlock conditions in the protocol.
- **Checksums.** SHA-256 of each compressed file, as recorded in `dataset.acquisition.files`. They were supplied by the research workspace and matched at the first real download on 2026-11-29.
- **Download procedure.** The file is written to a temporary `.part` name, hashed while it downloads, and renamed to its final name only when the hash matches. A mismatch deletes the temporary file and stops. Network operations time out after 30 s, a file has 300 s in total, and a response over 50 MB is rejected. An existing file is re-hashed instead of downloaded again. An existing file with a wrong hash is left in place and reported.
- **Format checks after decompression.** Magic numbers 2051 (images) and 2049 (labels), sample counts, 28 × 28 dimensions, exact payload lengths with no trailing bytes, labels from 0 to 9 with every class present, and matching image and label counts. Any failure stops the run.
- **Storage.** Images stay as `uint8` arrays. A minibatch is converted to `float32` and divided by 255 only when it is built. Permuted copies of the dataset are never stored.

## Prepare and check the dataset

The preparation command is dataset validation only. It trains nothing and never touches the test split. Without `--download` it makes no network request and uses only verified local files.

```
$env:PYTHONPATH = "experiments/CC-001"
.\.venv\Scripts\python.exe -m cc001.prepare --output-dir experiments/CC-001/results/dataset --download
```

It writes these records to the output directory:

| File | Content |
| --- | --- |
| `split_indices.json` | Training, validation, and probe indices, class counts, allocations, split seed, and SHA-256 values |
| `permutations_seed_<seed>.json` | The eight permutations of one experimental seed, with SHA-256 values |
| `minibatch_sequence_checksums.json` | SHA-256 of the batch sequence of every task and seed |
| `stage1_dataset_check.json` | Files, checksums, class distributions, check results, timings, memory, and disk use |

Index and permutation checksums use the canonical form "little-endian 32-bit integers in C order", so they do not depend on the array dtype. Results repeat byte for byte. The records are small and are kept with the raw results.

## Run the tests

The tests need no network and no downloaded data.

```
$env:FLUCTLIGHT_WORK_ROOT = "<work-directory>"
.\.venv\Scripts\python.exe tests/run_suite.py --warnings-as-errors
```

The runner reports passed, failed, errored, and skipped tests separately, and the peak process memory. A skip caused by too little free memory is reported on its own line, prints `VALIDATION INCOMPLETE`, and makes the runner exit with status 3. It is never counted as a pass. The plain `python -m unittest discover -s tests` command also works, but it does not separate memory skips from other skips.

When `FLUCTLIGHT_WORK_ROOT` names a directory, the tests create their temporary folders there. Otherwise they use the system temporary directory.

## Aggregate stored results

Aggregation reads sealed result files only. It trains nothing, needs no PyTorch, and never overwrites an earlier aggregate. Synthetic results go to `<work root>/synthetic_results` by default and are kept apart from protocol results.

```
$env:PYTHONPATH = "experiments/CC-001"
.\.venv\Scripts\python.exe -m cc001.aggregate --run-dir <results_root>/protocol/<run_id> [--name aggregate]
```

The result formats, and the commands to recompute one seed from its raw records, are in [`experiments/CC-001/results_and_metrics.md`](../experiments/CC-001/results_and_metrics.md).

The tests run sequentially in one process. Do not run several test processes at once. Test modules that import PyTorch skip themselves, before importing it, when less than 1 GiB of physical memory is free. A skipped module is reported as skipped and is not a pass. The tests need 1.5 GiB or more of free physical memory for comfortable operation. On the reference machine the whole suite, including the synthetic pipeline tests, peaked at about 335 MiB of process memory, so close other applications before running it.

## Resource notes

Measured on the reference machine (2 CPU cores, about 7.7 GB RAM, with about 0.7 GB free during the check, and a nearly full system drive):

| Item | Measured |
| --- | --- |
| Downloaded files | 9,912,422 bytes (images) and 28,881 bytes (labels) |
| Decompressed training images in memory | 44.86 MiB (`uint8`, 60000 × 784) |
| Peak working set of the preparation process | 96.51 MiB |
| Persisted records | about 0.25 MB in total |
| Permuted dataset copies | none |

See the protocol for the full resource constraints.
