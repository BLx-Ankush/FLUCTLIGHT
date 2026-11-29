"""Reproducible result files for CC-001A. Standard library only, no PyTorch.

Layout, one directory per seed, sealed when complete::

    <results_root>/<protocol|synthetic>/<run_id>/
        run.json                      what the run is (written once)
        seed_<n>/
            raw/                      measurements, unmodified: updates, evaluations, boundaries,
                                      diagnostics (JSON Lines) and seed_record.json
            processed/                derived tables (JSON, with a CSV copy), each naming its sources
            metadata/reproducibility.json   deterministic identity: checksums, counts, digest
            metadata/runtime.json           machine and time dependent: versions, timings, memory
            failure.json              only for a failed seed
            MANIFEST.json             SHA-256 of every file. Written last. Nothing is written after it.

Rules: files are created exclusively and never overwritten, an existing seed directory is never
reused, non-finite numbers are rejected, an undefined value is written as an explicit object with a
reason, and synthetic output is kept apart from protocol results and labeled.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .config import AnalysisConfig
from .metrics import MetricError, Undefined
from .seedmetrics import TABLE_COLUMNS, SeedMetrics, check_table_rows, compute_seed_metrics

FORMAT_VERSION = 1
MANIFEST_NAME = "MANIFEST.json"
RUN_FILE = "run.json"
RESULT_CLASSES = {True: "protocol", False: "synthetic"}
TRACKED_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"   # experiments/CC-001/results, tracked in the repository
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_RELATIVE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(/[A-Za-z0-9_][A-Za-z0-9_.-]*)*")

TABLE_SOURCES: Dict[str, Tuple[str, ...]] = {
    "learning_curves": ("raw/evaluations.jsonl",),
    "task_metrics": ("raw/evaluations.jsonl",),
    "model_metrics": ("raw/evaluations.jsonl",),
    "retention": ("raw/boundaries.jsonl", "raw/evaluations.jsonl"),
    "forgetting_tasks": ("raw/boundaries.jsonl", "raw/evaluations.jsonl", "raw/seed_record.json"),
    "forgetting_groups": ("raw/boundaries.jsonl", "raw/evaluations.jsonl", "raw/seed_record.json"),
    "source_accuracy": ("raw/evaluations.jsonl",),
    "source_phase_accuracy": ("raw/evaluations.jsonl",),
    "source_comparability": ("raw/evaluations.jsonl",),
    "paired_seed_metrics": ("raw/boundaries.jsonl", "raw/evaluations.jsonl", "raw/seed_record.json"),
    "grad_norm_summary": ("raw/updates.jsonl",),
    "diagnostics_summary": ("raw/diagnostics.jsonl",),
}


class ResultError(RuntimeError):
    """A result file cannot be written, read, or trusted."""


class OverwriteError(ResultError):
    """The target already exists. Completed output is never overwritten."""


class SealedError(ResultError):
    """The directory is sealed and accepts no more files."""


class IntegrityError(ResultError):
    """A directory does not match its manifest."""


# ----------------------------------------------------------------------------- JSON encoding


def encode_tree(value: Any) -> Any:
    """A JSON-ready copy. ``Undefined`` becomes an explicit object. Tuples become lists."""
    if isinstance(value, Undefined):
        return {"status": "undefined", "value": None, "reason": value.reason}
    if isinstance(value, dict):
        return {key: encode_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_tree(item) for item in value]
    return value


def decode_tree(value: Any) -> Any:
    """Inverse of ``encode_tree`` for explicit undefined objects."""
    if isinstance(value, dict):
        if set(value) == {"status", "value", "reason"} and value["status"] == "undefined":
            if value["value"] is not None or not isinstance(value["reason"], str) or not value["reason"]:
                raise ResultError("a malformed undefined value")
            return Undefined(value["reason"])
        return {key: decode_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_tree(item) for item in value]
    return value


def check_json_ready(value: Any, path: str = "$") -> None:
    """Raise ``ResultError`` naming the path of anything that is not plain finite JSON data."""
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ResultError(f"{path}: NaN and infinity are never written, found {value!r}")
        return
    if isinstance(value, (list, tuple)):
        for position, item in enumerate(value):
            check_json_ready(item, f"{path}[{position}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ResultError(f"{path}: object keys must be strings, found {key!r}")
            check_json_ready(item, f"{path}.{key}")
        return
    raise ResultError(f"{path}: {type(value).__name__} is not plain JSON data")


def json_bytes(value: Any, *, indent: Optional[int] = 2) -> bytes:
    """Sorted-key JSON with a trailing newline, ASCII only, LF line endings, and no NaN or infinity."""
    encoded = encode_tree(value)
    check_json_ready(encoded)
    if indent is None:
        text = json.dumps(encoded, sort_keys=True, separators=(",", ":"), allow_nan=False)
    else:
        text = json.dumps(encoded, sort_keys=True, indent=indent, allow_nan=False)
    return (text + "\n").encode("ascii")


def jsonl_bytes(rows: Iterable[Any]) -> bytes:
    """One compact JSON object per line."""
    return b"".join(json_bytes(row, indent=None) for row in rows)


def _reject_constant(name: str):
    raise ResultError(f"the file contains the non-finite constant {name}")


def parse_json(data: bytes) -> Any:
    try:
        return json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResultError(f"not valid JSON: {error}") from error


def parse_jsonl(data: bytes) -> List[Any]:
    return [parse_json(line.encode("utf-8")) for line in data.decode("utf-8").splitlines() if line.strip()]


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return ";".join(_csv_cell(item) for item in value)
    return str(value)


def csv_bytes(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> bytes:
    """A CSV copy of a table. An undefined value is an empty cell, and the status column says why."""
    check_json_ready([dict(row) for row in rows])
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        if set(row) != set(columns):
            raise ResultError(f"a row's columns differ from the table's: {sorted(set(row) ^ set(columns))}")
        writer.writerow([_csv_cell(row[column]) for column in columns])
    return buffer.getvalue().encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_PATH_PATTERNS = (re.compile(r"[A-Za-z]:[\\/][^\s'\",;)]*"), re.compile(r"(?<![\w.:])/(?:[\w.-]+/)+[\w.-]*"))


def scrub_text(text: str, limit: int = 300) -> str:
    """Remove file system paths from a message and shorten it, so stored failures hold no local paths."""
    for pattern in _PATH_PATTERNS:
        text = pattern.sub("<path>", text)
    return text if len(text) <= limit else text[:limit] + "..."


# ----------------------------------------------------------------------------- sealed directories


class SealedDirectory:
    """A new directory that takes each file once and is closed by a manifest.

    The directory must not exist. Files are created exclusively. After ``seal`` no file can be added.
    A directory that was never sealed is incomplete and is never reused.
    """

    def __init__(self, path) -> None:
        self.path = Path(path)
        try:
            self.path.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise OverwriteError(f"{self.path.name}: the directory already exists, and results are never overwritten") from error
        self._files: Dict[str, Dict[str, Any]] = {}
        self.sealed = False

    def write(self, relative: str, data: bytes) -> str:
        if self.sealed:
            raise SealedError(f"{self.path.name} is sealed")
        if not isinstance(relative, str) or not _RELATIVE.fullmatch(relative) or ".." in relative.split("/") or relative == MANIFEST_NAME:
            raise ResultError(f"not an allowed file name: {relative!r}")
        if relative in self._files:
            raise OverwriteError(f"{relative}: already written")
        target = self.path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(target, "xb") as handle:
                handle.write(data)
        except FileExistsError as error:
            raise OverwriteError(f"{relative}: the file already exists") from error
        digest = sha256_bytes(data)
        self._files[relative] = {"sha256": digest, "bytes": len(data)}
        return digest

    def write_json(self, relative: str, value: Any) -> str:
        return self.write(relative, json_bytes(value))

    def write_jsonl(self, relative: str, rows: Iterable[Any]) -> str:
        return self.write(relative, jsonl_bytes(rows))

    def seal(self, header: Mapping[str, Any]) -> Dict[str, Any]:
        """Write the manifest and close the directory. ``header`` holds identifying fields such as the status."""
        if self.sealed:
            raise SealedError(f"{self.path.name} is already sealed")
        manifest = {"format_version": FORMAT_VERSION, **dict(header), "files": dict(sorted(self._files.items()))}
        data = json_bytes(manifest)
        with open(self.path / MANIFEST_NAME, "xb") as handle:
            handle.write(data)
        self.sealed = True
        return manifest


def verify_directory(path) -> Dict[str, Any]:
    """Check a sealed directory against its manifest and return the manifest.

    Every listed file must exist with the recorded size and SHA-256, and no other file may be present.
    """
    root = Path(path)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise IntegrityError(f"{root.name}: no manifest, so the directory is incomplete or not a result")
    manifest = parse_json(manifest_path.read_bytes())
    if not isinstance(manifest, dict) or manifest.get("format_version") != FORMAT_VERSION or not isinstance(manifest.get("files"), dict):
        raise IntegrityError(f"{root.name}: unsupported or malformed manifest")
    listed = set(manifest["files"])
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {MANIFEST_NAME}
    if listed != present:
        raise IntegrityError(f"{root.name}: files differ from the manifest (missing {sorted(listed - present)}, unlisted {sorted(present - listed)})")
    for relative, entry in manifest["files"].items():
        data = (root / relative).read_bytes()
        if len(data) != entry.get("bytes") or sha256_bytes(data) != entry.get("sha256"):
            raise IntegrityError(f"{root.name}/{relative}: the file does not match its recorded checksum")
    return manifest


def manifest_sha256(path) -> str:
    return sha256_bytes((Path(path) / MANIFEST_NAME).read_bytes())


# ----------------------------------------------------------------------------- bundles and the store


@dataclass
class SeedBundle:
    """Everything one seed produced, ready to be stored.

    ``raw`` holds the lists ``updates``, ``evaluations``, ``boundaries``, ``diagnostics`` and the dictionary
    ``record``. ``reproducibility`` is the deterministic identity. ``runtime`` is machine dependent.
    """

    seed: int
    protocol: bool
    status: str
    raw: Dict[str, Any]
    reproducibility: Dict[str, Any]
    runtime: Dict[str, Any]
    failure: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.status not in ("complete", "failed"):
            raise ResultError(f"a bundle status must be 'complete' or 'failed', found {self.status!r}")
        if self.status == "failed" and not self.failure:
            raise ResultError("a failed bundle needs a failure report")
        for key in ("updates", "evaluations", "boundaries", "diagnostics", "record"):
            if key not in self.raw:
                raise ResultError(f"the raw data lacks {key!r}")

    def metric_input(self) -> Dict[str, Any]:
        """The flat mapping that ``compute_seed_metrics`` reads."""
        return {**self.raw["record"], "updates": self.raw["updates"], "evaluations": self.raw["evaluations"],
                "boundaries": self.raw["boundaries"], "diagnostics": self.raw["diagnostics"]}

    def digest(self) -> str:
        """SHA-256 of the canonical raw measurements. Runtime and machine metadata are not part of it."""
        return sha256_bytes(json_bytes(self.raw, indent=None))


@dataclass
class LoadedSeed:
    seed: int
    status: str
    result_class: str
    path: Path
    manifest_sha256: str
    reproducibility: Dict[str, Any]
    failure: Optional[Dict[str, Any]] = None
    summary: Optional[Dict[str, Any]] = None
    tables: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)


def default_results_root(protocol: bool, *, repo_root, work_root) -> Path:
    """Protocol results go to the tracked results folder. Synthetic results go to the work root, outside the repository."""
    if protocol:
        return Path(repo_root) / "experiments" / "CC-001" / "results"
    return Path(work_root) / "synthetic_results"


class ResultStore:
    """One run's directory: ``<results_root>/<protocol|synthetic>/<run_id>``."""

    def __init__(self, results_root, *, protocol: bool, run_id: str, tracked_results_dir=TRACKED_RESULTS_DIR) -> None:
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise ResultError(f"run_id must be 1 to 64 letters, digits, '.', '_' or '-', and start with a letter or digit, found {run_id!r}")
        self.protocol = bool(protocol)
        self.result_class = RESULT_CLASSES[self.protocol]
        self.run_id = run_id
        root = Path(results_root).resolve()
        if not self.protocol and tracked_results_dir is not None:
            tracked = Path(tracked_results_dir).resolve()
            if root == tracked or tracked in root.parents:
                raise ResultError("synthetic results must not be written inside the tracked results folder")
        self.root = root
        self.run_dir = root / self.result_class / run_id

    def seed_path(self, seed: int) -> Path:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ResultError(f"a seed must be a non-negative integer, found {seed!r}")
        return self.run_dir / f"seed_{seed}"

    def open_run(self, *, config_sha256: str, protocol_revision: int, required_seeds: Sequence[int], experiment: str = "CC-001A") -> Dict[str, Any]:
        """Create ``run.json`` for a new run, or confirm that an existing run has the same identity."""
        expected = {
            "format_version": FORMAT_VERSION, "kind": "run", "experiment": experiment, "protocol_revision": protocol_revision,
            "result_class": self.result_class, "protocol": self.protocol, "scientific_evidence": self.protocol,
            "run_id": self.run_id, "config_sha256": config_sha256, "required_seeds": list(required_seeds),
            "label": ("Protocol run. Validation data only." if self.protocol else
                      "Synthetic fixture output. It is not a result of the experiment and is never evidence."),
        }
        path = self.run_dir / RUN_FILE
        if path.exists():
            existing = parse_json(path.read_bytes())
            if existing != json.loads(json_bytes(expected)):
                raise ResultError(f"run {self.run_id} exists with a different identity (configuration, seeds, or protocol flag)")
            return existing
        self.run_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "xb") as handle:
                handle.write(json_bytes(expected))
        except FileExistsError as error:
            raise OverwriteError("run.json already exists") from error
        return expected

    def seed_state(self, seed: int) -> str:
        """``absent``, ``incomplete`` (no manifest), ``complete``, or ``failed``. A sealed directory is verified."""
        path = self.seed_path(seed)
        if not path.exists():
            return "absent"
        if not (path / MANIFEST_NAME).is_file():
            return "incomplete"
        return verify_directory(path)["status"]

    def check_class(self, bundle: SeedBundle) -> None:
        if bundle.protocol != self.protocol:
            raise ResultError(
                f"a {RESULT_CLASSES[bundle.protocol]} result cannot be written to the {self.result_class} store; "
                "protocol and synthetic results are kept apart")

    def write_seed(self, bundle: SeedBundle, analysis: AnalysisConfig) -> Path:
        """Write and seal one seed. The seed's directory must not exist. Nothing is overwritten."""
        self.check_class(bundle)
        directory_path = self.seed_path(bundle.seed)
        if directory_path.exists():
            raise OverwriteError(
                f"seed {bundle.seed} already has a directory in run {self.run_id}. Completed output is never overwritten. "
                "An incomplete directory must be inspected and removed by hand before the seed is run again.")
        status, failure, metrics = bundle.status, bundle.failure, None
        if status == "complete":
            try:
                metrics = compute_seed_metrics(bundle.metric_input(), analysis)
            except MetricError as error:
                status = "failed"
                failure = {"type": type(error).__name__, "message": scrub_text(str(error)), "context": {"stage": "metrics"}}
        digest = bundle.digest()
        label = {"result_class": self.result_class, "protocol": self.protocol, "scientific_evidence": self.protocol}
        # Everything is serialized before the directory is created, so a value that cannot be written
        # (such as a non-finite number) fails here and leaves no half-written directory behind.
        files: List[Tuple[str, bytes]] = []
        for name in ("updates", "evaluations", "boundaries", "diagnostics"):
            files.append((f"raw/{name}.jsonl", jsonl_bytes(bundle.raw[name])))
        files.append(("raw/seed_record.json", json_bytes(bundle.raw["record"])))
        if metrics is not None:
            files.extend(self._table_files(metrics))
        reproducibility = {**bundle.reproducibility, "format_version": FORMAT_VERSION, "seed": bundle.seed, "status": status,
                           **label, "scientific_digest": digest}
        files.append(("metadata/reproducibility.json", json_bytes(reproducibility)))
        files.append(("metadata/runtime.json", json_bytes({"format_version": FORMAT_VERSION, "seed": bundle.seed, **label, **bundle.runtime})))
        if status == "failed":
            files.append(("failure.json", json_bytes({"format_version": FORMAT_VERSION, "seed": bundle.seed, **label, "failure": failure})))
        header = {"kind": "seed", "seed": bundle.seed, "status": status, **label, "scientific_digest": digest}
        json_bytes(header)
        directory = SealedDirectory(directory_path)
        for relative, data in files:
            directory.write(relative, data)
        directory.seal(header)
        return directory_path

    def _table_files(self, metrics: SeedMetrics) -> List[Tuple[str, bytes]]:
        files: List[Tuple[str, bytes]] = []
        for name, rows in metrics.tables.items():
            check_table_rows(name, rows)
            columns = list(TABLE_COLUMNS[name])
            document = {"table": name, "columns": columns, "derived_from": list(TABLE_SOURCES[name]), "rows": rows}
            files.append((f"processed/{name}.json", json_bytes(document)))
            files.append((f"processed/{name}.csv", csv_bytes(rows, columns)))
        files.append(("processed/seed_summary.json", json_bytes(metrics.summary)))
        return files

    def load_seed(self, seed: int) -> LoadedSeed:
        return load_seed_directory(self.seed_path(seed))


def load_seed_directory(path) -> LoadedSeed:
    """Verify a sealed seed directory and read it back. A failed seed has no tables."""
    root = Path(path)
    manifest = verify_directory(root)
    if manifest.get("kind") != "seed":
        raise IntegrityError(f"{root.name}: not a seed directory")
    reproducibility = parse_json((root / "metadata" / "reproducibility.json").read_bytes())
    loaded = LoadedSeed(seed=manifest["seed"], status=manifest["status"], result_class=manifest["result_class"], path=root,
                        manifest_sha256=manifest_sha256(root), reproducibility=reproducibility)
    if manifest["status"] == "failed":
        loaded.failure = parse_json((root / "failure.json").read_bytes())["failure"]
        return loaded
    loaded.summary = decode_tree(parse_json((root / "processed" / "seed_summary.json").read_bytes()))
    for name in TABLE_COLUMNS:
        document = parse_json((root / "processed" / f"{name}.json").read_bytes())
        if document.get("table") != name or document.get("columns") != list(TABLE_COLUMNS[name]):
            raise IntegrityError(f"{root.name}: table {name} does not match the schema")
        check_table_rows(name, document["rows"])
        loaded.tables[name] = document["rows"]
    return loaded
