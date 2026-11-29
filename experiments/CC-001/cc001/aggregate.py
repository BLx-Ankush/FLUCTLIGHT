"""Aggregate stored seed results into cross-seed summaries, without retraining. No PyTorch is imported.

    $env:PYTHONPATH = "experiments/CC-001"
    .\\.venv\\Scripts\\python.exe -m cc001.aggregate --run-dir <results_root>/<protocol|synthetic>/<run_id> [--name aggregate]

The command reads the sealed seed directories of one run, checks every file against its manifest,
and writes a new sealed ``<run_dir>/<name>/`` directory. It never changes an input and never overwrites
an earlier aggregate. A failed, incomplete, or absent seed is listed with its reason and is not
dropped silently. With fewer than all five seeds there is no interval: the output is descriptive.
Results of a protocol run and of a synthetic run are never mixed.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .aggregation import descriptive_statistics, paired_statistics, seed_status_report, summarize_rows
from .config import AnalysisConfig, ConfigError, load_config
from .metrics import MetricError, Undefined, row_value
from .results import (
    MANIFEST_NAME, RUN_FILE, IntegrityError, LoadedSeed, ResultError, SealedDirectory, load_seed_directory, parse_json,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"

SUMMARY_TABLES = {
    "model_metrics": ["model", "metric"],
    "task_metrics": ["model", "adaptation_task", "metric"],
    "learning_curves": ["model", "adaptation_task", "task_update"],
    "retention": ["model", "adaptation_task"],
    "forgetting_groups": ["model", "boundary", "task_group"],
    "source_accuracy": ["model"],
    "grad_norm_summary": ["model", "phase", "level", "task_index", "statistic"],
    "diagnostics_summary": ["model", "boundary", "layer", "metric"],
}

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def _read_run(run_dir: Path) -> Dict[str, Any]:
    path = run_dir / RUN_FILE
    if not path.is_file():
        raise ResultError(f"{run_dir.name}: no {RUN_FILE}; this is not a run directory")
    run = parse_json(path.read_bytes())
    for key in ("result_class", "protocol", "config_sha256", "required_seeds", "run_id", "protocol_revision"):
        if key not in run:
            raise ResultError(f"{RUN_FILE} lacks {key!r}")
    if run["result_class"] != ("protocol" if run["protocol"] else "synthetic"):
        raise ResultError(f"{RUN_FILE}: the result class and the protocol flag disagree")
    return run


def _collect(run_dir: Path, run: Mapping[str, Any]):
    complete: Dict[int, LoadedSeed] = {}
    failed: Dict[int, str] = {}
    absent: List[int] = []
    incomplete: List[int] = []
    for seed in run["required_seeds"]:
        path = run_dir / f"seed_{seed}"
        if not path.exists():
            absent.append(seed)
            continue
        if not (path / MANIFEST_NAME).is_file():
            incomplete.append(seed)
            continue
        loaded = load_seed_directory(path)
        if loaded.seed != seed or loaded.result_class != run["result_class"]:
            raise IntegrityError(f"seed_{seed}: the directory is labeled seed {loaded.seed}, class {loaded.result_class}; "
                                 f"the run is {run['result_class']}. Results of different classes are never mixed.")
        if loaded.reproducibility.get("config_sha256") != run["config_sha256"]:
            raise IntegrityError(f"seed_{seed}: its configuration checksum differs from the run's")
        if loaded.status == "failed":
            failure = loaded.failure or {}
            failed[seed] = f"{failure.get('type', 'failure')}: {failure.get('message', '')}".strip()
        else:
            complete[seed] = loaded
    unexpected = sorted(int(p.name[5:]) for p in run_dir.glob("seed_*") if p.name[5:].isdigit() and int(p.name[5:]) not in run["required_seeds"])
    return complete, failed, absent, incomplete, unexpected


def aggregate_run(run_dir, analysis: AnalysisConfig, *, name: str = "aggregate") -> Path:
    """Write ``<run_dir>/<name>/`` from the sealed seed directories of the run. Returns its path."""
    root = Path(run_dir)
    if not isinstance(name, str) or not _NAME.fullmatch(name) or name.startswith("seed_"):
        raise ResultError(f"the aggregate name must be letters, digits, '.', '_' or '-' and must not start with 'seed_', found {name!r}")
    run = _read_run(root)
    required = list(run["required_seeds"])
    complete, failed, absent, incomplete, unexpected = _collect(root, run)

    reasons: Dict[int, Undefined] = {}
    for seed in required:
        if seed in failed:
            reasons[seed] = Undefined(f"the seed failed: {failed[seed]}")
        elif seed in absent:
            reasons[seed] = Undefined("the seed has not been run")
        elif seed in incomplete:
            reasons[seed] = Undefined("the seed directory is incomplete (no manifest)")

    def seed_values(table: str, **conditions: Any) -> Dict[int, Any]:
        values: Dict[int, Any] = dict(reasons)
        for seed, loaded in complete.items():
            found = [r for r in loaded.tables[table] if all(r[k] == v for k, v in conditions.items())]
            if len(found) != 1:
                raise MetricError(f"seed {seed}: expected one {table} row for {conditions}, found {len(found)}")
            values[seed] = row_value(found[0])
        return values

    primary = paired_statistics(seed_values("paired_seed_metrics", metric="lauc", quantity="B_minus_C"), required, analysis,
                                quantity="Delta = LAUC_B - LAUC_C")
    metrics = sorted({r["metric"] for loaded in complete.values() for r in loaded.tables["paired_seed_metrics"]})
    secondary: Dict[str, Any] = {}
    for metric in metrics:
        role = next(r["role"] for loaded in complete.values() for r in loaded.tables["paired_seed_metrics"] if r["metric"] == metric)
        secondary[metric] = {
            "role": role,
            "note": "Descriptive. No inference is made from secondary metrics.",
            **{quantity: {"per_seed": {str(s): v for s, v in sorted(seed_values("paired_seed_metrics", metric=metric, quantity=quantity).items())},
                          "statistics": descriptive_statistics(seed_values("paired_seed_metrics", metric=metric, quantity=quantity), required)}
               for quantity in ("B", "C", "B_minus_C")},
        }
    comparability_rows = [{**loaded.tables["source_comparability"][0]} for _, loaded in sorted(complete.items())]
    comparability = {
        "tolerance": analysis.source_tolerance,
        "tolerance_correct_count": analysis.source_tolerance_correct_count,
        "rule": "reported only; no seed is excluded and nothing is retrained",
        "per_seed": comparability_rows,
        "n_seeds_reported": len(comparability_rows),
        "n_within_tolerance": sum(1 for r in comparability_rows if r["within_tolerance"]),
        "seeds_outside_tolerance": [r["seed"] for r in comparability_rows if not r["within_tolerance"]],
        "seeds_without_result": sorted(reasons),
    }
    summaries: Dict[str, Any] = {}
    for table, keys in SUMMARY_TABLES.items():
        rows = [row for _, loaded in sorted(complete.items()) for row in loaded.tables[table]]
        summaries[table] = summarize_rows(rows, keys, required)
    status = seed_status_report(required, sorted(complete), failed, absent + incomplete)
    status["incomplete_directories"] = sorted(incomplete)
    status["unexpected_seed_directories_ignored"] = unexpected
    status["scientific_digests"] = {str(s): loaded.reproducibility.get("scientific_digest") for s, loaded in sorted(complete.items())}
    label = {"result_class": run["result_class"], "protocol": run["protocol"], "scientific_evidence": run["protocol"],
             "run_id": run["run_id"]}

    directory = SealedDirectory(root / name)
    directory.write_json("primary_paired_lauc.json", {**label, "result": primary})
    directory.write_json("secondary_paired.json", {**label, "metrics": secondary})
    directory.write_json("source_comparability.json", {**label, **comparability})
    directory.write_json("summaries.json", {**label, "tables": summaries})
    directory.write_json("seed_status.json", {**label, **status})
    directory.write_json("inputs.json", {**label, "config_sha256": run["config_sha256"], "protocol_revision": run["protocol_revision"],
                                         "seed_manifests": {str(s): loaded.manifest_sha256 for s, loaded in sorted(complete.items())}})
    directory.seal({"kind": "aggregate", **label, "complete_seeds": sorted(complete), "interval_defined": primary["complete"]})
    return root / name


def _headline(path: Path) -> str:
    primary = parse_json((path / "primary_paired_lauc.json").read_bytes())["result"]
    lines = [f"aggregate written: {path.name}",
             f"seeds with a result: {primary['seeds_with_value']}   without: {primary['seeds_without_value']}"]
    mean = primary["mean"]
    lines.append("mean Delta: " + (f"{mean:.6f}" if isinstance(mean, float) else "undefined"))
    interval = primary["confidence_interval"]
    lines.append("descriptive interval: " + (f"[{interval['lower']:.6f}, {interval['upper']:.6f}] ({interval['position']})"
                                              if isinstance(interval["lower"], float) else "not computed (not all seeds have a result)"))
    reporting = primary["reporting"]
    for key in ("observed_direction", "direction_uncertainty", "observed_practical_magnitude", "practical_magnitude_uncertainty"):
        entry = reporting[key]
        lines.append(entry["statement"] if "statement" in entry else f"{key.replace('_', ' ')}: undefined ({entry['reason']})")
    lines.append(reporting["limits"][1])
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate stored CC-001A seed results. Reads files only; no training.")
    parser.add_argument("--run-dir", required=True, help="the run directory: <results_root>/<protocol|synthetic>/<run_id>")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to baseline.toml")
    parser.add_argument("--name", default="aggregate", help="name of the new aggregate directory (never overwritten)")
    arguments = parser.parse_args(argv)
    try:
        cfg = load_config(arguments.config)
        path = aggregate_run(arguments.run_dir, cfg.analysis, name=arguments.name)
        print(_headline(path))
    except (ConfigError, ResultError, MetricError) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
