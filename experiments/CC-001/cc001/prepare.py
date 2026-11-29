"""Prepare and check the CC-001A dataset infrastructure (Stage 1).

This is dataset validation only. It does not train anything and never touches the
official test split. Without ``--download`` it makes no network request.

Run from the repository root, with the roots set on a non-system drive:

    $env:FLUCTLIGHT_DATA_ROOT = "<data directory>"
    $env:FLUCTLIGHT_WORK_ROOT = "<work directory>"
    $env:PYTHONPATH = "experiments/CC-001"
    .\\.venv\\Scripts\\python.exe -m cc001.prepare --output-dir experiments/CC-001/results/dataset --download
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from .batches import make_inputs, make_stream, sequence_sha256
from .config import Stage1Config, load_config
from .hashing import array_sha256, write_json
from .mnist import ensure_training_files, load_training_data, verify_training_files
from .permutations import generate_permutation_set, permutation_record, validate_permutation_set
from .resources import GIB, disk_free_bytes, free_physical_memory_bytes, process_memory, redirect_temp, resolve_roots
from .rng import make_generator
from .splits import make_split, select_probe, split_record

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "baseline.toml"


def _mib(value):
    return None if value is None else round(value / 2**20, 2)


def _split_and_probe(cfg: Stage1Config, labels: np.ndarray):
    split = make_split(
        labels,
        cfg.train_size,
        cfg.validation_size,
        make_generator(cfg.stream("dataset_split").entropy()),
        cfg.num_classes,
    )
    probe = select_probe(
        labels,
        split.validation_indices,
        cfg.probe_per_class,
        make_generator(cfg.stream("probe_selection").entropy()),
        cfg.num_classes,
    )
    return split, probe


def run(cfg: Stage1Config, output_dir: Path, download: bool) -> Dict[str, object]:
    checks: Dict[str, bool] = {}
    timings: Dict[str, float] = {}
    paths = redirect_temp(resolve_roots(cfg.storage))
    free_before = disk_free_bytes(paths.data_root)
    memory_before = process_memory()
    physical_before = free_physical_memory_bytes()

    started = time.perf_counter()
    if download:
        records = ensure_training_files(cfg.acquisition, paths.data_root)
    else:
        records = verify_training_files(cfg.acquisition, paths.data_root)
    timings["acquire_or_verify_seconds"] = round(time.perf_counter() - started, 3)
    checks["training files match the approved SHA-256 values"] = all(
        r.observed_sha256 == r.expected_sha256 for r in records.values()
    )

    started = time.perf_counter()
    data = load_training_data(cfg.acquisition, cfg.idx, paths.data_root)
    timings["parse_seconds"] = round(time.perf_counter() - started, 3)
    checks["IDX parse: counts, dimensions, lengths, label range"] = (
        data.images.shape == (cfg.idx.train_count, cfg.input_dim)
        and data.labels.shape == (cfg.idx.train_count,)
        and data.images.dtype == np.uint8
        and sum(data.class_counts) == cfg.idx.train_count
    )

    started = time.perf_counter()
    split, probe = _split_and_probe(cfg, data.labels)
    repeat_split, repeat_probe = _split_and_probe(cfg, data.labels)
    timings["split_seconds"] = round(time.perf_counter() - started, 3)
    checks["split sizes are exact"] = (
        split.train_indices.size == cfg.train_size and split.validation_indices.size == cfg.validation_size
    )
    checks["training and validation are disjoint"] = np.intersect1d(split.train_indices, split.validation_indices).size == 0
    checks["split is reproducible"] = split.checksums() == repeat_split.checksums() and probe.checksums() == repeat_probe.checksums()
    train_counts = split.class_counts(split.train_indices, data.labels)
    validation_counts = split.class_counts(split.validation_indices, data.labels)
    probe_counts = split.class_counts(probe.dataset_indices, data.labels)
    checks["probe is inside the validation subset"] = bool(np.isin(probe.dataset_indices, split.validation_indices).all())
    checks["probe is disjoint from training"] = np.intersect1d(probe.dataset_indices, split.train_indices).size == 0
    checks["probe is class balanced"] = all(c == cfg.probe_per_class for c in probe_counts) and probe.dataset_indices.size == cfg.probe_size
    checks["allocation matches the proportional rule"] = list(train_counts) == list(split.train_allocation) and list(validation_counts) == list(split.validation_allocation)

    output_dir.mkdir(parents=True, exist_ok=True)
    split_json = split_record(
        split, probe, data.labels, cfg.dataset_split_seed,
        cfg.stream("dataset_split").entropy(), cfg.stream("probe_selection").entropy(),
    )
    split_json["config_sha256"] = cfg.config_sha256
    split_file_sha = write_json(output_dir / "split_indices.json", split_json)

    started = time.perf_counter()
    permutation_report: Dict[str, Dict[str, object]] = {}
    batch_report: Dict[str, Dict[str, object]] = {}
    batch_ok = True
    stream_ok = True
    train_set = set(split.train_indices.tolist())
    for seed in cfg.experimental_seeds:
        first = generate_permutation_set(seed, cfg.stream("permutation"), cfg.task_count, cfg.input_dim)
        again = generate_permutation_set(seed, cfg.stream("permutation"), cfg.task_count, cfg.input_dim)
        validate_permutation_set(first.permutations, cfg.task_count, cfg.input_dim)
        record = permutation_record(first, cfg.stream("permutation"), cfg.source_count)
        record["config_sha256"] = cfg.config_sha256
        file_sha = write_json(output_dir / f"permutations_seed_{seed}.json", record)
        reloaded = json.loads((output_dir / f"permutations_seed_{seed}.json").read_text(encoding="utf-8"))
        persisted_ok = [array_sha256(np.asarray(p)) for p in reloaded["permutations"]] == first.checksums()
        permutation_report[str(seed)] = {
            "count": int(first.permutations.shape[0]),
            "bijective_distinct_non_identity": True,
            "reproducible": bool(np.array_equal(first.permutations, again.permutations)),
            "persisted_checksums_match": persisted_ok,
            "permutation_sha256": first.checksums(),
            "file_sha256": file_sha,
        }

        probe_perm = first.for_task(cfg.probe_permutation_task_index)
        probe_inputs = make_inputs(data.images, probe.dataset_indices, probe_perm)
        manual = data.images[probe.dataset_indices][:, probe_perm].astype(np.float32) / 255.0
        permutation_report[str(seed)]["probe_inputs_ok"] = bool(
            probe_inputs.dtype == np.float32 and probe_inputs.shape == (cfg.probe_size, cfg.input_dim)
            and np.array_equal(probe_inputs, manual) and 0.0 <= float(probe_inputs.min()) and float(probe_inputs.max()) <= 1.0
        )

        seed_streams: Dict[str, str] = {}
        for phase, count, budget in (
            ("source", cfg.source_count, cfg.source_updates_per_task),
            ("adaptation", cfg.adaptation_count, cfg.adaptation_updates_per_task),
        ):
            for task in range(count):
                model_one = make_stream(cfg, split, phase, seed, task)
                model_two = make_stream(cfg, split, phase, seed, task)
                first_batches = model_one.take(budget)
                second_batches = model_two.take(budget)
                same = all(np.array_equal(a, b) for a, b in zip(first_batches, second_batches))
                shaped = all(b.shape == (cfg.batch_size,) for b in first_batches)
                inside = all(set(b.tolist()) <= train_set for b in first_batches)
                no_repeat_in_pass = all(
                    np.unique(np.concatenate(first_batches[i : i + model_one.batches_per_pass])).size
                    == len(first_batches[i : i + model_one.batches_per_pass]) * cfg.batch_size
                    for i in range(0, len(first_batches) - model_one.batches_per_pass + 1, model_one.batches_per_pass)
                )
                batch_ok = batch_ok and same and shaped and inside and no_repeat_in_pass
                digest = sequence_sha256(make_stream(cfg, split, phase, seed, task), budget)
                seed_streams[f"{phase}_{task}"] = digest
                stream_ok = stream_ok and digest == sequence_sha256(make_stream(cfg, split, phase, seed, task), budget)
        batch_report[str(seed)] = {
            "updates_per_task": {"source": cfg.source_updates_per_task, "adaptation": cfg.adaptation_updates_per_task},
            "batches_per_pass": split.train_indices.size // cfg.batch_size,
            "sequence_sha256": seed_streams,
        }
    timings["permutations_and_streams_seconds"] = round(time.perf_counter() - started, 3)
    write_json(output_dir / "minibatch_sequence_checksums.json", {"config_sha256": cfg.config_sha256, "batch_size": cfg.batch_size, "seeds": batch_report})
    checks["permutations: bijective, distinct, non-identity, reproducible, persisted (all seeds)"] = all(
        r["reproducible"] and r["persisted_checksums_match"] for r in permutation_report.values()
    )
    checks["probe inputs use the third source-task permutation (all seeds)"] = all(r["probe_inputs_ok"] for r in permutation_report.values())
    checks["matched minibatch sequences, size, containment, no repeats within a pass"] = bool(batch_ok)
    checks["minibatch sequence checksums are stable"] = bool(stream_ok)

    memory_after = process_memory()
    summary: Dict[str, object] = {
        "config_sha256": cfg.config_sha256,
        "protocol_revision": cfg.revision,
        "test_split": "locked; not downloaded, parsed, or read",
        "files": {role: r.to_dict() for role, r in records.items()},
        "class_counts": {
            "pool": list(data.class_counts),
            "training": list(train_counts),
            "validation": list(validation_counts),
            "diagnostic_probe": list(probe_counts),
            "training_allocation": list(split.train_allocation),
            "validation_allocation": list(split.validation_allocation),
        },
        "index_checksums": {**split.checksums(), **probe.checksums(), "split_file_sha256": split_file_sha},
        "permutations": permutation_report,
        "timings": timings,
        "memory_mib": {
            "peak_working_set": _mib(memory_after["peak_working_set_bytes"]) if memory_after else None,
            "working_set_after": _mib(memory_after["working_set_bytes"]) if memory_after else None,
            "working_set_before": _mib(memory_before["working_set_bytes"]) if memory_before else None,
            "free_physical_before": _mib(physical_before),
            "free_physical_after": _mib(free_physical_memory_bytes()),
            "images_array": _mib(data.images.nbytes),
            "labels_array": _mib(data.labels.nbytes),
        },
        "disk": {
            "data_root_free_gib_before": round(free_before / GIB, 2),
            "data_root_free_gib_after": round(disk_free_bytes(paths.data_root) / GIB, 2),
            "downloaded_bytes": {role: r.size_bytes for role, r in records.items()},
            "temp_dir_is_under_work_root": bool(paths.temp_dir and paths.work_root in paths.temp_dir.parents),
        },
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    write_json(output_dir / "stage1_dataset_check.json", summary)
    return summary


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and check CC-001A dataset infrastructure (Stage 1).")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to baseline.toml")
    parser.add_argument("--output-dir", required=True, help="directory for the index, permutation, and check records")
    parser.add_argument("--download", action="store_true", help="download missing training files; without it, no network request is made")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    summary = run(cfg, Path(args.output_dir), args.download)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
