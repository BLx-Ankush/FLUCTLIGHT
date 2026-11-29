"""Run one seed through the pipeline and package the outcome as a result bundle.

``run_seed`` runs the Stage 4 pipeline with the diagnostic observer attached and returns a complete
``SeedBundle``. A failure is raised. ``run_seed_safely`` never raises for a pipeline failure: it returns a
bundle with status ``failed`` that holds the partial raw records and a sanitized failure report, so a failed
seed is kept and reported instead of vanishing.

Neither function writes a file. ``ResultStore.write_seed`` stores a bundle. This module is the interface that
a future smoke or pilot entry point calls. It does not load data, and it never touches the locked test split.
"""

from __future__ import annotations

import datetime
import platform
import time
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import torch

from .config import TRAIN_ROLES, Stage1Config
from .datacontext import DataContext
from .diagnostics import DEFAULT_CHUNK_SIZE, DiagnosticObserver, probe_digest
from .failures import failure_report
from .models import count_trainable_parameters
from .pipeline import MIN_FREE_MEMORY_MIB, PipelineObserver, SeedPipeline, SeedResult
from .resources import free_physical_memory_bytes, process_memory
from .results import SeedBundle, scrub_text
from .train import PipelineBudget

RECORD_KEYS = ("seed", "budget", "ledgers", "update_counts", "optimizer_steps", "streams_consumed", "optimizer")


def data_identity(cfg: Stage1Config, data: DataContext) -> Dict[str, Any]:
    """Checksums that identify the data of one seed. Only training-file checksums appear: the test split stays locked."""
    return {
        "split": data.split.checksums(),
        "probe": data.probe.checksums(),
        "permutations": data.permutations.checksums(),
        "probe_input_sha256": probe_digest(data.probe_inputs()),
        "sizes": {"pool": int(data.images.shape[0]), "train": int(data.split.train_indices.size),
                  "validation": int(data.validation_size), "probe": int(data.probe.dataset_indices.size)},
        "protocol_sizes": data.protocol_sizes,
        "compressed_source_files_expected_sha256": {spec.role: spec.sha256 for spec in cfg.acquisition.files if spec.role in TRAIN_ROLES},
    }


def runtime_description(pipeline: Optional[SeedPipeline], free_bytes_at_start: Optional[int], seconds: float,
                        command: Optional[str]) -> Dict[str, Any]:
    """Machine and time dependent facts. Nothing here belongs to the deterministic scientific data."""
    memory = process_memory()
    description: Dict[str, Any] = {
        "software": {
            "python": platform.python_version(), "python_implementation": platform.python_implementation(),
            "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(), "machine": platform.machine(),
        },
        "recorded_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "wall_clock_seconds": round(seconds, 3),
        "free_physical_memory_bytes_at_start": free_bytes_at_start,
        "process_memory_bytes": memory,
        "command": command,
    }
    if pipeline is not None:
        description["threads"] = dict(pipeline.runtime)
        description["training_seconds"] = {key: {phase: round(value, 3) for phase, value in run.train_seconds.items()}
                                           for key, run in pipeline.runs.items()}
    return description


def _record(result: SeedResult) -> Dict[str, Any]:
    full = result.to_dict(include_timings=False)
    return {key: full[key] for key in RECORD_KEYS}


def _complete_bundle(cfg, data, budget, pipeline, result, diagnostics, free_bytes, started, command) -> SeedBundle:
    full = result.to_dict(include_timings=False)
    reproducibility = {
        "experiment": cfg.experiment, "protocol_revision": cfg.revision, "config_sha256": cfg.config_sha256,
        "budget": budget.to_dict(), "dataset": data_identity(cfg, data), "model_state_checksums": full["checksums"],
        "trainable_parameters": pipeline_parameters(pipeline),
    }
    raw = {"updates": full["updates"], "evaluations": full["evaluations"], "boundaries": full["boundaries"],
           "diagnostics": list(diagnostics.records), "record": _record(result)}
    return SeedBundle(result.seed, budget.protocol, "complete", raw, reproducibility,
                      runtime_description(pipeline, free_bytes, time.perf_counter() - started, command))


def pipeline_parameters(pipeline: SeedPipeline) -> Dict[str, int]:
    return {key: count_trainable_parameters(run.model) for key, run in pipeline.runs.items()}


def _failed_bundle(cfg, data, budget, pipeline, diagnostics, error, free_bytes, started, command) -> SeedBundle:
    failure = dict(pipeline.failure) if (pipeline is not None and pipeline.failure) else failure_report(error)
    failure["message"] = scrub_text(str(failure.get("message", "")))
    updates = [r.to_dict() for r in pipeline.updates] if pipeline is not None else []
    evaluations = [r.to_dict() for r in pipeline.evaluations] if pipeline is not None else []
    boundaries = [r.to_dict() for r in pipeline.boundaries] if pipeline is not None else []
    record: Dict[str, Any] = {"seed": data.seed, "budget": budget.to_dict()}
    reproducibility: Dict[str, Any] = {
        "experiment": cfg.experiment, "protocol_revision": cfg.revision, "config_sha256": cfg.config_sha256,
        "budget": budget.to_dict(), "dataset": data_identity(cfg, data),
    }
    if pipeline is not None:
        record.update(ledgers={key: run.ledger.to_dict() for key, run in pipeline.runs.items()},
                      streams_consumed=dict(pipeline.streams_consumed), optimizer=dict(pipeline.optimizer_description),
                      completed_phase=pipeline.completed_phase)
        reproducibility["model_state_checksums_so_far"] = dict(pipeline.checksums)
    raw = {"updates": updates, "evaluations": evaluations, "boundaries": boundaries,
           "diagnostics": list(diagnostics.records), "record": record}
    return SeedBundle(data.seed, budget.protocol, "failed", raw, reproducibility,
                      runtime_description(pipeline, free_bytes, time.perf_counter() - started, command), failure)


def _run(cfg: Stage1Config, data: DataContext, budget: PipelineBudget, *, observers: Sequence[PipelineObserver],
         min_free_memory_mib: int, free_memory_fn: Optional[Callable[[], Optional[int]]], chunk_size: int,
         command: Optional[str], safe: bool) -> SeedBundle:
    started = time.perf_counter()
    free_bytes = free_physical_memory_bytes()
    diagnostics = DiagnosticObserver(cfg, chunk_size=chunk_size)
    pipeline: Optional[SeedPipeline] = None
    try:
        pipeline = SeedPipeline(cfg, data, budget, observers=[diagnostics, *observers],
                                min_free_memory_mib=min_free_memory_mib, free_memory_fn=free_memory_fn)
        result = pipeline.run()
        return _complete_bundle(cfg, data, budget, pipeline, result, diagnostics, free_bytes, started, command)
    except Exception as error:
        if not safe:
            raise
        return _failed_bundle(cfg, data, budget, pipeline, diagnostics, error, free_bytes, started, command)


def run_seed(cfg: Stage1Config, data: DataContext, budget: PipelineBudget, *, observers: Sequence[PipelineObserver] = (),
             min_free_memory_mib: int = MIN_FREE_MEMORY_MIB, free_memory_fn: Optional[Callable[[], Optional[int]]] = None,
             chunk_size: int = DEFAULT_CHUNK_SIZE, command: Optional[str] = None) -> SeedBundle:
    """Run one seed and return its complete bundle. Any failure is raised."""
    return _run(cfg, data, budget, observers=observers, min_free_memory_mib=min_free_memory_mib, free_memory_fn=free_memory_fn,
                chunk_size=chunk_size, command=command, safe=False)


def run_seed_safely(cfg: Stage1Config, data: DataContext, budget: PipelineBudget, *, observers: Sequence[PipelineObserver] = (),
                    min_free_memory_mib: int = MIN_FREE_MEMORY_MIB, free_memory_fn: Optional[Callable[[], Optional[int]]] = None,
                    chunk_size: int = DEFAULT_CHUNK_SIZE, command: Optional[str] = None) -> SeedBundle:
    """Run one seed and always return a bundle: complete, or failed with the partial records and a failure report."""
    return _run(cfg, data, budget, observers=observers, min_free_memory_mib=min_free_memory_mib, free_memory_fn=free_memory_fn,
                chunk_size=chunk_size, command=command, safe=True)
