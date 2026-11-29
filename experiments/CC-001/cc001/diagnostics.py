"""Probe diagnostics measured at the pipeline's boundaries: dead ReLU fraction and activation effective rank.

``DiagnosticObserver`` plugs into the Stage 4 pipeline through ``PipelineObserver.on_boundary``. At the
pre-adaptation boundary and at the end of each adaptation task it passes the seed's fixed probe through the
model and records, for every hidden layer, the dead-unit count and the effective rank.

The observer only reads. It runs the model in inference mode on a fixed input, changes no parameter,
buffer, or optimizer state, draws no random number, and puts every module back into the training mode it
had. The pipeline additionally compares the model's checksum before and after the hook.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List

import numpy as np
import torch
from torch import nn

from .activation_metrics import DeadUnitAccumulator, effective_rank
from .config import Stage1Config
from .datacontext import DataContext
from .failures import ConfigurationInconsistencyError
from .metrics import MetricError
from .pipeline import PipelineObserver
from .records import BoundaryRecord

DIAGNOSTIC_KINDS = ("pre_adaptation", "adaptation_task_end")
DEFAULT_CHUNK_SIZE = 100


def probe_digest(inputs: torch.Tensor) -> str:
    """SHA-256 of the probe inputs as little-endian float32 in C order."""
    array = np.ascontiguousarray(inputs.detach().cpu().numpy(), dtype="<f4")
    return hashlib.sha256(array.tobytes()).hexdigest()


def moment_name(record: BoundaryRecord) -> str:
    """The configured diagnostic moment: ``pre_adaptation`` or ``end_of_adaptation_task_k``."""
    return "pre_adaptation" if record.kind == "pre_adaptation" else f"end_of_{record.boundary}"


class DiagnosticObserver(PipelineObserver):
    """Measure the fixed probe at each diagnostic moment, for every model.

    ``records`` holds one dictionary per (model, moment, hidden layer), in the order measured. The probe is
    the seed's fixed 500 validation examples through its third source-task permutation, so it is identical
    for every model and moment. Its SHA-256 is stored on every record as proof.
    """

    def __init__(self, cfg: Stage1Config, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ConfigurationInconsistencyError(f"the probe chunk size must be a positive integer, found {chunk_size!r}")
        self.cfg = cfg
        self.chunk_size = chunk_size
        self.records: List[Dict[str, Any]] = []
        self._measured = set()

    def on_boundary(self, record: BoundaryRecord, model: nn.Module, data: DataContext) -> None:
        if record.kind not in DIAGNOSTIC_KINDS:
            return
        key = (record.model, record.boundary)
        if key in self._measured:
            raise ConfigurationInconsistencyError("a diagnostic moment was measured twice", {"model": record.model, "boundary": record.boundary})
        self._measured.add(key)
        self.records.extend(self.measure(record, model, data))

    def measure(self, record: BoundaryRecord, model: nn.Module, data: DataContext) -> List[Dict[str, Any]]:
        """Diagnostic records of one model state. The model is left exactly as it was found."""
        probe = data.probe_inputs()
        examples = int(probe.shape[0])
        digest = probe_digest(probe)
        training_flags = {module: module.training for module in model.modules()}
        try:
            model.eval()
            with torch.inference_mode():
                dead: List[DeadUnitAccumulator] = []
                collected: List[List[np.ndarray]] = []
                for start in range(0, examples, self.chunk_size):
                    hidden = model.hidden_activations(probe[start:start + self.chunk_size])
                    if not dead:
                        dead = [DeadUnitAccumulator(int(layer.shape[1])) for layer in hidden]
                        collected = [[] for _ in hidden]
                    for position, layer in enumerate(hidden):
                        values = layer.numpy()
                        dead[position].update(values)
                        collected[position].append(values.astype(np.float64))
        finally:
            for module, flag in training_flags.items():
                module.training = flag
        analysis = self.cfg.analysis
        results: List[Dict[str, Any]] = []
        for position, chunks in enumerate(collected):
            matrix = np.concatenate(chunks, axis=0)
            if matrix.shape[0] != examples or dead[position].examples != examples:
                raise MetricError("the probe was not covered exactly once")
            direct = int((matrix == 0).all(axis=0).sum())
            if direct != dead[position].dead_units:
                raise MetricError(f"the chunked dead-unit count ({dead[position].dead_units}) differs from the direct count ({direct})")
            rank = effective_rank(matrix, zero_tolerance=analysis.effective_rank_zero_tolerance,
                                  zero_value=analysis.effective_rank_zero_value)
            results.append({
                "event": record.event, "seed": record.seed, "model": record.model, "boundary": record.boundary,
                "boundary_kind": record.kind, "moment": moment_name(record), "total_update": record.total_update,
                "state_sha256": record.state_sha256, "probe_sha256": digest, "probe_examples": examples,
                "probe_task_index": self.cfg.probe_permutation_task_index, "layer": position + 1,
                "width": dead[position].width, "dead_units": dead[position].dead_units,
                "dead_fraction": dead[position].dead_fraction, "effective_rank": rank.effective_rank,
                "normalized_effective_rank": rank.normalized, "zero_matrix": rank.zero_matrix,
                "singular_value_sum": rank.singular_value_sum,
            })
        if not results:
            raise MetricError("the model has no hidden layer to measure")
        return results
