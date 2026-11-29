"""Deterministic minibatch streams and input assembly.

A stream yields arrays of dataset indices drawn only from the training subset.
Its sequence depends on the experimental seed, the phase, and the task index,
and on nothing else. Any two models that build a stream with the same key
therefore receive identical minibatches.
"""

from __future__ import annotations

import hashlib
from typing import List, Sequence

import numpy as np

from .config import Stage1Config
from .rng import make_generator
from .splits import SplitResult

PHASES = ("source", "adaptation")


class BatchError(ValueError):
    """Raised for an invalid stream request."""


class MinibatchStream:
    """Shuffled minibatches over a fixed set of dataset indices.

    Each pass is a fresh shuffle from the same generator. The incomplete batch at
    the end of a pass is dropped, so every batch has exactly ``batch_size`` examples.
    """

    def __init__(self, indices: np.ndarray, batch_size: int, entropy: Sequence[int]) -> None:
        values = np.asarray(indices)
        if values.ndim != 1 or values.size == 0:
            raise BatchError("indices must be a non-empty one-dimensional array")
        if np.unique(values).size != values.size:
            raise BatchError("indices must be unique")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise BatchError(f"batch_size must be a positive integer, found {batch_size!r}")
        if batch_size > values.size:
            raise BatchError(f"batch_size {batch_size} exceeds the {values.size} available examples")
        self._indices = values
        self._batch_size = batch_size
        self._generator = make_generator(entropy)
        self._order = None
        self._position = 0
        self.batches_per_pass = values.size // batch_size
        self.passes_started = 0
        self.batches_emitted = 0

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def next_batch(self) -> np.ndarray:
        """Return the next batch of dataset indices."""
        if self._order is None or self._position >= self.batches_per_pass:
            self._order = self._generator.permutation(self._indices.size)
            self._position = 0
            self.passes_started += 1
        start = self._position * self._batch_size
        positions = self._order[start : start + self._batch_size]
        self._position += 1
        self.batches_emitted += 1
        return self._indices[positions]

    def take(self, count: int) -> List[np.ndarray]:
        return [self.next_batch() for _ in range(count)]


def stream_entropy(config: Stage1Config, phase: str, seed: int, task_index: int) -> tuple:
    """Entropy for a minibatch stream, validated against the task counts."""
    if phase == "source":
        limit, name = config.source_count, "source_minibatch"
    elif phase == "adaptation":
        limit, name = config.adaptation_count, "adaptation_minibatch"
    else:
        raise BatchError(f"phase must be one of {PHASES}, found {phase!r}")
    if seed not in config.experimental_seeds and seed != config.smoke.seed:
        raise BatchError(f"seed {seed} is neither an experimental seed nor the smoke seed")
    if isinstance(task_index, bool) or not isinstance(task_index, int) or not 0 <= task_index < limit:
        raise BatchError(f"{phase} task index must be an integer from 0 to {limit - 1}, found {task_index!r}")
    return config.stream(name).entropy(seed, task_index)


def make_stream(config: Stage1Config, split: SplitResult, phase: str, seed: int, task_index: int) -> MinibatchStream:
    """Build the stream for one task. Only training indices can enter it."""
    if np.intersect1d(split.train_indices, split.validation_indices).size:
        raise BatchError("training and validation indices overlap")
    entropy = stream_entropy(config, phase, seed, task_index)
    return MinibatchStream(split.train_indices, config.batch_size, entropy)


def sequence_sha256(stream: MinibatchStream, count: int) -> str:
    """SHA-256 of the next ``count`` batches. It advances the stream."""
    digest = hashlib.sha256()
    for _ in range(count):
        digest.update(np.ascontiguousarray(stream.next_batch(), dtype="<i4").tobytes())
    return digest.hexdigest()


def make_inputs(images: np.ndarray, indices: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """Gather, permute, and scale a batch.

    Images stay uint8 in storage. Only this batch is converted to float32 and
    divided by 255. ``permutation`` reorders pixel columns: ``x_task = x[:, perm]``.
    """
    batch = images[indices]
    return (batch[:, permutation].astype(np.float32)) / np.float32(255.0)
