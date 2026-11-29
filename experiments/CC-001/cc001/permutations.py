"""Deterministic pixel permutations for the eight tasks of each experimental seed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .hashing import array_sha256
from .rng import StreamSpec, make_generator

MAX_REDRAWS = 10


class PermutationError(ValueError):
    """Raised when a permutation or a permutation set is invalid."""


def validate_permutation(permutation: np.ndarray, size: int) -> None:
    """Check that a permutation is one-dimensional, bijective, and not the identity."""
    values = np.asarray(permutation)
    if values.ndim != 1 or values.shape[0] != size:
        raise PermutationError(f"a permutation must be one-dimensional with {size} entries, found shape {values.shape}")
    if not np.issubdtype(values.dtype, np.integer):
        raise PermutationError(f"a permutation must hold integers, found {values.dtype}")
    if not np.array_equal(np.sort(values), np.arange(size)):
        raise PermutationError("not bijective: the entries are not each of 0 to size - 1 exactly once")
    if np.array_equal(values, np.arange(size)):
        raise PermutationError("the identity permutation is not allowed")


def validate_permutation_set(permutations: np.ndarray, count: int, size: int) -> None:
    """Check every permutation, the number of them, and that all are pairwise distinct."""
    values = np.asarray(permutations)
    if values.ndim != 2 or values.shape != (count, size):
        raise PermutationError(f"expected a ({count}, {size}) array, found {values.shape}")
    for task_index in range(count):
        validate_permutation(values[task_index], size)
    if np.unique(values, axis=0).shape[0] != count:
        raise PermutationError("permutations are not pairwise distinct")


@dataclass(frozen=True)
class PermutationSet:
    seed: int
    permutations: np.ndarray

    def checksums(self) -> List[str]:
        return [array_sha256(p) for p in self.permutations]

    def for_task(self, task_index: int) -> np.ndarray:
        return self.permutations[task_index]


def generate_permutation_set(seed: int, stream: StreamSpec, count: int, size: int) -> PermutationSet:
    """Generate ``count`` distinct, non-identity permutations of ``size`` positions for a seed.

    Task ``t`` draws from its own stream, built from the seed and ``t`` only. If a
    draw is the identity or repeats an earlier permutation, the same generator
    draws again, so the result stays deterministic.
    """
    chosen: List[np.ndarray] = []
    for task_index in range(count):
        generator = make_generator(stream.entropy(seed, task_index))
        for _ in range(MAX_REDRAWS + 1):
            candidate = generator.permutation(size).astype(np.int32)
            if np.array_equal(candidate, np.arange(size)):
                continue
            if any(np.array_equal(candidate, earlier) for earlier in chosen):
                continue
            chosen.append(candidate)
            break
        else:
            raise PermutationError(f"seed {seed}, task {task_index}: no acceptable permutation after {MAX_REDRAWS + 1} draws")
    result = np.stack(chosen)
    validate_permutation_set(result, count, size)
    return PermutationSet(seed=seed, permutations=result)


def permutation_record(permutation_set: PermutationSet, stream: StreamSpec, source_count: int) -> Dict[str, object]:
    """A JSON-ready record of one seed's permutations, with checksums."""
    return {
        "seed": permutation_set.seed,
        "entropy_template": list(stream.template),
        "source_task_indices": list(range(source_count)),
        "adaptation_task_indices": list(range(source_count, permutation_set.permutations.shape[0])),
        "application": "x_task = x[:, perm]",
        "checksum_form": "little-endian int32, C order",
        "permutation_sha256": permutation_set.checksums(),
        "permutations": permutation_set.permutations.tolist(),
    }
