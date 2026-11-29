"""Deterministic stratified splits and the diagnostic probe.

Class allocation uses exact integer arithmetic. Quotas are proportional to the
class counts of the whole pool. After rounding down, the remaining units go one
each to the classes with the largest remainders, and equal remainders go to the
lower class label.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .hashing import array_sha256


class SplitError(ValueError):
    """Raised when a split or probe cannot be formed."""


def proportional_allocation(target: int, class_counts: Sequence[int]) -> List[int]:
    """Allocate ``target`` examples across classes in proportion to ``class_counts``."""
    counts = [int(c) for c in class_counts]
    if any(c < 0 for c in counts):
        raise SplitError(f"class counts must not be negative: {counts}")
    total = sum(counts)
    if total == 0:
        raise SplitError("the pool is empty")
    if isinstance(target, bool) or not isinstance(target, int) or target < 0 or target > total:
        raise SplitError(f"target must be an integer between 0 and {total}, found {target!r}")
    allocation = [target * c // total for c in counts]
    remainders = [target * c % total for c in counts]
    left = target - sum(allocation)
    order = sorted(range(len(counts)), key=lambda label: (-remainders[label], label))
    for label in order[:left]:
        allocation[label] += 1
    for label, (given, available) in enumerate(zip(allocation, counts)):
        if given > available:
            raise SplitError(f"class {label} would receive {given} of {available} available examples")
    return allocation


@dataclass(frozen=True)
class SplitResult:
    train_indices: np.ndarray
    validation_indices: np.ndarray
    pool_class_counts: Tuple[int, ...]
    train_allocation: Tuple[int, ...]
    validation_allocation: Tuple[int, ...]

    def __post_init__(self) -> None:
        if np.intersect1d(self.train_indices, self.validation_indices).size:
            raise SplitError("training and validation indices overlap")

    def class_counts(self, indices: np.ndarray, labels: np.ndarray) -> Tuple[int, ...]:
        return tuple(int(c) for c in np.bincount(labels[indices], minlength=len(self.pool_class_counts)))

    def checksums(self) -> Dict[str, str]:
        return {
            "train_indices_sha256": array_sha256(self.train_indices),
            "validation_indices_sha256": array_sha256(self.validation_indices),
        }


def make_split(
    labels: np.ndarray,
    train_size: int,
    validation_size: int,
    rng: np.random.Generator,
    num_classes: int,
) -> SplitResult:
    """Draw disjoint training and validation subsets without replacement."""
    labels = np.asarray(labels)
    pool_counts = [int(c) for c in np.bincount(labels, minlength=num_classes)]
    if len(pool_counts) != num_classes:
        raise SplitError(f"labels contain values outside 0 to {num_classes - 1}")
    train_allocation = proportional_allocation(train_size, pool_counts)
    validation_allocation = proportional_allocation(validation_size, pool_counts)
    for label in range(num_classes):
        if train_allocation[label] + validation_allocation[label] > pool_counts[label]:
            raise SplitError(
                f"class {label}: {train_allocation[label]} training + {validation_allocation[label]} validation "
                f"exceeds the {pool_counts[label]} available examples"
            )
    train_parts, validation_parts = [], []
    for label in range(num_classes):
        members = np.flatnonzero(labels == label)
        shuffled = rng.permutation(members)
        take = train_allocation[label]
        train_parts.append(shuffled[:take])
        validation_parts.append(shuffled[take : take + validation_allocation[label]])
    train_indices = np.sort(np.concatenate(train_parts)).astype(np.int64)
    validation_indices = np.sort(np.concatenate(validation_parts)).astype(np.int64)
    if train_indices.size != train_size or validation_indices.size != validation_size:
        raise SplitError("split sizes differ from the requested sizes")
    return SplitResult(
        train_indices=train_indices,
        validation_indices=validation_indices,
        pool_class_counts=tuple(pool_counts),
        train_allocation=tuple(train_allocation),
        validation_allocation=tuple(validation_allocation),
    )


@dataclass(frozen=True)
class ProbeResult:
    positions: np.ndarray
    dataset_indices: np.ndarray
    per_class: int

    def checksums(self) -> Dict[str, str]:
        return {
            "probe_positions_sha256": array_sha256(self.positions),
            "probe_dataset_indices_sha256": array_sha256(self.dataset_indices),
        }


def select_probe(
    labels: np.ndarray,
    validation_indices: np.ndarray,
    per_class: int,
    rng: np.random.Generator,
    num_classes: int,
) -> ProbeResult:
    """Choose a class-balanced probe from the validation subset."""
    validation_labels = np.asarray(labels)[validation_indices]
    chosen = []
    for label in range(num_classes):
        members = np.flatnonzero(validation_labels == label)
        if members.size < per_class:
            raise SplitError(f"class {label} has only {members.size} validation examples, fewer than {per_class}")
        chosen.append(rng.permutation(members)[:per_class])
    positions = np.sort(np.concatenate(chosen)).astype(np.int64)
    return ProbeResult(positions=positions, dataset_indices=np.asarray(validation_indices)[positions].astype(np.int64), per_class=per_class)


def split_record(split: SplitResult, probe: ProbeResult, labels: np.ndarray, split_seed: int, split_entropy, probe_entropy) -> Dict[str, object]:
    """A JSON-ready record of the split and the probe, with checksums and class counts."""
    record: Dict[str, object] = {
        "split_seed": split_seed,
        "split_entropy": list(split_entropy),
        "probe_entropy": list(probe_entropy),
        "pool_class_counts": list(split.pool_class_counts),
        "train_allocation": list(split.train_allocation),
        "validation_allocation": list(split.validation_allocation),
        "train_class_counts": list(split.class_counts(split.train_indices, labels)),
        "validation_class_counts": list(split.class_counts(split.validation_indices, labels)),
        "probe_class_counts": list(split.class_counts(probe.dataset_indices, labels)),
        "train_indices": split.train_indices.tolist(),
        "validation_indices": split.validation_indices.tolist(),
        "probe_positions": probe.positions.tolist(),
        "probe_dataset_indices": probe.dataset_indices.tolist(),
        "index_dtype_for_checksums": "little-endian int32, C order",
    }
    record.update(split.checksums())
    record.update(probe.checksums())
    return record
