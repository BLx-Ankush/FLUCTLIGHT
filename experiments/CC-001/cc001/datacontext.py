"""Connect the Stage 1 dataset utilities to the models.

``DataContext`` holds one seed's view of the data: the stored ``uint8`` images and
labels, the training and validation subsets, the diagnostic probe, and the seed's
eight permutations. It turns minibatch indices into CPU tensors. It does not copy
the dataset for each task: a permutation is applied to the rows of one batch at a
time.

Only the official training pool can enter a context. Nothing here can read the
locked test split. Validation and probe examples cannot enter a training batch.
"""

from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np
import torch

from .batches import MinibatchStream, make_inputs, make_stream
from .config import Stage1Config
from .failures import BatchValidationError, ConfigurationInconsistencyError, DatasetIsolationError
from .mnist import TrainingData
from .permutations import PermutationSet
from .splits import ProbeResult, SplitResult

EVALUATION_CHUNK = 500


def prepare_batch(
    images: np.ndarray,
    labels: np.ndarray,
    indices,
    permutation: np.ndarray,
    *,
    input_dim: int,
    num_classes: int,
    batch_size: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather, permute, and scale one batch, and return CPU tensors.

    Inputs are ``float32`` in [0, 1] with shape (batch, input_dim). Labels are
    ``int64`` class indices with shape (batch,). The stored arrays are not changed.
    """
    index = np.asarray(indices)
    if index.ndim != 1 or index.size == 0 or not np.issubdtype(index.dtype, np.integer):
        raise BatchValidationError(
            "batch indices must be a non-empty one-dimensional integer array",
            {"shape": tuple(index.shape), "dtype": str(index.dtype)},
        )
    if batch_size is not None and index.size != batch_size:
        raise BatchValidationError(f"batch must hold {batch_size} examples, found {index.size}")
    if int(index.min()) < 0 or int(index.max()) >= images.shape[0]:
        raise BatchValidationError(
            f"batch index outside the dataset of {images.shape[0]} examples",
            {"min_index": int(index.min()), "max_index": int(index.max())},
        )
    order = np.asarray(permutation)
    if order.shape != (input_dim,) or not np.array_equal(np.sort(order), np.arange(input_dim)):
        raise BatchValidationError(f"the permutation must be a bijection of {input_dim} positions")
    pixels = make_inputs(images, index, order)
    if pixels.shape != (index.size, input_dim) or pixels.dtype != np.float32:
        raise BatchValidationError(
            "inputs must be float32 with shape (batch, input_dim)",
            {"shape": tuple(pixels.shape), "dtype": str(pixels.dtype)},
        )
    if float(pixels.min()) < 0.0 or float(pixels.max()) > 1.0:
        raise BatchValidationError("scaled pixel values must lie in [0, 1]")
    targets = np.asarray(labels)[index].astype(np.int64)
    if int(targets.min()) < 0 or int(targets.max()) >= num_classes:
        raise BatchValidationError(
            f"labels must lie in [0, {num_classes - 1}]",
            {"min_label": int(targets.min()), "max_label": int(targets.max())},
        )
    return torch.from_numpy(pixels), torch.from_numpy(targets)


class DataContext:
    """One seed's data, ready to feed models."""

    def __init__(
        self,
        cfg: Stage1Config,
        data: TrainingData,
        split: SplitResult,
        probe: ProbeResult,
        permutations: PermutationSet,
        *,
        strict_protocol_sizes: bool = True,
    ) -> None:
        if not isinstance(data, TrainingData):
            raise ConfigurationInconsistencyError("data must be the TrainingData of the official training pool")
        images, labels = data.images, data.labels
        if images.ndim != 2 or images.shape[1] != cfg.input_dim or images.dtype != np.uint8:
            raise ConfigurationInconsistencyError(
                "images must be a uint8 array of shape (count, input_dim)",
                {"shape": tuple(images.shape), "dtype": str(images.dtype)},
            )
        if labels.shape != (images.shape[0],):
            raise ConfigurationInconsistencyError("labels and images disagree on the number of examples")
        if permutations.seed not in cfg.experimental_seeds and permutations.seed != cfg.smoke.seed:
            raise ConfigurationInconsistencyError(
                f"seed {permutations.seed} is neither an experimental seed nor the smoke seed"
            )
        if permutations.permutations.shape != (cfg.task_count, cfg.input_dim):
            raise ConfigurationInconsistencyError("the permutation set does not match the configured task count")
        pool = images.shape[0]
        for name, indices in (("train", split.train_indices), ("validation", split.validation_indices), ("probe", probe.dataset_indices)):
            if indices.size == 0 or int(indices.min()) < 0 or int(indices.max()) >= pool:
                raise DatasetIsolationError(f"{name} indices fall outside the dataset", {"pool": pool})
        if np.intersect1d(split.train_indices, split.validation_indices).size:
            raise DatasetIsolationError("training and validation indices overlap")
        if not np.isin(probe.dataset_indices, split.validation_indices).all():
            raise DatasetIsolationError("the probe must lie inside the validation subset")
        if cfg.batch_size > split.train_indices.size:
            raise ConfigurationInconsistencyError("the training subset is smaller than one batch")
        if strict_protocol_sizes:
            expected = (cfg.idx.train_count, cfg.train_size, cfg.validation_size, cfg.probe_size)
            found = (pool, split.train_indices.size, split.validation_indices.size, probe.dataset_indices.size)
            if expected != found:
                raise ConfigurationInconsistencyError(
                    "data sizes differ from the frozen protocol", {"expected": expected, "found": found}
                )
        self.cfg = cfg
        self.seed = permutations.seed
        self.images = images
        self.labels = labels
        self.split = split
        self.probe = probe
        self.permutations = permutations
        self.protocol_sizes = bool(strict_protocol_sizes)
        self._train_mask = np.zeros(pool, dtype=bool)
        self._train_mask[split.train_indices] = True
        self._validation_mask = np.zeros(pool, dtype=bool)
        self._validation_mask[split.validation_indices] = True

    @property
    def validation_size(self) -> int:
        return int(self.split.validation_indices.size)

    def permutation(self, task_index: int) -> np.ndarray:
        if isinstance(task_index, bool) or not isinstance(task_index, (int, np.integer)) or not 0 <= task_index < self.cfg.task_count:
            raise BatchValidationError(f"task index must be an integer from 0 to {self.cfg.task_count - 1}", {"task_index": task_index})
        return self.permutations.for_task(int(task_index))

    def stream(self, phase: str, task_index: int) -> MinibatchStream:
        """A fresh minibatch stream for a phase and a phase-local task index. It draws training indices only."""
        return make_stream(self.cfg, self.split, phase, self.seed, task_index)

    def train_batch(self, indices, task_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """A training batch for a task. The indices must all belong to the training subset."""
        index = np.asarray(indices)
        if index.ndim == 1 and index.size and np.issubdtype(index.dtype, np.integer) and int(index.min()) >= 0 and int(index.max()) < self.images.shape[0]:
            if self._validation_mask[index].any():
                raise DatasetIsolationError(
                    "a training batch contains validation examples", {"task_index": task_index, "seed": self.seed}
                )
            if not self._train_mask[index].all():
                raise DatasetIsolationError(
                    "a training batch contains examples outside the training subset", {"task_index": task_index, "seed": self.seed}
                )
        return prepare_batch(
            self.images, self.labels, index, self.permutation(task_index),
            input_dim=self.cfg.input_dim, num_classes=self.cfg.num_classes, batch_size=self.cfg.batch_size,
        )

    def validation_chunks(self, task_index: int, chunk_size: int = EVALUATION_CHUNK) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Validation inputs and labels for a task, in bounded chunks."""
        indices = self.split.validation_indices
        perm = self.permutation(task_index)
        for start in range(0, indices.size, chunk_size):
            yield prepare_batch(
                self.images, self.labels, indices[start : start + chunk_size], perm,
                input_dim=self.cfg.input_dim, num_classes=self.cfg.num_classes,
            )

    def probe_inputs(self) -> torch.Tensor:
        """The diagnostic probe through the seed's third source-task permutation.

        An extension point for the Stage 5 diagnostics. It computes no diagnostic.
        """
        perm = self.permutation(self.cfg.probe_permutation_task_index)
        inputs, _ = prepare_batch(
            self.images, self.labels, self.probe.dataset_indices, perm,
            input_dim=self.cfg.input_dim, num_classes=self.cfg.num_classes,
        )
        return inputs
