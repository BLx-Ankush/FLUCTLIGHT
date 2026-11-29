"""Synthetic fixtures for the Stage 4 tests. Import only after ``support.require_memory_for_torch()``.

The synthetic pool is small and made of random pixels. The frozen configuration is used
unchanged. Only the update budget is reduced, through an explicit non-protocol budget object.
"""

import numpy as np

import support
from cc001.datacontext import DataContext
from cc001.mnist import TrainingData
from cc001.permutations import generate_permutation_set
from cc001.pipeline import SeedPipeline
from cc001.rng import make_generator
from cc001.splits import make_split, select_probe
from cc001.train import PipelineBudget

POOL, TRAIN, VALIDATION, PROBE_PER_CLASS = 600, 300, 100, 5
SOURCE_UPDATES, ADAPTATION_UPDATES, CURVE = 4, 5, (0, 1, 3, 5)


def synthetic_data(cfg, seed):
    rng = np.random.default_rng(12345)
    images = rng.integers(0, 256, size=(POOL, cfg.input_dim), dtype=np.uint8)
    labels = (np.arange(POOL) % cfg.num_classes).astype(np.uint8)
    split = make_split(labels, TRAIN, VALIDATION, make_generator(cfg.stream("dataset_split").entropy()), cfg.num_classes)
    probe = select_probe(labels, split.validation_indices, PROBE_PER_CLASS,
                         make_generator(cfg.stream("probe_selection").entropy()), cfg.num_classes)
    permutations = generate_permutation_set(seed, cfg.stream("permutation"), cfg.task_count, cfg.input_dim)
    training = TrainingData(images=images, labels=labels, class_counts=tuple([POOL // cfg.num_classes] * cfg.num_classes))
    return DataContext(cfg, training, split, probe, permutations, strict_protocol_sizes=False)


def reduced_budget(cfg):
    return PipelineBudget.reduced(cfg, SOURCE_UPDATES, ADAPTATION_UPDATES, CURVE)


def make_pipeline(cfg=None, seed=42, **kwargs):
    cfg = cfg or support.make_config()
    kwargs.setdefault("free_memory_fn", lambda: None)
    return SeedPipeline(cfg, synthetic_data(cfg, seed), reduced_budget(cfg), **kwargs)
