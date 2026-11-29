"""Helpers that build seed bundles and runs from the hand-made raw records. No PyTorch."""

from pathlib import Path

import support
from cc001.results import ResultStore, SeedBundle
from metric_fixtures import curve_accuracies, make_raw, split_raw

CFG = support.make_config()
ANALYSIS = CFG.analysis
SEEDS = CFG.experimental_seeds
WEIGHTS = (0.05, 0.125, 0.2, 0.25, 0.25, 0.125)


def varied_curves(seed, bump_per_seed=0.01):
    """Curves in which model B improves a little with the seed number, so the paired differences differ by seed."""
    bump = bump_per_seed * (seed - 42)

    def curves(model, k):
        values = curve_accuracies(model, k)
        if model == "B":
            return [round(v + bump * (i / 5), 4) for i, v in enumerate(values)]
        return values

    return curves


def reference_delta(seed, total, bump_per_seed=0.01):
    """The paired difference computed straight from the weights table, without the library."""
    curves = varied_curves(seed, bump_per_seed)

    def lauc(model):
        per_task = []
        for k in range(1, 6):
            accuracy = [round(a * total) / total for a in curves(model, k)]
            per_task.append(sum(w * a for w, a in zip(WEIGHTS, accuracy)))
        return sum(per_task) / 5

    return lauc("B") - lauc("C")


def make_bundle(seed=42, *, protocol=False, status="complete", failure=None, bump_per_seed=0.01, **kwargs):
    total = 2000 if protocol else 100
    raw = make_raw(seed, total=total, protocol=protocol, curves=varied_curves(seed, bump_per_seed), **kwargs)
    reproducibility = {"experiment": "CC-001A", "protocol_revision": 2, "config_sha256": CFG.config_sha256, "budget": raw["budget"]}
    runtime = {"software": {"python": "x"}, "timings_seconds": {}}
    return SeedBundle(seed, protocol, status, split_raw(raw), reproducibility, runtime, failure)


def failed_bundle(seed, *, protocol=False):
    bundle = make_bundle(seed, protocol=protocol)
    return SeedBundle(seed, protocol, "failed", bundle.raw, bundle.reproducibility, bundle.runtime,
                      {"type": "ResourceFailure", "message": "only 900 MiB free", "context": {"seed": seed}})


class RunFixture:
    """A temporary results root with a store for one run."""

    def __init__(self, *, protocol=False, run_id="test-run", seeds=SEEDS):
        self._directory = support.scratch_dir()
        self.root = Path(self._directory.name)
        self.store = ResultStore(self.root, protocol=protocol, run_id=run_id)
        self.store.open_run(config_sha256=CFG.config_sha256, protocol_revision=2, required_seeds=seeds)
        self.protocol = protocol

    def add(self, seed, **kwargs):
        return self.store.write_seed(make_bundle(seed, protocol=self.protocol, **kwargs), ANALYSIS)

    def add_all(self, seeds=SEEDS):
        for seed in seeds:
            self.add(seed)

    def cleanup(self):
        self._directory.cleanup()

    @property
    def run_dir(self):
        return self.store.run_dir
