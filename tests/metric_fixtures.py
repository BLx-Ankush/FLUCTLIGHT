"""Hand-built raw records for one seed, shaped exactly like the Stage 4 pipeline output. No PyTorch.

The records are synthetic and carry no scientific meaning. Accuracies come from simple formulas so that a
test can compute the expected metric by hand. Event numbers follow the pipeline's order: teacher source
training, student source training, the transition (pre-adaptation boundaries), then adaptation by model.
"""

import hashlib
import itertools

import support  # noqa: F401  (puts the package on the path)
from cc001.records import BoundaryRecord, EvaluationRecord, TrainingLedger, UpdateRecord

MODELS = "ABCD"
SOURCE_TASKS = (0, 1, 2)
ADAPTATION_TASKS = (3, 4, 5, 6, 7)
GRID = (0, 10, 25, 50, 75, 100)
SOURCE_UPDATES = 2
ADAPTATION_UPDATES = 100
FRACTIONS = (0.0, 0.3, 0.6, 0.8, 0.9, 1.0)
MODEL_OFFSET = {"A": 0.03, "B": 0.0, "C": -0.02, "D": -0.05}
SOURCE_BASE = {"A": 0.95, "B": 0.90, "C": 0.88, "D": 0.10}
WIDTHS = {"A": (256, 256), "B": (64, 64), "C": (64, 64), "D": (64, 64)}
PROBE_SHA = "p" * 64


def curve_accuracies(model, k):
    """The six curve-point accuracies of adaptation task k (1 to 5)."""
    start = 0.10 + 0.04 * k
    end = 0.85 + MODEL_OFFSET[model] - 0.01 * k
    return [round(start + (end - start) * fraction, 4) for fraction in FRACTIONS]


def default_level(model, task, boundary):
    """The accuracy of a model on a task at a boundary, or None when the task is not evaluated there."""
    if task in SOURCE_TASKS:
        base = SOURCE_BASE[model] - 0.01 * task
        if model == "D":
            return 0.10 if boundary == "pre_adaptation" else (0.10 if boundary.startswith("adaptation") else None)
        if boundary.startswith("source_task_"):
            last = int(boundary.rsplit("_", 1)[1])
            return base - 0.005 * (last - task) if task <= last else None
        if boundary == "pre_adaptation" and model == "A":
            return base - 0.005 * (2 - task)          # the teacher's state is the one after source task 2
        if boundary in ("source_end", "pre_adaptation"):
            return base
        k = int(boundary.rsplit("_", 1)[1])
        return base - 0.01 * k
    j = task - 2
    if boundary == "pre_adaptation":
        return 0.10
    if boundary.startswith("adaptation_task_"):
        k = int(boundary.rsplit("_", 1)[1])
        if k >= j:
            return curve_accuracies(model, j)[-1] - 0.01 * (k - j)
        return None
    return None


def state_sha(model, total_update):
    return hashlib.sha256(f"{model}|{total_update}".encode()).hexdigest()


class Builder:
    def __init__(self, seed, total, level, curves, diagnostics, dead, probe_sha, protocol):
        self.seed, self.total, self.level, self.curves = seed, total, level, curves
        self.with_diagnostics, self.dead, self.probe_sha, self.protocol = diagnostics, dead, probe_sha, protocol
        self.events = itertools.count()
        self.updates, self.evaluations, self.boundaries, self.diagnostics = [], [], [], []
        self.ledgers, self.totals = {}, {m: 0 for m in MODELS}

    def correct(self, accuracy):
        return round(accuracy * self.total)

    def evaluate(self, model, task, *, phase, kind, boundary, training_task, task_update, trained):
        accuracy_target = self.level_for(model, task, boundary, kind, task_update)
        correct = self.correct(accuracy_target)
        self.evaluations.append(EvaluationRecord(
            event=next(self.events), seed=self.seed, model=model, phase=phase, kind=kind, boundary=boundary,
            task_index=task, correct=correct, total=self.total, accuracy=correct / self.total,
            training_task_index=training_task, task_update=task_update, total_update=self.totals[model],
            trained_before=trained).to_dict())

    def level_for(self, model, task, boundary, kind, task_update):
        if kind == "curve_point":
            return self.curves(model, task - 2)[GRID.index(task_update)]
        return self.level(model, task, boundary)

    def update(self, model, phase, task, task_update):
        self.totals[model] += 1
        total = self.totals[model]
        self.updates.append(UpdateRecord(
            event=next(self.events), seed=self.seed, model=model, phase=phase, task_index=task, task_update=task_update,
            total_update=total, loss=1.0 / total, grad_norm=1.0 + 0.01 * total + (0.5 if (model == "B" and phase == "source") else 0.0),
            batch_sha256=f"{phase}{task}{task_update}".ljust(16, "0")[:16]).to_dict())

    def boundary(self, model, ledger, *, phase, name, kind, after_task, tasks):
        evaluation_kind = "pre_adaptation" if kind == "pre_adaptation" else "task_boundary"
        for task in tasks:
            self.evaluate(model, task, phase=phase, kind=evaluation_kind, boundary=name, training_task=after_task,
                          task_update=None, trained=ledger.has_trained(task))
        record = BoundaryRecord(
            event=next(self.events), seed=self.seed, model=model, phase=phase, boundary=name, kind=kind, after_task=after_task,
            total_update=self.totals[model], state_sha256=state_sha(model, self.totals[model]), tasks_evaluated=tuple(tasks),
            trained_tasks=ledger.trained_tasks(), source_style=ledger.source_style, optimizer_generation=1, optimizer_steps=None)
        self.boundaries.append(record.to_dict())
        if self.with_diagnostics and kind in ("pre_adaptation", "adaptation_task_end"):
            self.measure(model, record)

    def measure(self, model, record):
        event = record.event
        moment = "pre_adaptation" if record.kind == "pre_adaptation" else f"end_of_{record.boundary}"
        for layer, width in enumerate(WIDTHS[model], start=1):
            dead = self.dead(model, record.boundary, layer)
            rank = 5.0 + layer + MODEL_OFFSET[model] * 10
            self.diagnostics.append({
                "event": event, "seed": self.seed, "model": model, "boundary": record.boundary, "boundary_kind": record.kind,
                "moment": moment, "total_update": record.total_update, "state_sha256": record.state_sha256,
                "probe_sha256": self.probe_sha, "probe_examples": 500, "probe_task_index": 2, "layer": layer, "width": width,
                "dead_units": dead, "dead_fraction": dead / width, "effective_rank": rank,
                "normalized_effective_rank": rank / width, "zero_matrix": False, "singular_value_sum": 10.0})


def default_dead(model, boundary, layer):
    return layer * 2 + (len(boundary) % 3)


def make_raw(seed=42, *, total=100, protocol=False, level=default_level, curves=curve_accuracies, diagnostics=True,
             dead=default_dead, probe_sha=PROBE_SHA, models=MODELS, adaptation_tasks=5):
    """Raw records for one seed. ``total`` is the validation size, so the source predictions are 3 x total."""
    b = Builder(seed, total, level, curves, diagnostics, dead, probe_sha, protocol)
    ledgers = {m: TrainingLedger(m, {"A": "sequential", "B": "round_robin", "C": "round_robin", "D": "none"}[m]) for m in MODELS}
    # teacher: sequential source tasks, a boundary after each
    ledger = ledgers["A"]
    for task in SOURCE_TASKS:
        ledger.begin(task, "source")
        for step in range(1, SOURCE_UPDATES + 1):
            b.update("A", "source", task, step)
            ledger.add_updates(task)
        ledger.complete(task, f"source_task_{task}")
        b.boundary("A", ledger, phase="source", name=f"source_task_{task}", kind="source_task_end", after_task=task,
                   tasks=ledger.trained_tasks())
    # students B and C: round robin, one boundary at the end
    for model in ("B", "C"):
        ledger = ledgers[model]
        for task in SOURCE_TASKS:
            ledger.begin(task, "source")
        for step in range(SOURCE_UPDATES * 3):
            task = step % 3
            b.update(model, "source", task, step // 3 + 1)
            ledger.add_updates(task)
        for task in SOURCE_TASKS:
            ledger.complete(task, "source_end")
        b.boundary(model, ledger, phase="source", name="source_end", kind="source_end", after_task=None, tasks=SOURCE_TASKS)
    for model in MODELS:
        b.boundary(model, ledgers[model], phase="transition", name="pre_adaptation", kind="pre_adaptation", after_task=None,
                   tasks=tuple(range(8)))
    for model in models:
        ledger = ledgers[model]
        for k in range(1, adaptation_tasks + 1):
            task = 2 + k
            ledger.begin(task, "adaptation")
            for done in range(ADAPTATION_UPDATES + 1):
                if done in GRID:
                    b.evaluate(model, task, phase="adaptation", kind="curve_point", boundary=None, training_task=task,
                               task_update=done, trained=False)
                if done < ADAPTATION_UPDATES:
                    b.update(model, "adaptation", task, done + 1)
                    ledger.add_updates(task)
            ledger.complete(task, f"adaptation_task_{k}")
            b.boundary(model, ledger, phase="adaptation", name=f"adaptation_task_{k}", kind="adaptation_task_end",
                       after_task=task, tasks=ledger.trained_tasks())
    return {
        "seed": seed,
        "budget": {"source_updates_per_task": SOURCE_UPDATES, "adaptation_updates_per_task": ADAPTATION_UPDATES,
                   "curve_updates": list(GRID), "source_tasks": 3, "adaptation_tasks": 5, "protocol": protocol},
        "updates": b.updates, "evaluations": b.evaluations, "boundaries": b.boundaries, "diagnostics": b.diagnostics,
        "ledgers": {m: ledgers[m].to_dict() for m in MODELS},
        "update_counts": {m: {"total": b.totals[m]} for m in MODELS},
        "optimizer_steps": {}, "streams_consumed": {}, "optimizer": {},
    }


def split_raw(raw):
    """Separate a flat raw mapping into the ``raw`` dictionary of a result bundle."""
    record = {k: v for k, v in raw.items() if k not in ("updates", "evaluations", "boundaries", "diagnostics")}
    return {"updates": raw["updates"], "evaluations": raw["evaluations"], "boundaries": raw["boundaries"],
            "diagnostics": raw["diagnostics"], "record": record}
