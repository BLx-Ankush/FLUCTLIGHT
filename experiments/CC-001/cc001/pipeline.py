"""Stage 4 orchestration: source training, the adaptation transition, and sequential adaptation.

One ``SeedPipeline`` runs one experimental seed through four phases, in this order:

1. ``train_teacher_source``  Model A trains on source tasks 0, 1, 2 in order, then is frozen.
2. ``train_student_source``  Models B and C train on the same round-robin stream. B uses the
                             distillation loss, C uses cross-entropy. Model D is not touched.
3. ``transition_to_adaptation``  Pre-adaptation evaluation, the teacher is unfrozen, and every
                             model receives a new optimizer. No weights change.
4. ``adapt``                 A, B, C, and D each train on the five adaptation tasks, one model at a
                             time, with cross-entropy only.

Models are trained one after another. Any failure stops the run and is reported with a short,
sanitized context. Nothing is retried, and no hyperparameter changes. The pipeline writes no files.
Records stay in memory until a later stage stores them.
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import time
import weakref
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

from .config import Stage1Config
from .datacontext import DataContext
from .evaluation import evaluate_accuracy
from .failures import (
    ConfigurationInconsistencyError, ObserverMutationError, PhaseOrderError, PipelineError,
    ResourceFailure, TeacherMutationError, UpdateCountError, failure_report,
)
from .hashing import canonical_json
from .losses import configured_distillation_loss, cross_entropy_loss, infer_teacher_logits
from .models import build_seed_models, freeze, is_frozen, state_sha256
from .optimizers import (
    build_optimizer, describe_optimizer, state_is_empty, uniform_step_count, verify_independent,
)
from .records import BoundaryRecord, EvaluationRecord, TrainingLedger, UpdateRecord
from .resources import free_physical_memory_bytes
from .train import PipelineBudget, batch_digest, training_step, unfreeze_model

MIN_FREE_MEMORY_MIB = 1024
MODEL_ORDER = ("A", "B", "C", "D")
PHASE_SEQUENCE = ("created", "teacher_source", "student_source", "transition", "adaptation")


class PipelineObserver:
    """Extension points for the Stage 5 metrics and diagnostics. Every hook does nothing by default.

    An observer must not change a model. After each boundary hook the pipeline compares the
    model's checksum and raises ``ObserverMutationError`` if it changed.
    """

    def on_update(self, record: UpdateRecord) -> None:
        pass

    def on_evaluation(self, record: EvaluationRecord) -> None:
        pass

    def on_boundary(self, record: BoundaryRecord, model: nn.Module, data: DataContext) -> None:
        pass


def configure_runtime(cfg: Stage1Config) -> Dict[str, object]:
    """Apply the frozen thread and determinism settings. Raise if they cannot be met."""
    execution = cfg.execution
    torch.set_num_threads(execution.intra_op_threads)
    if torch.get_num_interop_threads() != execution.inter_op_threads:
        try:
            torch.set_num_interop_threads(execution.inter_op_threads)
        except RuntimeError as error:
            raise ResourceFailure(
                "the inter-op thread count cannot be set after parallel work has started; set it at process start",
                {"required": execution.inter_op_threads, "current": torch.get_num_interop_threads()},
            ) from error
    torch.use_deterministic_algorithms(execution.deterministic_algorithms)
    runtime = {
        "intra_op_threads": torch.get_num_threads(),
        "inter_op_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "dataloader_workers": execution.dataloader_workers,
        "device": "cpu",
        "torch": torch.__version__,
    }
    if runtime["intra_op_threads"] != execution.intra_op_threads or runtime["inter_op_threads"] != execution.inter_op_threads:
        raise ResourceFailure("the thread counts differ from the frozen configuration", runtime)
    return runtime


def protocol_update_totals(cfg: Stage1Config) -> Dict[str, object]:
    """The optimizer updates the full protocol requires. This computes numbers and runs nothing."""
    per_model = PipelineBudget.from_config(cfg).expected_updates()
    per_seed = sum(per_model.values())
    return {"per_model": per_model, "per_seed": per_seed, "seeds": len(cfg.experimental_seeds),
            "all_seeds": per_seed * len(cfg.experimental_seeds)}


@dataclass
class _ModelRun:
    key: str
    model: nn.Module
    ledger: TrainingLedger
    optimizer: Optional[torch.optim.Optimizer] = None
    generation: int = 0
    total_updates: int = 0
    phase_updates: Dict[str, int] = field(default_factory=lambda: {"source": 0, "adaptation": 0})
    task_updates: Dict[Tuple[str, int], int] = field(default_factory=dict)
    train_seconds: Dict[str, float] = field(default_factory=lambda: {"source": 0.0, "adaptation": 0.0})


@dataclass
class SeedResult:
    """Everything one seed produced, in memory."""

    seed: int
    budget: Dict[str, object]
    updates: List[UpdateRecord]
    evaluations: List[EvaluationRecord]
    boundaries: List[BoundaryRecord]
    ledgers: Dict[str, Dict[str, object]]
    update_counts: Dict[str, Dict[str, int]]
    optimizer_steps: Dict[str, Dict[str, int]]
    checksums: Dict[str, object]
    streams_consumed: Dict[str, int]
    optimizer: Dict[str, object]
    runtime: Dict[str, object]
    timings: Dict[str, Dict[str, float]]

    def to_dict(self, include_timings: bool = False) -> Dict[str, object]:
        data: Dict[str, object] = {
            "seed": self.seed,
            "budget": self.budget,
            "updates": [r.to_dict() for r in self.updates],
            "evaluations": [r.to_dict() for r in self.evaluations],
            "boundaries": [r.to_dict() for r in self.boundaries],
            "ledgers": self.ledgers,
            "update_counts": self.update_counts,
            "optimizer_steps": self.optimizer_steps,
            "checksums": self.checksums,
            "streams_consumed": self.streams_consumed,
            "optimizer": self.optimizer,
            "runtime": self.runtime,
        }
        if include_timings:
            data["timings"] = self.timings
        return data

    def digest(self) -> str:
        """SHA-256 of the canonical record content. Wall-clock timings are not part of it."""
        return hashlib.sha256(canonical_json(self.to_dict(include_timings=False))).hexdigest()


class SeedPipeline:
    """Run one experimental seed through source training, the transition, and adaptation."""

    def __init__(
        self,
        cfg: Stage1Config,
        data: DataContext,
        budget: PipelineBudget,
        *,
        observers: Sequence[PipelineObserver] = (),
        min_free_memory_mib: int = MIN_FREE_MEMORY_MIB,
        free_memory_fn: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        budget.check_against(cfg)
        if data.cfg.config_sha256 != cfg.config_sha256:
            raise ConfigurationInconsistencyError("the data context was built from a different configuration")
        if budget.protocol and not data.protocol_sizes:
            raise ConfigurationInconsistencyError("a protocol budget needs data of the frozen protocol sizes")
        self.cfg = cfg
        self.data = data
        self.budget = budget
        self.seed = data.seed
        self.observers = list(observers)
        self.min_free_memory_mib = min_free_memory_mib
        self._free_memory_fn = free_memory_fn or free_physical_memory_bytes
        self._check_memory("start")
        self.runtime = configure_runtime(cfg)
        built = build_seed_models(cfg, self.seed)
        self.canonical_student_sha256 = built.canonical_student_sha256
        self.runs: Dict[str, _ModelRun] = {
            "A": _ModelRun("A", built.teacher, TrainingLedger("A", "sequential")),
            "B": _ModelRun("B", built.students["B"], TrainingLedger("B", "round_robin")),
            "C": _ModelRun("C", built.students["C"], TrainingLedger("C", "round_robin")),
            "D": _ModelRun("D", built.students["D"], TrainingLedger("D", "none")),
        }
        self.updates: List[UpdateRecord] = []
        self.evaluations: List[EvaluationRecord] = []
        self.boundaries: List[BoundaryRecord] = []
        self.checksums: Dict[str, object] = {
            "initial": {key: state_sha256(run.model) for key, run in self.runs.items()},
            "canonical_student": built.canonical_student_sha256,
        }
        self.source_optimizer_steps: Dict[str, int] = {}
        self.adaptation_optimizer_steps: Dict[str, int] = {}
        self.streams_consumed: Dict[str, int] = {}
        self.optimizer_description: Dict[str, object] = {}
        self.completed_phase = "created"
        self.failure: Optional[Dict[str, object]] = None
        self._events = itertools.count()
        self._teacher_sha256: Optional[str] = None
        self._discarded_optimizers: List["weakref.ReferenceType"] = []

    # ------------------------------------------------------------------ orchestration

    def run(self) -> SeedResult:
        """Run all four phases in order and return the result."""
        self.train_teacher_source()
        self.train_student_source()
        self.transition_to_adaptation()
        self.adapt()
        return self.result()

    def train_teacher_source(self) -> None:
        self._execute("teacher_source", "created", self._teacher_source_body)

    def train_student_source(self) -> None:
        self._execute("student_source", "teacher_source", self._student_source_body)

    def transition_to_adaptation(self) -> None:
        self._execute("transition", "student_source", self._transition_body)

    def adapt(self) -> None:
        self._execute("adaptation", "transition", self._adaptation_body)

    def result(self) -> SeedResult:
        if self.completed_phase != "adaptation":
            raise PhaseOrderError(f"the result is available after adaptation, but the last completed phase is {self.completed_phase}")
        expected = self.budget.expected_updates()
        counts = {
            key: {"total": run.total_updates, "source": run.phase_updates["source"], "adaptation": run.phase_updates["adaptation"]}
            for key, run in self.runs.items()
        }
        for key, want in expected.items():
            if counts[key]["total"] != want:
                raise UpdateCountError(f"model {key} made {counts[key]['total']} updates, expected {want}", {"seed": self.seed})
        steps = {key: {"source": self.source_optimizer_steps.get(key, 0), "adaptation": self.adaptation_optimizer_steps[key]} for key in MODEL_ORDER}
        checksums = dict(self.checksums)
        checksums["final"] = {key: state_sha256(run.model) for key, run in self.runs.items()}
        return SeedResult(
            seed=self.seed,
            budget=self.budget.to_dict(),
            updates=list(self.updates),
            evaluations=list(self.evaluations),
            boundaries=list(self.boundaries),
            ledgers={key: run.ledger.to_dict() for key, run in self.runs.items()},
            update_counts=counts,
            optimizer_steps=steps,
            checksums=checksums,
            streams_consumed=dict(self.streams_consumed),
            optimizer=dict(self.optimizer_description),
            runtime=dict(self.runtime),
            timings={key: dict(run.train_seconds) for key, run in self.runs.items()},
        )

    def _execute(self, name: str, requires: str, body: Callable[[], None]) -> None:
        if self.failure is not None:
            raise PhaseOrderError("the pipeline failed earlier and is never restarted", {"seed": self.seed, "failure": self.failure["type"]})
        if self.completed_phase != requires:
            raise PhaseOrderError(
                f"{name} needs {requires} to be the last completed phase, found {self.completed_phase}",
                {"seed": self.seed, "requested": name, "completed": self.completed_phase},
            )
        try:
            self._check_memory(name)
            body()
        except PipelineError as error:
            error.with_context(seed=self.seed, pipeline_phase=name, completed_phase=self.completed_phase)
            self.failure = failure_report(error)
            raise
        except Exception as error:
            wrapped = PipelineError(
                f"unexpected failure in {name}: {type(error).__name__}: {error}",
                {"seed": self.seed, "pipeline_phase": name, "completed_phase": self.completed_phase},
            )
            self.failure = failure_report(wrapped)
            raise wrapped from error
        self.completed_phase = name

    def _check_memory(self, where: str) -> None:
        free = self._free_memory_fn()
        floor = self.min_free_memory_mib * 2**20
        if free is not None and free < floor:
            raise ResourceFailure(
                f"only {free // 2**20} MiB of physical memory is free, below the {self.min_free_memory_mib} MiB floor",
                {"seed": getattr(self, "seed", None), "where": where, "free_mib": free // 2**20, "floor_mib": self.min_free_memory_mib},
            )

    # ------------------------------------------------------------------ records and evaluation

    def _next_event(self) -> int:
        return next(self._events)

    def _notify(self, method: str, *args) -> None:
        for observer in self.observers:
            getattr(observer, method)(*args)

    def _evaluate(self, run: _ModelRun, task: int, *, phase: str, kind: str, boundary: Optional[str],
                  training_task: Optional[int], task_update: Optional[int]) -> EvaluationRecord:
        counts = evaluate_accuracy(run.model, self.data, task)
        record = EvaluationRecord(
            event=self._next_event(), seed=self.seed, model=run.key, phase=phase, kind=kind, boundary=boundary,
            task_index=task, correct=counts.correct, total=counts.total, accuracy=counts.accuracy,
            training_task_index=training_task, task_update=task_update, total_update=run.total_updates,
            trained_before=run.ledger.has_trained(task),
        )
        self.evaluations.append(record)
        self._notify("on_evaluation", record)
        return record

    def _boundary(self, run: _ModelRun, *, phase: str, boundary: str, kind: str, after_task: Optional[int],
                  tasks: Sequence[int]) -> BoundaryRecord:
        evaluation_kind = "pre_adaptation" if kind == "pre_adaptation" else "task_boundary"
        for task in tasks:
            self._evaluate(run, task, phase=phase, kind=evaluation_kind, boundary=boundary,
                           training_task=after_task, task_update=None)
        digest = state_sha256(run.model)
        steps = uniform_step_count(run.optimizer) if run.optimizer is not None else None
        record = BoundaryRecord(
            event=self._next_event(), seed=self.seed, model=run.key, phase=phase, boundary=boundary, kind=kind,
            after_task=after_task, total_update=run.total_updates, state_sha256=digest,
            tasks_evaluated=tuple(tasks), trained_tasks=run.ledger.trained_tasks(),
            source_style=run.ledger.source_style, optimizer_generation=run.generation, optimizer_steps=steps,
        )
        self.boundaries.append(record)
        self._notify("on_boundary", record, run.model, self.data)
        if state_sha256(run.model) != digest:
            raise ObserverMutationError("an observer changed a model at a boundary", {"model": run.key, "boundary": boundary})
        return record

    # ------------------------------------------------------------------ updates

    def _new_optimizer(self, run: _ModelRun) -> torch.optim.Optimizer:
        optimizer = build_optimizer(self.cfg.optimizer, run.model)
        if not state_is_empty(optimizer):
            raise ConfigurationInconsistencyError("a new optimizer must have an empty state", {"model": run.key})
        run.generation += 1
        self.optimizer_description = describe_optimizer(optimizer)
        return optimizer

    def _discard_optimizer(self, run: _ModelRun) -> None:
        self._discarded_optimizers.append(weakref.ref(run.optimizer))
        run.optimizer = None

    def _verify_teacher(self, context: Mapping[str, object]) -> None:
        teacher = self.runs["A"].model
        if not is_frozen(teacher) or teacher.training:
            raise TeacherMutationError("the teacher is not frozen", context)
        if any(p.grad is not None for p in teacher.parameters()):
            raise TeacherMutationError("the teacher received a gradient", context)
        if state_sha256(teacher) != self._teacher_sha256:
            raise TeacherMutationError("the teacher state changed during distillation", context)

    def _update(self, run: _ModelRun, phase: str, task: int, indices, *, distill: bool = False) -> None:
        started = time.perf_counter()
        inputs, labels = self.data.train_batch(indices, task)
        task_update = run.task_updates.get((phase, task), 0) + 1
        context = {
            "seed": self.seed, "model": run.key, "phase": phase, "task_index": task, "task_update": task_update,
            "total_update": run.total_updates + 1, "batch_sha256": batch_digest(indices),
        }
        if distill:
            teacher_out = infer_teacher_logits(self.runs["A"].model, inputs)

            def loss_function(logits, targets):
                components = configured_distillation_loss(self.cfg, logits, teacher_out, targets)
                return components.total, {"ce": float(components.ce), "kl": float(components.kl), "scaled_kl": float(components.scaled_kl)}
        else:
            def loss_function(logits, targets):
                return cross_entropy_loss(logits, targets), {}
        step = training_step(run.model, run.optimizer, inputs, labels, loss_function, context)
        run.total_updates += 1
        run.phase_updates[phase] += 1
        run.task_updates[(phase, task)] = task_update
        run.ledger.add_updates(task)
        run.train_seconds[phase] += time.perf_counter() - started
        if distill:
            self._verify_teacher(context)
        record = UpdateRecord(
            event=self._next_event(), seed=self.seed, model=run.key, phase=phase, task_index=task,
            task_update=task_update, total_update=run.total_updates, loss=step.loss, grad_norm=step.grad_norm,
            batch_sha256=context["batch_sha256"], ce=step.extras.get("ce"), kl=step.extras.get("kl"),
            scaled_kl=step.extras.get("scaled_kl"),
        )
        self.updates.append(record)
        self._notify("on_update", record)

    # ------------------------------------------------------------------ explicit count checks

    def _assert_task_updates(self, run: _ModelRun, phase: str, task: int, expected: int, stream) -> None:
        done = run.task_updates.get((phase, task), 0)
        if done != expected:
            raise UpdateCountError(f"model {run.key} made {done} updates on {phase} task {task}, expected {expected}",
                                   {"seed": self.seed, "model": run.key, "phase": phase, "task_index": task})
        if stream.batches_emitted != expected:
            raise UpdateCountError(f"the {phase} stream for task {task} produced {stream.batches_emitted} batches, expected {expected}",
                                   {"seed": self.seed, "model": run.key, "phase": phase, "task_index": task})
        self.streams_consumed[f"{run.key}:{phase}:{task}"] = stream.batches_emitted

    def _assert_phase_updates(self, run: _ModelRun, phase: str, expected: int) -> None:
        if run.phase_updates[phase] != expected:
            raise UpdateCountError(f"model {run.key} made {run.phase_updates[phase]} {phase} updates, expected {expected}",
                                   {"seed": self.seed, "model": run.key, "phase": phase})
        steps = uniform_step_count(run.optimizer)
        if steps != expected:
            raise UpdateCountError(f"the optimizer of model {run.key} took {steps} steps in the {phase} phase, expected {expected}",
                                   {"seed": self.seed, "model": run.key, "phase": phase})

    def _verify_fresh_student(self) -> None:
        fresh = self.runs["D"]
        if state_sha256(fresh.model) != self.canonical_student_sha256:
            raise ConfigurationInconsistencyError("model D no longer matches its canonical initialization", {"seed": self.seed})
        if fresh.total_updates != 0 or fresh.optimizer is not None or fresh.ledger.trained_tasks() or fresh.ledger.in_progress():
            raise ConfigurationInconsistencyError("model D was touched before adaptation", {"seed": self.seed})

    # ------------------------------------------------------------------ phase bodies

    def _teacher_source_body(self) -> None:
        run, budget = self.runs["A"], self.budget
        run.optimizer = self._new_optimizer(run)
        streams = {task: self.data.stream("source", task) for task in range(budget.source_tasks)}
        for task in range(budget.source_tasks):
            run.ledger.begin(task, "source")
            for _ in range(budget.source_updates_per_task):
                self._update(run, "source", task, streams[task].next_batch())
            self._assert_task_updates(run, "source", task, budget.source_updates_per_task, streams[task])
            run.ledger.complete(task, f"source_task_{task}")
            self._boundary(run, phase="source", boundary=f"source_task_{task}", kind="source_task_end",
                           after_task=task, tasks=run.ledger.trained_tasks())
        self._assert_phase_updates(run, "source", budget.source_tasks * budget.source_updates_per_task)
        self.source_optimizer_steps["A"] = uniform_step_count(run.optimizer)
        freeze(run.model)
        run.model.zero_grad(set_to_none=True)
        self._teacher_sha256 = state_sha256(run.model)
        self.checksums["teacher_frozen"] = self._teacher_sha256
        self._discard_optimizer(run)

    def _student_source_body(self) -> None:
        budget = self.budget
        total = budget.source_tasks * budget.source_updates_per_task
        for key in ("B", "C"):
            run = self.runs[key]
            self._verify_teacher({"seed": self.seed, "model": key, "where": "before student source training"})
            run.optimizer = self._new_optimizer(run)
            streams = {task: self.data.stream("source", task) for task in range(budget.source_tasks)}
            for task in range(budget.source_tasks):
                run.ledger.begin(task, "source")
            for update in range(total):
                task = update % budget.source_tasks
                self._update(run, "source", task, streams[task].next_batch(), distill=(key == "B"))
            for task in range(budget.source_tasks):
                self._assert_task_updates(run, "source", task, budget.source_updates_per_task, streams[task])
            self._assert_phase_updates(run, "source", total)
            for task in range(budget.source_tasks):
                run.ledger.complete(task, "source_end")
            self._boundary(run, phase="source", boundary="source_end", kind="source_end", after_task=None,
                           tasks=tuple(range(budget.source_tasks)))
            self.source_optimizer_steps[key] = uniform_step_count(run.optimizer)
            self._discard_optimizer(run)
            self._verify_teacher({"seed": self.seed, "model": key, "where": "after student source training"})
            self._verify_fresh_student()
        self.checksums["teacher_after_student_training"] = state_sha256(self.runs["A"].model)

    def _transition_body(self) -> None:
        self._verify_teacher({"seed": self.seed, "where": "transition"})
        self._verify_fresh_student()
        before = {key: state_sha256(run.model) for key, run in self.runs.items()}
        self.checksums["pre_adaptation"] = before
        for run in self.runs.values():
            run.model.zero_grad(set_to_none=True)
        for key in MODEL_ORDER:
            run = self.runs[key]
            self._boundary(run, phase="transition", boundary="pre_adaptation", kind="pre_adaptation",
                           after_task=None, tasks=tuple(range(self.cfg.task_count)))
        unfreeze_model(self.runs["A"].model)
        for key in MODEL_ORDER:
            self.runs[key].optimizer = self._new_optimizer(self.runs[key])
        verify_independent({key: run.optimizer for key, run in self.runs.items()})
        gc.collect()
        survivors = [ref for ref in self._discarded_optimizers if ref() is not None]
        if survivors:
            raise ConfigurationInconsistencyError("a source-training optimizer survived the transition", {"seed": self.seed})
        after = {key: state_sha256(run.model) for key, run in self.runs.items()}
        if after != before:
            raise ConfigurationInconsistencyError("model parameters changed at the adaptation transition", {"seed": self.seed})
        self.checksums["post_transition"] = after
        if self.runs["A"].model.training is not True or is_frozen(self.runs["A"].model):
            raise ConfigurationInconsistencyError("the teacher was not unfrozen for adaptation", {"seed": self.seed})

    def _adaptation_body(self) -> None:
        budget, cfg = self.budget, self.cfg
        curve = set(budget.curve_updates)
        for key in MODEL_ORDER:
            run = self.runs[key]
            for index in range(budget.adaptation_tasks):
                task = cfg.source_count + index
                stream = self.data.stream("adaptation", index)
                run.ledger.begin(task, "adaptation")
                for done in range(budget.adaptation_updates_per_task + 1):
                    if done in curve:
                        self._evaluate(run, task, phase="adaptation", kind="curve_point", boundary=None,
                                       training_task=task, task_update=done)
                    if done < budget.adaptation_updates_per_task:
                        self._update(run, "adaptation", task, stream.next_batch())
                self._assert_task_updates(run, "adaptation", task, budget.adaptation_updates_per_task, stream)
                run.ledger.complete(task, f"adaptation_task_{index + 1}")
                record = self._boundary(run, phase="adaptation", boundary=f"adaptation_task_{index + 1}",
                                        kind="adaptation_task_end", after_task=task, tasks=run.ledger.trained_tasks())
                if record.optimizer_steps != run.phase_updates["adaptation"]:
                    raise UpdateCountError("the optimizer step count differs from the adaptation updates made",
                                           {"seed": self.seed, "model": key, "boundary": record.boundary})
            total = budget.adaptation_tasks * budget.adaptation_updates_per_task
            self._assert_phase_updates(run, "adaptation", total)
            self.adaptation_optimizer_steps[key] = uniform_step_count(run.optimizer)
        expected = budget.expected_updates()
        for key, want in expected.items():
            if self.runs[key].total_updates != want:
                raise UpdateCountError(f"model {key} made {self.runs[key].total_updates} updates, expected {want}", {"seed": self.seed})
