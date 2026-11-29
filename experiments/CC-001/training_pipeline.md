# CC-001A training pipeline (Stage 4)

How the source-training, transition, and adaptation pipeline works. Parameters come from [`configs/baseline.toml`](configs/baseline.toml). The design is in the [CC-001 protocol](README.md), the metric definitions are in [`metrics.md`](metrics.md), and the build plan is in [`implementation_plan.md`](implementation_plan.md). This document describes code, not results. No real-data training has been run.

## Modules

| Module | Role |
| --- | --- |
| `cc001/datacontext.py` | One seed's data. Turns minibatch indices into CPU tensors and enforces data isolation. |
| `cc001/optimizers.py` | Builds and checks the frozen Adam optimizer. Reads Adam's own step counters. |
| `cc001/train.py` | One optimizer update with finite checks, the update budget, and model unfreezing. |
| `cc001/evaluation.py` | Validation accuracy counts. |
| `cc001/records.py` | Raw record types and the trained-task ledger. |
| `cc001/failures.py` | Failure types and sanitized failure reports. |
| `cc001/pipeline.py` | The orchestrator, `SeedPipeline`, and the observer extension points. |

## Orchestration

One `SeedPipeline` runs one experimental seed through four phases, in this fixed order. A phase called out of order, or after a failure, raises `PhaseOrderError`. Models train one at a time, on the CPU, with two intra-op threads, one inter-op thread, deterministic algorithms, and no loader workers.

| Phase | What happens |
| --- | --- |
| `train_teacher_source` | Model A trains on source tasks 0, 1, 2 in order, with cross-entropy and one Adam optimizer kept across all three tasks. After each task, A is evaluated on every source task it has trained on. After the last task, A is frozen and its checksum is recorded. |
| `train_student_source` | B and C train in turn. Each uses one new Adam optimizer for the whole phase and a round-robin stream: update `t` uses source task `t mod 3`. B uses the distillation loss with the frozen teacher, and C uses cross-entropy. Model D is not touched. |
| `transition_to_adaptation` | Pre-adaptation evaluation of all four models on all eight tasks. The teacher is unfrozen. Every model receives a new optimizer. No weight changes. |
| `adapt` | A, B, C, and D each train on the five adaptation tasks in order, with cross-entropy only, matched minibatches, and one optimizer kept across all five tasks. |

Update budgets per seed under the frozen protocol, computed and asserted but **not run in this task**: A 300 + 500 = 800, B 800, C 800, D 500. That is 2900 optimizer updates per seed and 14500 over five seeds. The function `protocol_update_totals` returns these numbers from the configuration.

## Minibatches and data isolation

- A stream gives dataset indices drawn from the training subset only. Its sequence depends on the seed, the phase, and the task, never on the model. Two models that build the stream for the same key receive identical batches. Teacher A, and students B and C, use the same per-task source sequences. All four models use the same per-task adaptation sequences.
- `DataContext.train_batch` checks every batch against the training and validation masks before it builds tensors. A batch that contains a validation example or any example outside the training subset raises `DatasetIsolationError`.
- A batch is gathered from the stored `uint8` images, its columns are permuted by the task's permutation, and it is converted to `float32` and divided by 255. Labels become `int64`. Everything stays on the CPU. No permuted copy of the dataset is stored.
- `DataContext` accepts only the official training pool. Nothing in the pipeline imports a loader, makes a network request, or has any path to the locked test split. Tests assert this.

## Optimizer lifecycle

| Model | Source phase | At the transition | Adaptation |
| --- | --- | --- | --- |
| A | One optimizer, generation 1, kept across tasks 0 to 2 | The old optimizer is released. A new one is built, generation 2. | Generation 2 is kept across the five tasks |
| B and C | One optimizer each, generation 1, kept for all 300 updates | Released and replaced, generation 2 | Generation 2 is kept across the five tasks |
| D | None | A first optimizer is built, generation 1 | Generation 1 is kept across the five tasks |

- `build_optimizer` passes every Adam argument explicitly from the configuration: learning rate 0.001, betas (0.9, 0.999), epsilon 1e-8, weight decay 0, and AMSGrad, maximize, capturable, differentiable, and decoupled weight decay all off. `foreach` and `fused` stay at the library default, which on CPU resolves to the single-tensor implementation, and that is recorded. Any other setting raises an error.
- An optimizer references exactly one model's parameters, starts with an empty state, and shares nothing with the others. `verify_independent` checks this.
- Each pipeline update counter is checked against Adam's own per-parameter `step` counter. A reset that did not happen, or an update that did not step, shows up as a count mismatch.
- At the transition, the pipeline checks that the new optimizers have empty state, that no source-phase optimizer object is still alive, and that every model's checksum is unchanged.

## Model lifecycle

1. All four models start from the controlled initialization of Stage 2. B, C, and D hold identical parameters.
2. A trains, then is frozen. Its checksum is stored. Every student update verifies that A is frozen, in evaluation mode, has no gradient, and still has that checksum. Any difference raises `TeacherMutationError`.
3. B and C train. D keeps its canonical initialization. The pipeline verifies this before and after each student's training and at the transition.
4. At the transition A is unfrozen, and no weights are reset. A adapts with cross-entropy only, with no teacher or replay.

## Evaluation and records

Every record carries the experimental seed, the model, the phase, the task, the task-local update count, the total update count, and an event number. The event number is one shared, gap-free counter, so the order of updates, evaluations, and boundaries can always be reconstructed.

| Record | Content |
| --- | --- |
| `UpdateRecord` | Loss, gradient norm before the step, a short digest of the batch, and for B in source training the cross-entropy and divergence parts |
| `EvaluationRecord` | Correct count, denominator, accuracy, the task evaluated, and whether the model had finished training on it |
| `BoundaryRecord` | The boundary name, the model state checksum, the tasks evaluated, the tasks trained so far, the optimizer generation, and Adam's step count |

Boundaries:

- **Teacher A, source:** `source_task_0`, `source_task_1`, `source_task_2`. Each evaluates every source task A has trained on.
- **Students B and C, source:** one boundary, `source_end`, after the whole round-robin phase. Models trained in an interleaved stream have no earlier per-task state, so none is invented.
- **All models:** `pre_adaptation`, which evaluates all eight tasks. The record marks which of them the model had trained on.
- **Adaptation:** `adaptation_task_1` to `adaptation_task_5`. Each evaluates every task the model has trained on, including the one just finished.
- **Learning-curve points:** during each adaptation task, validation accuracy on that task at task-local updates 0, 10, 25, 50, 75, and 100. Update 0 is evaluated before the first update of the task.

Evaluation runs without autograd, changes no parameter, gradient, optimizer state, or random stream, and restores each module's previous training flag even after a failure. It reads only the validation subset.

The trained-task ledger records, per model, which tasks it finished training on and at which boundary. A task counts as trained only after its boundary. Model D's ledger never contains a source task, so a source task cannot enter D's forgetting calculation. The first eligible boundary of each task is stored with the ledger.

## Failure handling

The pipeline stops, and reports, on any of the following. It never retries, restarts, discards a seed, or changes a hyperparameter. A failed pipeline refuses further phases.

| Failure | Raised as |
| --- | --- |
| Non-finite logits or loss | `NonFiniteLossError`, before any backward pass |
| Non-finite or missing gradient | `NonFiniteGradientError`, before the optimizer steps |
| Invalid batch shape, dtype, index, or label | `BatchValidationError` |
| A wrong update count, stream count, or Adam step count | `UpdateCountError` |
| Configuration, budget, or data disagreement; model D or the optimizers in an unexpected state | `ConfigurationInconsistencyError` |
| The teacher changed, was unfrozen, or received a gradient during distillation | `TeacherMutationError` |
| A training batch touched validation or other non-training data | `DatasetIsolationError` |
| Free memory below 1024 MiB, or a thread setting that cannot be applied | `ResourceFailure` |
| An observer changed a model | `ObserverMutationError` |

Each failure carries a short context: seed, model, phase, task, task-local and total update counts, and the batch digest. A report never holds a tensor or an array. Long values are shortened, and non-finite numbers are written as text. `failure_report` gives the JSON form, and `SeedPipeline.failure` stores it.

## Interfaces used by Stage 5

The pipeline itself computes no scientific metric. The Stage 5 metrics, aggregation, and result files ([`results_and_metrics.md`](results_and_metrics.md)) plug in through these points:

- **`PipelineObserver`** with `on_update`, `on_evaluation`, and `on_boundary`. The boundary hook receives the record, the model, and the `DataContext`. `DiagnosticObserver` uses it for the diagnostic probe, through `DataContext.probe_inputs()`, which applies the seed's third source-task permutation. After each boundary hook the pipeline checks the model's checksum and stops if the observer changed it.
- **`SeedResult`** with all records, ledgers, checksums, update counts, optimizer step counts, and per-phase training times. `digest()` is a SHA-256 of the canonical content, without timings, for repeatability checks. `seedrun.run_seed` packages it, with the diagnostic records, as a result bundle.
- **`model.hidden_activations`** from Stage 2, which does not modify the model.
- **Raw gradient norms** in every `UpdateRecord`, and the ledger's eligibility information for forgetting.

Attaching the diagnostic observer does not change a result: the digest of a pipeline run with the observer equals the digest of a run without it.

## Running the tests

The synthetic tests use the frozen configuration unchanged and a reduced update budget through an explicit non-protocol budget object. They need no network and no downloaded data. Run the whole suite sequentially, with warnings treated as errors:

```
$env:FLUCTLIGHT_WORK_ROOT = "<work-directory>"
.\.venv\Scripts\python.exe tests/run_suite.py --warnings-as-errors
```

The runner reports passed, failed, errored, and skipped tests separately. A test module that needs PyTorch skips itself, before importing it, when less than 1 GiB of physical memory is free. The runner reports this as a **memory skip**, prints `VALIDATION INCOMPLETE`, and exits with status 3. A memory skip is never a pass. Prefer 1.5 GiB or more of free memory.

The synthetic budget has 4 updates per source task, 5 per adaptation task, and curve points at 0, 1, 3, and 5. The expected counts are 37 for A, B, and C, 25 for D, and 136 in all.

## Limits

- Results of the synthetic runs describe the code only. They say nothing about the hypothesis.
- Floating-point repeatability is checked on one machine, with fixed thread counts, in one environment.
- Wall-clock timings are recorded per phase and model. They are descriptive and excluded from the repeatability digest.
- The pipeline writes no files. Storing run records and final model states is left to a later stage.
