# CC-001A metric implementation and result recording

How Stage 5 turns the raw records of the training pipeline into metrics, cross-seed summaries, and stored result files. The mathematical definitions are in [`metrics.md`](metrics.md) and the frozen numbers are in [`configs/baseline.toml`](configs/baseline.toml). Neither is changed here. This page records implementation choices, edge cases, file formats, and commands. The pipeline is described in [`training_pipeline.md`](training_pipeline.md).

Status: implemented and tested on synthetic data only. No real-data training has been run, and the locked test split is not touched.

## Modules

| Module | Purpose | Needs PyTorch |
| --- | --- | --- |
| `cc001/metrics.py` | LAUC and per-curve metrics, source comparability, retention, forgetting, the `Undefined` value | no |
| `cc001/activation_metrics.py` | Dead-unit accumulator and activation effective rank (NumPy) | no |
| `cc001/aggregation.py` | Cross-seed statistics: paired mean, sample sd, standard error, descriptive t interval, labels | no |
| `cc001/seedmetrics.py` | Assembles the processed tables of one seed from its raw records | no |
| `cc001/results.py` | Result files: encoding, sealed directories, manifests, `ResultStore`, `SeedBundle` | no |
| `cc001/aggregate.py` | Command that aggregates stored seed results | no |
| `cc001/diagnostics.py` | `DiagnosticObserver`, the probe measurements at the pipeline boundaries | yes |
| `cc001/seedrun.py` | `run_seed` and `run_seed_safely`: one seed through the pipeline into a `SeedBundle` | yes |

Aggregation therefore works from stored files on a machine without PyTorch, and never retrains.

## Rules that apply everywhere

- **Undefined is explicit.** A quantity that cannot be defined is an `Undefined` value with a reason. It is never zero, NaN, or infinity, and it is never silently left out of a mean. In files it is written as `{"status": "undefined", "value": null, "reason": "..."}`. In table rows it is `value` null, `status` `undefined`, and the `reason` column.
- **Invalid input raises.** A duplicate or unordered curve point, an accuracy outside [0, 1] or not equal to `correct / total`, two disagreeing evaluations of one model state, or a non-finite number raises `MetricError`. No wrong number is returned.
- **Exact arithmetic where a tie matters.** Trapezoid areas, forgetting differences, and the source tolerance use `fractions.Fraction`, so results do not depend on floating-point summation order.
- **The seed is the statistical unit.** Tasks within a seed are not independent observations.

## Learning curves and LAUC

A curve is the list of `(update, accuracy)` points of one model on one adaptation task. It is accepted only if all of these hold:

- Updates are integers in increasing order, with no duplicate, and none above the budget (`adaptation_updates_per_task`).
- Every accuracy is a finite number in [0, 1].
- The curve starts at update 0, ends at the budget, and matches the configured schedule exactly (0, 10, 25, 50, 75, 100 in the protocol).

LAUC is the exact trapezoid area over updates divided by the budget. Unequal spacing is supported: the weight of each point follows from its distances to its neighbours, and for the frozen grid the weights are 0.05, 0.125, 0.2, 0.25, 0.25, 0.125. Nothing is interpolated.

| Situation | Result |
| --- | --- |
| A point of the schedule is missing, or no point was recorded | The task's five curve metrics are `Undefined` ("incomplete learning curve"). |
| Duplicate, unordered, unexpected, or invalid points | `MetricError`. The seed is stored as failed. |
| Any of the five adaptation tasks is undefined | The model's mean over tasks is `Undefined`. A mean over fewer tasks is never computed, so complete and incomplete curves are not mixed. |
| LAUC of B or C is undefined | `Delta = LAUC_B - LAUC_C` is `Undefined` for that seed. |

Per task: `lauc`, `adjusted_lauc` (LAUC minus the initial accuracy), `initial_accuracy` (update 0), `final_accuracy` (last update), `improvement` (final minus initial). Per model and seed each is the mean over the five tasks. The assembly checks `Delta_adj = Delta - (mean initial_B - mean initial_C)` and raises if the residual exceeds 1e-12. The 0.02 threshold applies to the primary metric only, never to adjusted LAUC.

## Source comparability

For B and C the counts of correct pre-adaptation predictions are summed over the three source tasks. The seed is comparable when `|correct_B - correct_C| <= tolerance * total`. The tolerance is read as an exact decimal (0.02), so the limit is exactly 120 of 6000 and the comparison is inclusive. The result is reported for every seed and is never used to exclude a seed. The initial adaptation accuracies of B and C are reported separately as `initial_accuracy`. For a reduced synthetic fixture the same rule applies to its own denominator and the output is labeled synthetic.

## Retention (average accuracy on previously trained tasks)

At the end of adaptation task `k`, the mean accuracy over the tasks the model had trained on before task `k` began. The set comes from the boundary record (`trained_tasks` minus the task just completed), so a task the model never trained on cannot enter. It is `Undefined` for model D at `k = 1`.

## Forgetting

`F(i, t) = max accuracy of task i at eligible earlier boundaries - accuracy of task i at boundary t`. It is signed and not clipped. A negative value is not labeled backward transfer.

- **Observations.** Each boundary record is one observation of one model state. Records that share `(total_update, state_sha256)` are merged into a single observation. This merges the teacher's `source_task_2` with `pre_adaptation`, and the students' `source_end` with `pre_adaptation`, so evaluating an unchanged state twice cannot create an extra boundary at which forgetting would be measured. The merged observation is reported under its last name (`pre_adaptation`), with the others listed as aliases. Two evaluations of the same task on one state must agree exactly, or `MetricError` is raised. A boundary name that refers to two different states is also an error.
- **Eligibility.** A task becomes eligible at the boundary named by the trained-task ledger (`first_boundary`). Teacher A: its own source-task boundary. Students B and C: `source_end`. Adaptation task `j`: `adaptation_task_j`. A task a model never trained on has no ledger entry and produces no row. Model D's source tasks are therefore never in its forgetting.
- **First observation.** At a task's first eligible observation there is no earlier observation, so the value is `Undefined`, not zero. A real zero is a defined value.
- **History.** Only observations that exist are used. No boundary is invented for B or C. Boundaries inside an adaptation task (curve points) are not observations.
- **Groups.** At each boundary the mean over tasks with a defined value, separately for source tasks and adaptation tasks. The groups are never pooled. A group without a defined task is `Undefined`, with one of these reasons: the model never trained on a task of that group; no task of the group had finished training at the boundary; every eligible task is at its first observation. The headline boundary is the end of adaptation task 5, and its rows carry `headline = true`.
- **Missing evaluation.** If an eligible task has no evaluation at a boundary after it was trained, `MetricError` is raised.

## Dead ReLU fraction and effective rank

`DiagnosticObserver` measures the pre-adaptation boundary and the end of each adaptation task, for every model. Source-phase boundaries are not measured.

- **Probe.** The seed's fixed 500 validation examples (50 per class) through the seed's third source-task permutation (task index 2). The same probe is used for every model and moment of the seed. Its SHA-256 is stored on every diagnostic record and in the reproducibility record, and the seed assembly rejects a seed whose records name more than one probe.
- **Inference.** The model runs in evaluation mode under `torch.inference_mode()`. Every module's training flag is put back as found, including a frozen teacher. No parameter, buffer, optimizer state, or random stream is touched, and the pipeline's own checksum comparison after each boundary hook still applies.
- **Dead units.** The probe goes through the model in chunks (100 examples by default). A unit is dead when its post-ReLU activation is exactly zero for every example of the whole probe. The accumulator marks a unit active as soon as any chunk activates it, so the result does not depend on the chunk size. The chunked count is cross-checked against a direct count on the assembled matrix. Reported per hidden layer, and for both layers together as total dead units over total hidden units.
- **Effective rank.** The post-ReLU activations of a layer are assembled as a 500 x width float64 matrix, each column is centered, the singular values are taken, divided by their sum, and the result is `exp(-sum p ln p)` over the positive `p`. No `log(0)` is evaluated. If the singular values sum to 1e-12 or less (an all-zero or constant matrix) the value is 0.0 and `zero_matrix` is true. Reported per layer as the raw value, the width, and the value divided by the width. The overall value is the mean over the two hidden layers.
- **Interpretation.** Both measures describe the fixed probe only, and they establish no causal effect.

## Gradient norms

Every update's global L2 gradient norm (before the optimizer step, no clipping) stays in the raw `updates` records. The processed summary has, per model, phase, and task, and again per model and phase over all tasks: count, mean, sample standard deviation (undefined for one update), median, maximum, and for tasks the value at the first update. Each row names the loss objective and sets `cross_model_comparable`. It is false for the whole source phase, because B trains on the distillation loss and A and C on cross-entropy, so source-phase norms are not comparable across models.

## Cross-seed statistics

`aggregation.paired_statistics` takes one value per seed and the list of required seeds (42 to 46). A key that is not a required seed is rejected, so task-level values cannot be passed as if they were seeds.

- Reports the per-seed values, the number of seeds, the mean, the sample standard deviation (divisor n - 1), the standard error (sd divided by the square root of n), and a descriptive 95% interval `mean +/- 2.7764451 * standard error`. The critical value is read from the configuration and checked against the Student t quantile for 4 degrees of freedom.
- **The interval exists only when all five required seeds have a defined value.** Otherwise it is `Undefined` with the missing seeds named, and the result is marked `descriptive_only`. A single seed gives its value only. The standard deviation, standard error, and interval are `Undefined`.
- **Four separate statements.** The `reporting` block of the primary result keeps these apart, each with a plain-language `statement`:
  1. *Observed direction*: the sign of the mean and the seed counts below, at, and above zero. A negative value means B lower than C.
  2. *Uncertainty about direction*: whether the descriptive interval includes zero (`contains_zero`, `excludes_zero`).
  3. *Observed practical magnitude*: where the point estimate lies relative to -0.02 and +0.02.
  4. *Uncertainty about practical magnitude*: whether the interval crosses the negative threshold, the positive threshold, both, or neither (`crosses_negative_threshold`, `crosses_positive_threshold`). The interval's position, with the labels from `metrics.md`, is kept as well.

  Uncertainty about direction and uncertainty about practical magnitude are different statements. An interval can exclude zero and still cross a threshold. For example, the interval [-0.0396, -0.0004] excludes zero and crosses the negative threshold of -0.02. Its report says that the direction is negative and the interval excludes zero, and separately that the practical magnitude is uncertain with respect to -0.02. A threshold counts as crossed only when it lies inside the interval by more than 1e-12 on each side, so an interval that merely touches a threshold does not cross it. For an incomplete run the observed statements remain and the two interval statements are `Undefined` with the reason.
- **What is never claimed.** The statements are descriptive. They are not hypothesis tests, they make no statistical equivalence claim, and they draw no conclusion about plasticity loss or any general scientific conclusion. The command prints the same statements.
- A value within 1e-12 of a bound counts as at the bound (between the bounds), because the double nearest to 0.02 is not exactly 0.02. An interval is beyond a bound only when it lies strictly on the far side. It is within the bounds only when both ends are inside or at them, and the label says that this does not establish equivalence. Anything else, including an end that touches a bound from outside, overlaps and is inconclusive.
- No hypothesis test and no equivalence claim is made. Secondary B - C differences use `descriptive_statistics` (count, mean, sample sd, minimum, maximum) and carry no interval.

## Result files

```
<results_root>/<protocol|synthetic>/<run_id>/
    run.json                              identity of the run, written once
    seed_<n>/
        raw/updates.jsonl                 one record per optimizer update, with loss and gradient norm
        raw/evaluations.jsonl             one record per accuracy measurement, with correct and total
        raw/boundaries.jsonl              one record per boundary, with the model-state checksum
        raw/diagnostics.jsonl             one record per model, moment, and hidden layer
        raw/seed_record.json              budget, trained-task ledgers, update and step counts, stream counts, optimizer
        processed/<table>.json            derived table: columns, the raw files it comes from, rows
        processed/<table>.csv             the same rows as CSV
        processed/seed_summary.json       headline values of the seed
        metadata/reproducibility.json     deterministic identity (see below)
        metadata/runtime.json             machine and time dependent facts
        failure.json                      only for a failed seed
        MANIFEST.json                     SHA-256 and size of every file, written last
    <aggregate name>/                     written by the aggregate command, also sealed
```

- **Raw and processed are separate.** Raw records are stored as the pipeline produced them. Every processed table names its source files in `derived_from`.
- **Deterministic and machine-dependent data are separate.** `reproducibility.json` holds the protocol revision, experiment, seed, configuration checksum, budget, dataset checksums (split indices, probe, the eight permutations, the probe input digest, the expected checksums of the compressed training files), the model-state checksums (`initial`, `canonical_student`, `teacher_frozen`, `teacher_after_student_training`, `pre_adaptation`, `post_transition`, `final`), trainable parameter counts, the status, the protocol or synthetic label, and `scientific_digest`, the SHA-256 of the canonical raw records. `runtime.json` holds the software versions, platform, thread settings, wall-clock and per-phase training times, memory figures, the recording time (UTC), and the command. It holds no host name or path.
- **Never overwritten.** A seed directory that exists is never reused. Files are created exclusively. A directory is sealed by `MANIFEST.json`, after which no file is added. All data is serialized before the directory is created, so a value that cannot be written (such as NaN) leaves no half-written directory. A directory without a manifest is incomplete. Inspect it and remove it by hand before running the seed again. The aggregate command refuses an existing aggregate name.
- **Integrity.** Reading a seed verifies every file against the manifest and rejects missing, extra, and altered files.
- **Failed seeds.** A seed whose pipeline failed, or whose records cannot be assembled (a missing boundary, an invalid curve), is stored with status `failed`, the partial raw records, and `failure.json` with the failure type and a sanitized message (file system paths are removed). It has no processed tables.
- **Synthetic isolation.** `ResultStore` is bound to one kind. It refuses a bundle of the other kind, and refuses a synthetic root inside the tracked results folder. Synthetic output goes to `<work root>/synthetic_results` by default, has `result_class` `synthetic` and `scientific_evidence` false in every file, and is never read by a protocol aggregate. The aggregate command refuses seed directories whose class or configuration checksum differs from the run's.
- **Numbers.** JSON is written with sorted keys, ASCII only, LF line endings, and `allow_nan=False`. Floats round-trip exactly.

### Processed tables

Rows with a measured quantity have `value`, `status`, and `reason`. Other columns identify the row.

| Table | Identifying columns | Quantity |
| --- | --- | --- |
| `learning_curves` | seed, model, adaptation_task, task_index, task_update, total_update, correct, total | accuracy |
| `task_metrics` | seed, model, adaptation_task, task_index, metric | lauc, adjusted_lauc, initial_accuracy, final_accuracy, improvement |
| `model_metrics` | seed, model, metric, n_tasks_defined | mean over the five tasks |
| `retention` | seed, model, adaptation_task, boundary, n_previous_tasks, previous_tasks | retention |
| `forgetting_tasks` | seed, model, boundary, boundary_aliases, boundary_index, task_index, task_group, eligible_since, n_prior_observations, max_prior_accuracy, max_prior_boundary, accuracy, headline | `F(i, t)` |
| `forgetting_groups` | seed, model, boundary, boundary_aliases, boundary_index, task_group, n_tasks, task_indices, headline | mean forgetting of the group |
| `source_accuracy` | seed, model, trained_on_source_tasks, correct, total | pre-adaptation source accuracy |
| `source_phase_accuracy` | seed, model, boundary, task_index, correct, total | accuracy after each source task (A) or at `source_end` (B, C) |
| `source_comparability` | seed, correct_b, correct_c, total, accuracy_b, accuracy_c, difference, abs_difference, difference_correct, limit_correct, within_tolerance | no `value` column |
| `paired_seed_metrics` | seed, metric, role, quantity (`B`, `C`, `B_minus_C`) | primary `lauc`, and secondary adjusted LAUC, initial, final, improvement, headline retention, headline forgetting by group |
| `grad_norm_summary` | seed, model, phase, level, task_index, statistic, count, objective, cross_model_comparable | mean, sd, median, max, first_update |
| `diagnostics_summary` | seed, model, boundary, moment, layer, metric, width, zero_matrix | dead_fraction, dead_units, effective_rank, normalized_effective_rank, for `hidden_1`, `hidden_2`, and `all` |

### Aggregate output

`primary_paired_lauc.json` (the statistics above), `secondary_paired.json` (B, C, and B - C per metric, descriptive), `source_comparability.json` (every seed, the number within tolerance, the seeds outside it), `summaries.json` (cross-seed mean and spread of every processed table, for every model including the reference models A and D), `seed_status.json` (complete, failed, absent, incomplete, and unexpected seeds, with reasons and digests), and `inputs.json` (configuration checksum and the manifest checksum of every input seed).

## Commands

Run the tests (sequential, warnings as errors, with passed, failed, errors, and skips reported separately):

```
$env:FLUCTLIGHT_WORK_ROOT = "<work-directory>"
.\.venv\Scripts\python.exe tests/run_suite.py --warnings-as-errors
```

Aggregate the stored seeds of a run, without training and without PyTorch:

```
$env:PYTHONPATH = "experiments/CC-001"
.\.venv\Scripts\python.exe -m cc001.aggregate --run-dir <results_root>/protocol/<run_id> [--name aggregate]
```

Recompute one seed's metrics from its stored raw records:

```python
from cc001.config import load_config
from cc001.results import load_seed_directory   # verifies the manifest
from cc001.seedmetrics import compute_seed_metrics
```

Run one synthetic seed through the pipeline into a bundle and store it (this is what a future entry point calls):

```python
from cc001.seedrun import run_seed_safely
from cc001.results import ResultStore

bundle = run_seed_safely(cfg, data_context, budget)          # never raises for a pipeline failure
store = ResultStore(results_root, protocol=budget.protocol, run_id="<run id>")
store.open_run(config_sha256=cfg.config_sha256, protocol_revision=cfg.revision, required_seeds=cfg.experimental_seeds)
store.write_seed(bundle, cfg.analysis)
```

## Not built yet: the experiment entry point

No program runs the full experiment. Before a smoke or pilot run, `cc001/run.py` must be written. It has to:

1. Load the configuration, resolve and check the roots, redirect temporary files, and apply the thread settings before any parallel work.
2. Load the training pool through the checked MNIST reader, build the split, the probe, and the seed's eight permutations, and build a `DataContext` with `strict_protocol_sizes=True` for protocol runs. A smoke run uses the `[smoke]` sizes and `strict_protocol_sizes=False`, with an explicit non-protocol budget, and its output is labeled synthetic.
3. Never read the test files. The lock stays until the three unlock conditions in the configuration are met.
4. Check free memory against the 1024 MiB floor before the seed starts, and run each seed in its own process.
5. Call `run_seed_safely`, then `ResultStore.write_seed`, skip seeds whose directory is already sealed, and refuse to reuse an incomplete one.
6. Save one final state per model under the work root, never inside the repository.
7. Write the run record fields that `baseline.toml` lists, and run the aggregate command after all seeds.

## Judgment calls

- **Model D's source accuracy** is reported with `trained_on_source_tasks` false, because D never trains on a source task.
- **Boundary name for merged states.** The merged observation is reported as `pre_adaptation` with the other name as an alias.
- **Slack of 1e-12** at the practical-effect bounds, as described above.
- **Probe chunk size** (100) is an implementation setting. It does not change a dead-unit count, and rank values differ only by floating-point rounding.
- **Failed seeds** get no processed tables, so a partial result cannot be mistaken for a complete one.
