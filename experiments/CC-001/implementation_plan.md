# CC-001A implementation plan

Build plan for the CC-001A baseline, revision 2. It does not repeat the design. See the [CC-001 protocol](README.md) for the design and open items, [`configs/baseline.toml`](configs/baseline.toml) for parameters, and [`metrics.md`](metrics.md) for definitions. Items tagged [On] are open items in the protocol.

Status: protocol revision 2 is frozen. Stages run in order. Do not start a stage until the acceptance checks of the previous stage pass. Each stage needs separate authorization.

## Prerequisites

### Dependencies

Installed in `.venv/`: `torch==2.15.0+cpu` and `numpy==2.4.6`, with their dependencies. **No new dependency is needed, and none is installed.**

| Need | Tool |
| --- | --- |
| Read `baseline.toml` | `tomllib`, in the Python 3.11 standard library |
| Automated tests | `unittest`, in the standard library |
| MNIST download, decompression, parsing, and checksums | `urllib`, `gzip`, `struct`, and `hashlib` from the standard library, with NumPy |
| Peak memory measurement | `ctypes` call to the Windows process memory API, from the standard library. If that is not practical, record free physical memory before and after each phase. |

Not used: PyYAML, torchvision, pytest, psutil. Adding any of them needs the owner's approval.

When the first code is committed, add a requirements file that pins every direct dependency exactly (`torch==2.15.0` from the CPU index, and `numpy==2.4.6`), and confirm that a fresh `.venv` installs from it.

### Environment and storage

- Call the project interpreter explicitly: `.\.venv\Scripts\python.exe`.
- Set `FLUCTLIGHT_DATA_ROOT` and `FLUCTLIGHT_WORK_ROOT` to folders on D: before any run. Point `TMP` and `TEMP` at a folder under the work root for the run's process. Datasets, caches, temporary files, and final model states then stay off C:.
- Raw results go under `experiments/CC-001/results/`. They are small and tracked. The `.gitignore` already excludes `data/`, `checkpoints/`, and common weight formats.

### Open items

All open items O1 to O15 are resolved in the frozen revision 2. A change after any outcome has been observed needs a new revision and a log entry.

## Layout

Confirmed at stage 1. Stage 1 split the single data module into small modules. Later stages add the remaining files. Keep modules small and avoid extra abstraction.

```
experiments/CC-001/cc001/
    config.py        TOML loading and validation                          (stage 1)
    resources.py     data and work roots, disk checks, temp redirection   (stage 1)
    rng.py           deterministic random streams                         (stage 1)
    hashing.py       checksums and canonical JSON                         (stage 1)
    mnist.py         training-file download, IDX parsing, test-split guard (stage 1)
    splits.py        stratified split and diagnostic probe                (stage 1)
    permutations.py  per-seed task permutations                           (stage 1)
    batches.py       minibatch streams and input assembly                 (stage 1)
    prepare.py       dataset preparation and the Stage 1 integration check (stage 1)
    models.py        MLP, controlled initialization, state access, freezing   (stage 2)
    losses.py        distillation loss and supervised control loss            (stage 3)
    datacontext.py   one seed's data, batch preparation, data isolation        (stage 4)
    optimizers.py    Adam construction, independence and step-count checks    (stage 4)
    train.py         one optimizer update, update budgets, unfreezing         (stage 4)
    evaluation.py    validation accuracy counts                               (stage 4)
    records.py       raw record types and the trained-task ledger             (stage 4)
    failures.py      failure types and sanitized reports                      (stage 4)
    pipeline.py      seed orchestration, transition, observer hooks           (stage 4)
    metrics.py            LAUC, per-curve metrics, comparability, retention, forgetting, Undefined (stage 5)
    activation_metrics.py dead-unit accumulator and activation effective rank, NumPy only     (stage 5)
    diagnostics.py        DiagnosticObserver: probe measurements at the pipeline boundaries   (stage 5)
    seedmetrics.py        processed tables of one seed from its raw records                   (stage 5)
    aggregation.py        cross-seed statistics and labels                                    (stage 5)
    results.py            result files: sealed directories, manifests, ResultStore             (stage 5)
    seedrun.py            run_seed and run_seed_safely: one seed into a result bundle          (stage 5)
    aggregate.py          command that aggregates stored seeds without retraining              (stage 5)
    run.py                the experiment entry point: data loading, memory preflight, per-seed process (not written yet)
tests/             unittest modules and tests/support.py, small fixtures under tests/fixtures/
```

Setup, environment variables, and dataset commands are in [`docs/environment-setup.md`](../../docs/environment-setup.md).

## Stage 1. Dataset utilities

Build:

- **Download.** Fetch the two training files named in `download_roles_before_test_unlock` over https with `urllib`, with the configured timeouts and size bound, to a temporary name under the data root on a non-system drive. The test files are not fetched before the test split is unlocked [O13]. Compute the SHA-256 of the downloaded bytes and compare it with the expected value in the configuration. On a match, move the file to its final name. On a mismatch, delete the temporary file, stop, and report. Do not use another source without approval. Recompute and compare the checksum of an existing file before using it. Record the URL, expected and observed checksums, sizes, and date. This stage is not run during the specification.
- **IDX validation** after decompression, before any use: magic numbers 2051 (images) and 2049 (labels); sample counts 60000 and 10000, with image and label counts equal; rows and columns 28 and 28; total length exactly `16 + count * 784` for images and `8 + count` for labels, with no trailing bytes; every label between 0 and 9, with all ten classes present; training class counts summing to 60000. Any failure stops the run.
- **Parsing.** Use `struct` with big-endian header fields and NumPy for the pixel data. Scale to `float32` by 1/255 [O7].
- **Split** [O3]. Compute per-class allocations for 10000 training and 2000 validation examples with exact integer arithmetic. The base allocation is `floor(target * class_count / 60000)`. Give each remaining unit to the class with the largest `(target * class_count) mod 60000`, resolving ties to the lower class label. Draw without replacement and without overlap from the training pool, classes in ascending order, using the `dataset_split` stream. Sort each subset by original index. Log the per-class counts and write the index arrays with their SHA-256 values.
- **Test split.** The test split stays locked [O13]. Stage 1 does not download, parse, or read the test files, and no loader for them exists until the unlock conditions in the configuration are met. A guard function refuses any request for them.
- **Permutations.** Eight per seed from the `permutation` streams. Check that each is bijective, all eight are distinct, and none is the identity [O4]. Write them with their SHA-256 values [O15].
- **Application.** Permute by column indexing on each minibatch. Do not store permuted copies.
- **Minibatch streams** [O5]. One stream per task from the `source_minibatch` and `adaptation_minibatch` streams. Each pass is a fresh shuffle from the same generator. The incomplete last batch of a pass is dropped, so a pass gives 78 batches. The sequence depends only on the seed, phase, and task.
- **Probe selection** [O8]. 50 validation examples per class, classes in ascending order, with positions and dataset indices preserved. Within each seed, the probe uses that seed's third source-task permutation, for every model and diagnostic moment.

Acceptance: the split sizes and per-class allocations are exact, a tie case is resolved to the lower class label, the subsets are disjoint, the split is identical across seeds, permutations are identical for the same seed and differ across seeds, a repeated stream gives identical batches, and corrupted synthetic IDX bytes are rejected.

Status: complete. Approved by the research workspace on 2026-11-29. Results are recorded in the [research log](../../research/research_log.md) and in `results/dataset/`.

## Stage 2. Model architectures

Build:

- A configurable MLP with ReLU hidden layers and raw-logit output, built from `layer_sizes`.
- Default PyTorch linear-layer initialization, driven by a seeded generator from the `teacher_init` and `student_init` streams [O14].
- One student initialization per seed, copied to B, C, and D.
- Trainable parameter count with an assertion against the configuration (269322 and 55050).

Acceptance: counts match, B, C, and D have identical initial parameters within a seed, A's initialization is independent of the student's, and the same seed gives identical parameters.

Implementation notes:

- Parameters are drawn from a private `torch.Generator`, seeded from the configured entropy with the documented rule (the first 64-bit `SeedSequence` word, masked to 63 bits). Building a model restores the global PyTorch random state, so no other stream moves.
- The teacher and one canonical student state come from their own streams. B, C, and D each receive a separate copy, with independent storage.
- Interfaces: `forward` (raw logits), `hidden_activations` and `forward_with_hidden` (post-ReLU activations, no gradient tracking, nothing stored on the model), `count_trainable_parameters`, `get_state` and `set_state`, `state_sha256` (a layout-independent digest), and `freeze` and `is_frozen`.
- No checkpoint is written. The model module holds no effective-rank or other metric code. Those are in stage 5.

Status: implemented and awaiting research review.

## Stage 3. Distillation loss

Build `(1 - alpha) * CE + alpha * T^2 * KL` with `T = 2.0` and `alpha = 0.5`. CE uses raw student logits. KL is the divergence from the teacher's temperature-softened distribution to the student's, with `batchmean` reduction. The teacher runs without gradients.

Acceptance: the loss matches a hand computation on a small fixed example. `alpha = 0` equals plain cross-entropy. The `T^2` factor is applied. Teacher parameters receive no gradients and are unchanged after a distillation step.

Implementation notes:

- The reference values in the tests come from the definitions of softmax, cross-entropy, and KL(teacher || student), computed with the standard library's `math` module, not from PyTorch.
- `distillation_loss` returns the total, which keeps its graph for back-propagation, and the components `ce`, `kl`, `scaled_kl`, `weighted_ce`, and `weighted_kl`, which are detached. Temperature and alpha have no defaults. Invalid shapes, label types, temperatures, and alphas raise `LossError`.
- `infer_teacher_logits` computes the teacher output without a graph and refuses a teacher that is not frozen. The distillation loss refuses teacher logits that carry a graph.
- `cross_entropy_loss` is the whole loss of model C, and of every model during adaptation.

Status: implemented and awaiting research review.

## Stage 4. Training and adaptation pipeline

Build, for one seed:

1. Source phase. A trains on source tasks 0, 1, 2 in order, 100 updates each, with one Adam instance whose state is kept across the three tasks. It records validation accuracy on all previously encountered source tasks after each task. B and C each train for 300 updates in round-robin order over the three source tasks, using the same batch sequences, each with one Adam instance for all 300 updates [O6]. Freeze A afterward.
2. Pre-adaptation record: validation accuracy of all four models on all eight tasks, source-task comparability for B and C [O1], diagnostics, and parameter counts.
3. Adaptation phase. Immediately before adaptation, create a new Adam instance for each of A, B, C, and D, with no carried state. Train each model on adaptation tasks 1 to 5 in order, 100 updates each, with cross-entropy and identical batch sequences. Keep each model's optimizer across the five tasks. Do not use the teacher or earlier task data [O11].
4. Record accuracy at updates 0, 10, 25, 50, 75, 100 for each adaptation task, and accuracy on all trained tasks at each task boundary.
5. Record the gradient norm at every update, before the optimizer step.
6. Time each training phase separately, excluding evaluation.
7. Save one final state per model, under the work root.

Process settings: `torch.set_num_threads(2)` and `torch.set_num_interop_threads(1)` at process start, before parallel work. Enable deterministic algorithms. Use no DataLoader workers. Run seeds one after another in separate processes.

Implementation: see [`training_pipeline.md`](training_pipeline.md). The pipeline is implemented and tested on small synthetic data with a reduced, explicitly non-protocol budget. The full protocol budget (2900 updates per seed, 14500 over five seeds) is computed and asserted but has not been run.

Status: complete. Approved by the research workspace on 2026-11-29, with these decisions: a 1024 MiB free-memory floor, models adapted one after another, separate source-end and pre-adaptation records, raw per-update gradient L2 norms, explicit non-protocol labeling of reduced budgets, and a memory skip that invalidates a complete validation.

Acceptance: update counts are 300 for each source-phase model and 500 per model for adaptation. The optimizer-state policy holds. Within a seed, B and C see identical source batches, and all four models see identical adaptation batches. Model D has no source training. The test split is never loaded.

## Stage 5. Evaluation metrics

Build the definitions in `metrics.md`: accuracy; LAUC and the paired difference; the reporting of direction, practical magnitude, and uncertainty against the two-sided bounds [O2]; source-task comparability in integer form [O1]; initial and final accuracy; improvement; baseline-adjusted LAUC and its consistency identity; retention; forgetting with boundaries, eligible history, and signed values [O9]; dead fraction; effective rank with the zero-matrix rule; gradient norm summaries; parameter count; and runtime. Build the cross-seed statistics with the fixed critical value 2.7764451 and sample standard deviation.

Acceptance: see the metric tests in stage 6. Raw per-measurement records are written unmodified. Derived tables are separate files that name their sources.

Implementation: see [`results_and_metrics.md`](results_and_metrics.md) for the exact definitions as implemented, the edge cases, the result file formats, and the commands. Stage 5 also builds the diagnostic observer for the pipeline, the cross-seed statistics, the result recorder, and the command that aggregates stored results (`cc001.aggregate`), which stage 10 then uses. It is tested on synthetic fixtures and on a reduced synthetic pipeline run only. No real-data training has been run, and the locked test split is untouched. The experiment entry point (`run.py`) is not part of Stage 5. Its requirements are listed in `results_and_metrics.md`.

Status: implemented and awaiting the independent correctness audit.

## Stage 6. Automated tests

Tests run with the standard library: `.\.venv\Scripts\python.exe -m unittest discover -s tests`. Tests need no network and no downloaded data. Use synthetic arrays and small fixtures.

Cover:

- Dataset acquisition: checksum match and mismatch handling with synthetic files, including deletion of the temporary file and a stop on mismatch.
- IDX validation: accepts well-formed synthetic data. Rejects wrong magic numbers, wrong counts, wrong dimensions, labels outside 0 to 9, truncated data, and trailing bytes.
- Splits: exact sizes, per-class allocation by exact integer arithmetic, a constructed tie resolved to the lower class label, disjointness, stratification, invariance across experimental seeds, preserved indices.
- Permutations: bijective, distinct, non-identity, deterministic, differing across seeds, unaffected by consuming other streams.
- Minibatch streams: determinism, pass exhaustion and reshuffle from the same generator, dropped last batch, independent streams per task, equal sequences for equal stream keys.
- Models: parameter counts, identical B, C, D initialization, independent teacher initialization.
- Loss: hand-computed example, `alpha = 0` case, `T^2` scaling, frozen teacher.
- Training: teacher and student optimizer state kept through the source phase, a new optimizer with empty state before adaptation, state kept across adaptation tasks, update counts.
- Metrics:
  - LAUC for constant, linear, and hand-computed curves, with weights summing to 1.
  - Adjusted LAUC against a hand computation, and the identity `Delta_adj = Delta - (mean initial_B - mean initial_C)`.
  - Source comparability at exactly 120 and 121 correct-count differences.
  - Forgetting on constructed accuracy histories, including a negative value that stays signed and unlabelled, an eligible history that begins after training, boundaries for the teacher's source tasks, and exclusion of tasks never trained on. Model D has no source-task forgetting.
  - Retention is missing for model D at k = 1.
  - Dead fraction on constructed layers.
  - Effective rank for the zero matrix (0), a rank-one matrix (1), and an orthogonal-column matrix (its width).
  - The paired t interval against a hand computation, and the direction, magnitude, and position labels, including the case where the interval lies within the bounds and the case where it overlaps them.
- Guard: the test split cannot be loaded without the explicit unlock.
- Settings: thread counts and deterministic mode are applied.
- Configuration: `baseline.toml` loads with `tomllib`, and its parameter counts, update counts, and curve grid agree with the layer sizes and the definitions.

Acceptance: all tests pass on CPU without network access.

## Stage 7. Reduced smoke experiment

Run the full pipeline with the `smoke` settings in the configuration: seed 7, 1000 training and 200 validation examples, 5 updates per task, a three-point curve grid, and a probe of 100. The smoke run reads only the official training split. It never touches the test split. Check:

- Every code path runs and the output files are complete.
- The same seed run twice gives identical raw records on the same machine and thread count.
- No test-split access occurs.
- Peak memory and runtime are plausible for a CPU-only machine with limited free RAM.

Smoke outputs are engineering checks. They are not scientific results and are not used to choose settings. Keep them on the work root and do not track them.

## Stage 8. Single-seed resource assessment

Run seed 42 at full protocol settings. Record wall-clock time per phase, peak process memory, free memory at the start, and disk written. Use the numbers to plan the five-seed run on this machine, including any need to close other applications.

Rules:

- Do not change training or evaluation parameters in response to accuracy results.
- If resources force a change that affects training, stop and write a new protocol revision with the reason before continuing.
- If the protocol is unchanged, keep the output as the seed 42 pilot data. Do not re-run it to obtain a different outcome.

## Stage 9. Complete five-seed pilot

Run seeds 42 to 46 one after another with the unchanged protocol, on validation data only. Store raw measurements and one run record per seed. Append a dated entry to `research/research_log.md` for the pilot, including negative or inconclusive outcomes. Failed runs are kept and logged with the failure. Seeds that exceed the source-performance tolerance are kept.

Acceptance: five complete runs with run records, matching configuration hashes, and recorded software versions and hardware.

## Stage 10. Result aggregation and reporting

Use `aggregate.py` (built in stage 5) to produce, from the raw files:

- The five paired differences, their mean, standard deviation, and the descriptive 95% interval, with direction, practical magnitude, and uncertainty reported separately against -0.02 and +0.02.
- The source-task comparability result for every seed, and the initial adaptation-task accuracies of B and C.
- Raw and baseline-adjusted LAUC together.
- Individual learning curves for every seed, task, and model, alongside any averages.
- Secondary metric tables, including source-task and adaptation-task forgetting reported separately.
- Parameter counts and runtimes, with teacher preparation, distillation, direct training, and adaptation separated.

State observations and interpretations separately. Report an interval that overlaps a bound as inconclusive. Do not call a within-bounds result equivalence. Mention the limits in `metrics.md` and the protocol.

## Gates and exclusions

- The test split is not part of stages 1 to 10. It is not used, downloaded, or parsed during dataset utilities, smoke testing, resource assessment, the pilot, or configuration selection, and validation data never substitutes for it. Final endpoint evaluation is a separate step. It needs all three unlock conditions in the configuration: the full validation pilot is complete, experimental configurations and model states are preserved, and final test evaluation is explicitly authorized [O13]. It is reporting only. Final states are saved at the end of adaptation so that step does not need a re-run.
- Hyperparameters, the primary metric, the practical-effect threshold, and exclusion rules do not change after the full pilot results are seen unless a new revision is documented.
- No intermediate checkpoints are stored. One final state per model per seed, about 1.7 MiB per seed for all four models, stays on the work root. A seed that is interrupted is run again from the start.
- No literature review work, no new hypotheses, and no change to the research questions belong to this plan. Model E is outside this plan.
