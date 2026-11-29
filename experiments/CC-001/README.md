# CC-001 — Does compression preserve future learning?

**Status:** CC-001A baseline protocol, revision 2, frozen on 2026-11-29. All open items are resolved. Implementation proceeds stage by stage under separate authorization. No results exist.

CC-001 is the parent experiment. **CC-001A** is the baseline investigation within it. The hypothesis is open and unverified. See [research hypotheses](../../research/hypotheses.md).

| Document | Content |
| --- | --- |
| This file | Design, controls, protocol, and the resolved decisions |
| [`configs/baseline.toml`](configs/baseline.toml) | Every numeric parameter. This is the single source of truth for values. |
| [`metrics.md`](metrics.md) | Mathematical definitions of all metrics and the primary analysis |
| [`implementation_plan.md`](implementation_plan.md) | Ordered build plan, prerequisites, and gates |

**Revision rule.** Revision 2 replaces revision 1, which was never committed or frozen. No outcome has been observed under either revision. Revision 2 is frozen by the commit that introduces it. After any outcome has been observed, a change to the protocol needs a new revision number, the reason, and a dated entry in the [research log](../../research/research_log.md). Earlier results are kept.

## Models

All four models use ReLU hidden layers and output raw logits. Architectures and parameter counts here are for reading. The configuration is authoritative.

| Model | Name | Architecture and parameters | Preparation on familiar (source) tasks | Role |
| --- | --- | --- | --- | --- |
| A | Large teacher | 784 → 256 → 256 → 10, 269322 | Train sequentially on the source tasks. Freeze the final network. | Teacher for B and reference learner during adaptation. |
| B | Distilled student | 784 → 64 → 64 → 10, 55050 | Train on the source data with conventional distillation from the frozen A. | Tests which aspects of A's later learning survive compression. |
| C | Directly trained student | Same as B | Train from the same initial parameters as B on the same source data stream, with supervised cross-entropy alone. | Controls for student size and provides an independent learning trajectory. |
| D | Fresh student | Same as B | None. | Reference for an untrained student of the same size. |
| E | Reserved | Not defined | Not applicable. | Reserved identifier for a future proposed method. Outside the scope of CC-001A. |

The primary comparison is **B versus C**. A and D are reference learners and are not part of the primary comparison. Within each seed, B, C, and D start from identical initial parameters.

## Benchmark and controls

- **Benchmark.** Permuted MNIST, with 3 source tasks and 5 unseen adaptation tasks. Each experimental seed has eight deterministic, distinct, non-identity pixel permutations. All four models share the same permutations within a seed. A permutation is applied the same way to training, validation, and test inputs.
- **Reused images.** Every task reuses the same underlying MNIST images. The tasks are not independent datasets.
- **Data subsets.** A proportionally stratified training subset and a disjoint, proportionally stratified validation subset are drawn once from the official training split, with a fixed split seed. Class allocation uses exact integer arithmetic. Remainders go to the largest fractional parts, and ties go to the lower class label. Both subsets have their exact sizes. Selected indices and the split seed are preserved. The subsets are the same for every experimental seed.
- **Diagnostic probe.** 500 fixed validation examples, 50 per class, selected deterministically with their indices preserved. Within each seed, the probe is passed through that seed's third source-task permutation. All models and all diagnostic moments in the seed use this same probe distribution. Diagnostics are measured before adaptation and after each adaptation task. They are probe-dependent and do not establish causality.
- **Test data.** The official test split is locked. It is not used, downloaded, or parsed during dataset utilities, smoke tests, resource assessment, pilot runs, or configuration selection. Validation data is never substituted for it. It is unlocked only when (1) the full validation pilot is complete, (2) experimental configurations and model states are preserved, and (3) final test evaluation is explicitly authorized. Then it is used for final endpoint reporting only.
- **Dataset source.** The four compressed IDX files come from a fixed mirror and are checked against recorded SHA-256 values at first download. Parsed files are checked for magic numbers, counts, dimensions, label range, and exact length. See `dataset.acquisition` and `dataset.idx_validation` in the configuration. Before the test split is unlocked, only the two training files are downloaded.
- **Minibatches.** Each task has its own independent deterministic stream. Incomplete minibatches are dropped. When a shuffled sequence is exhausted, the same stream deterministically generates the next one. Within a seed, B and C receive identical source minibatches, and all four models receive identical adaptation minibatches.
- **Optimizer state.** The teacher keeps one Adam state across its three source tasks. Each student keeps one Adam state across its 300 source updates. Every model gets a new optimizer immediately before adaptation, and keeps it across the five adaptation tasks.
- **Independence of random streams.** Permutations, model initialization, and minibatch sampling use independent deterministic random streams. See `rng` in the configuration.
- **Statistical unit.** The five experimental seeds. Task-level observations within a seed are not independent.
- **Compute.** CPU only, sequential execution, deterministic minibatch streams, fixed thread counts, and data and working files on a non-system drive (D: on the reference machine).
- **Environment.** Python 3.11.9, `torch==2.15.0+cpu` (installed from the PyTorch CPU index), and `numpy==2.4.6` (installed from PyPI). The installed versions and sources are recorded under `environment` in the configuration, and every run records them again.
- **Dependencies.** The configuration loads with the standard-library `tomllib`. Tests use `unittest`. MNIST handling uses the standard-library `gzip`, `struct`, `urllib`, and `hashlib`, with NumPy and PyTorch. No new dependency is installed.

## Protocol

1. **Fixed design.** The task sequence, data splits, model sizes, training budgets, seeds, scoring intervals, and practical-effect threshold are recorded in the configuration before any outcome is observed. No hyperparameter tuning is performed. Every model uses the fixed settings. Validation data is used to measure learning, not to choose settings. Test data is not used.
2. **Prepare A, B, C, and D.** A trains sequentially on the source tasks. B and C train on the same round-robin stream of source minibatches, with the same initial parameters, update count, and minibatch order. D stays untrained. Record familiar-task accuracy and teacher and student prediction agreement before adaptation. Compare the mean pre-adaptation source-task accuracy of B and C for every seed against the 0.02 tolerance. Report the difference. Do not discard seeds or retrain models. If the tolerance is exceeded, report the imbalance as a limitation. Teacher forgetting and source-task differences among models are potential limitations and explanatory factors for later differences.
3. **Adapt.** Continue training all four models from their prepared states on the same adaptation tasks in the same order. Within each seed, match example order, batch size, number of updates, and optimizer-state policy. No model has access to source or earlier-task data, and the teacher gives no supervision during adaptation.
4. **Score.** At update zero and at fixed intervals during each adaptation task, score held-out validation examples. Plot new-task accuracy against examples seen. Summarize speed by the normalized area under this curve (LAUC) over the common update budget. Report baseline-adjusted LAUC beside it as a secondary diagnostic. Summarize retention and forgetting at task boundaries. Report initial adaptation-task accuracies separately. See [`metrics.md`](metrics.md).
5. **Report.** Report the five paired differences, their mean, sample standard deviation, and descriptive 95% interval. State direction, practical magnitude, and statistical uncertainty separately, against the two-sided bounds of −0.02 and +0.02. A difference inside the bounds does not establish equivalence. Show individual curves alongside any averages. Record parameter counts and time on the same hardware. Account separately for teacher preparation, distillation, direct training, and subsequent learning, so that the comparison includes the cost of creating each student.

## Decision after the baselines

Compare B with A to assess preservation, and B with C to see whether distillation changes behavior at a fixed size. Read these comparisons alongside the starting scores. A marked initial mismatch limits what later differences can tell us about plasticity. An inconclusive result is not evidence that the models are equivalent.

Consider a future proposed learning-preservation method, a student of the same size reserved as Model E, only after documented results for the baselines identify a reproducible shortcoming. Model E is outside the scope of CC-001A. Specify the target metric then and reserve fresh evaluation tasks or sequences for confirmation. If the baselines show adequate preservation, record that finding. If they are inconclusive, resolve the uncertainty before designing Model E.

## Limitations recorded in advance

- Fixed data subsets. Seed-to-seed variation does not include sampling of the training and validation subsets, so results apply to these subsets.
- Reused underlying images across tasks, and a single small benchmark with one architecture family.
- Five seeds, a six-point learning-curve grid, and a descriptive interval whose normality assumption cannot be checked.
- Possible differences in source-task accuracy among B, C, and the teacher. Seeds that exceed the 0.02 source-performance tolerance are kept and reported as limited.
- Neither raw nor adjusted LAUC alone establishes intrinsic neural plasticity.
- Diagnostics depend on the fixed probe and its permutation, and do not establish causality.
- Reproducibility depends on pinned library versions, and floating-point results can depend on the machine and thread count.

See also the interpretation limits in [`metrics.md`](metrics.md).

## Resolved decisions

All items were resolved by the research workspace for revision 2. The table gives the final wording.

| ID | Item | Decision |
| --- | --- | --- |
| O1 | Starting performance comparability | Source-task comparability means an absolute difference of at most 0.02 between the mean pre-adaptation source-task accuracies of B and C. Report this difference for every seed. Do not discard seeds or retrain models. If the tolerance is exceeded, report the imbalance as a limitation. Report initial adaptation-task accuracies separately. |
| O2 | Practical-effect threshold | Provisional two-sided threshold of −0.02 and +0.02 normalized LAUC. Report the mean paired B−C difference, per-seed differences, sample standard deviation, and descriptive 95% paired t interval. Report direction, practical magnitude, and statistical uncertainty separately. Do not claim equivalence because an observed difference is within the threshold. |
| O3 | Stratified sampling | Proportional class allocation, with the 60000-example class counts as the basis, for both subsets. Exact integer arithmetic. Largest-remainder rounding, with ties resolved to the lower class label, giving exactly 10000 and 2000 examples. Drawn from the official training split without replacement or overlap. Indices and split seed preserved. |
| O4 | Identity permutation | All eight permutations are random, pairwise distinct, and none is the identity. |
| O5 | Partial minibatches | Drop incomplete minibatches. On exhausting a shuffled sequence, the same stream deterministically generates the next one. One independent deterministic stream per task. Matched B and C source minibatches and matched adaptation minibatches across all four models. |
| O6 | Optimizer state | Teacher Adam state kept across its three sequential source tasks. Student optimizers kept throughout their 300 source updates. All four optimizers reset immediately before adaptation and kept across the five adaptation tasks. |
| O7 | Input scaling | Divide pixel values by 255. No mean and standard-deviation standardization. |
| O8 | Diagnostic probe | 500 fixed validation examples, 50 per class, selected deterministically with indices preserved. Within each seed, the third source-task permutation is applied to the probe. The same probe distribution is used for all models and all diagnostic moments in the seed, and it does not change with the last-trained task. Measured before adaptation and after each adaptation task. Diagnostics are probe-dependent and do not establish causality. |
| O9 | Forgetting | F(i,t) is the maximum accuracy at eligible prior evaluation boundaries minus the accuracy at boundary t. Eligible history begins only after the model has trained on the task. Tasks never trained on are excluded. Source-task and adaptation-task forgetting are reported separately. Values are signed and not clipped. A negative value means performance exceeds the previous recorded maximum. It is not automatically labelled backward transfer. |
| O10 | Model naming | A: large teacher. B: distilled student. C: directly trained student. D: fresh student. E: reserved identifier for a future proposed method, outside CC-001A. Stale references updated. Research questions and open-hypothesis status unchanged. |
| O11 | Scope of adaptation and access to earlier data | All four models adapt. No replay of earlier-task data. No teacher supervision. |
| O12 | MNIST source | Mirror `https://ossci-datasets.s3.amazonaws.com/mnist/`, four compressed IDX files, SHA-256 values as recorded in the configuration. Download validation and IDX validation procedures are recorded. The checksums were supplied by the research workspace and are first verified at the first download. A mismatch stops the run. |
| O13 | Final test evaluation | The official test split stays locked until the full validation pilot is complete, experimental configurations and model states are preserved, and final test evaluation is explicitly authorized. It is not used, downloaded, or parsed during dataset utilities, smoke testing, or configuration selection. |
| O14 | Parameter initialization | PyTorch default linear-layer initialization. One student initialization per seed, copied to B, C, and D. Independent teacher initialization. |
| O15 | Reproducibility scope | Record the exact installed PyTorch version with its CPU build suffix, the NumPy version, the Python version, and the installation source of the dependencies. Keep the existing environment. Pin `numpy==2.4.6` and `torch==2.15.0+cpu`. Record thread settings. Persist split index arrays and the eight permutations per seed, with SHA-256 values, so that results do not depend on random-stream stability across library versions. Repeatability is checked on this machine only. |

Operational limits added when the protocol was frozen (network timeouts, a download size bound, and a minimum free disk space) are in the configuration. They do not affect experimental measurements.
