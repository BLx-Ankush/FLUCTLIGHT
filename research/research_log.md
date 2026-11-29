# Research log

## 2026-11-29 — Phase 0

Recorded the project vision and the CC-001 baseline plan. The first comparison will use the original network, a conventionally distilled student, and a student trained independently from scratch. A proposed method will be considered only after reviewing baseline evidence. No experiment has run.

**Next decision.** Choose the task sequence, data splits, model sizes, training budgets, seeds, and practical comparison margins. Record these choices before observing evaluation results.

**For each future run**, record the date, commit, dataset version and splits, configuration, seeds, software and hardware, command, and paths to raw measurements. Record departures from the protocol and distinguish observations from interpretations. Keep failed and inconclusive runs in the log.

## 2026-11-29 — CC-001A protocol specification (revision 1)

**Observation.** The research workspace supplied the CC-001A baseline decisions: Permuted MNIST with 3 source and 5 adaptation tasks, models A to D, training and distillation settings, the adaptation schedule, five experimental seeds, a normalized learning-curve area (LAUC) as the primary metric, and a provisional practical-effect threshold. These are recorded in `experiments/CC-001/configs/baseline.yaml`, `experiments/CC-001/metrics.md`, and `experiments/CC-001/README.md`. The build plan is in `experiments/CC-001/implementation_plan.md`. No code has been written and no experiment has run. No outcome has been observed.

**Open items.** The protocol lists thirteen open items (O1 to O13) where the instructions were silent. Each has a default recorded in the configuration. The starting-score tolerance (O1) was not supplied.

**Interpretation.** None. The hypothesis remains open and unverified.

**Revision rule.** Any change to the protocol after an outcome has been observed needs a new revision number, the reason, and a dated entry here.

## 2026-11-29 — CC-001A protocol specification (revision 2)

**Observation.** The research workspace resolved open items O1, O2, O3, O5, O6, O9, O10, and O12 and specified a secondary metric, baseline-adjusted LAUC. The configuration moved from `baseline.yaml` to `baseline.toml`, so the revision 1 entry above, which names `baseline.yaml`, refers to a file that was never committed and no longer exists. Revision 2 supersedes revision 1. Neither revision has been committed or frozen. Revision 2 also adds the dataset source, expected SHA-256 values, and IDX validation checks. The dataset has not been downloaded. The primary outcome, normalized LAUC with the paired B-minus-C difference, is unchanged. Items O4, O7, O8, O11, and O13 keep their proposed defaults provisionally. Items O14 (parameter initialization) and O15 (reproducibility scope) were added as provisional. No code has been written, no experiment has run, and no outcome has been observed.

**Wording updates.** Model names are now A (large teacher), B (distilled student), C (directly trained student), and D (fresh student). E is reserved for a future proposed method outside CC-001A. References in the top-level README, the hypothesis document, and the project context were updated. The research questions and the open-hypothesis status are unchanged.

**Interpretation.** None. The hypothesis remains open and unverified.

## 2026-11-29 — CC-001A protocol frozen (revision 2, final)

**Observation.** The research workspace approved decisions O1 to O15 for revision 2, with four corrections. O8: the diagnostic probe is 500 fixed validation examples (50 per class, indices preserved), and within each seed it uses that seed's third source-task permutation for all models and all diagnostic moments, rather than the last-trained task's permutation. O9: forgetting stays signed and unclipped, and a negative value means performance exceeds the previous recorded maximum, not automatically backward transfer. O13: the official test split stays locked until the full validation pilot is complete, configurations and model states are preserved, and final test evaluation is explicitly authorized. O15: the exact installed environment is recorded in the configuration (Python 3.11.9, `torch==2.15.0+cpu` from the PyTorch CPU index, `numpy==2.4.6` from PyPI). All other approved parameters are unchanged. All open items are resolved. Operational limits (network timeouts, a download size bound, and a minimum free disk space) were added to the configuration. They do not affect experimental measurements. The earlier revision 2 entry above describes the specification before these corrections and refers to items then marked provisional.

**Status.** Revision 2 is the final protocol revision. It is frozen by the commit that introduces it. No code has run for CC-001A, the dataset has not been downloaded, and no outcome has been observed.

**Interpretation.** None. The hypothesis remains open and unverified.

## 2026-11-29 — CC-001A Stage 1 complete (dataset infrastructure)

**Observation.** Stage 1 of the implementation plan was implemented and approved by the research workspace on 2026-11-29. It covers configuration loading and validation, resource paths, MNIST training-file acquisition and IDX parsing, deterministic stratified splitting, the diagnostic probe, task permutations, and minibatch streams. The protocol parameters of revision 2 were not changed.

- **Tests.** 101 automated tests passed. They need no network access.
- **Dataset files.** Only the two training files were downloaded, from the approved mirror. Both matched the approved SHA-256 values: train-images `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609` (9,912,422 bytes) and train-labels `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c` (28,881 bytes). The official test files were not downloaded, parsed, or read.
- **Subsets.** Training 10000 and validation 2000 examples, disjoint, with split seed 2026. Training class counts, classes 0 to 9: 987, 1124, 993, 1022, 974, 904, 986, 1044, 975, 991. Validation class counts: 197, 225, 199, 204, 195, 181, 197, 209, 195, 198. The diagnostic probe holds 500 validation examples, 50 per class. SHA-256 of the index arrays: training `3cc1b5395271b8f066606ab93d40143e50c4bd3a5608dc29276f971fcd671cb7`, validation `811c0b4b4c568415b922c65a1000649e64abddfee4fb496667b28077aa1df41f`, probe `a524adf163de55231b64402ec90d2a6e1dd7b5a7c79d8c2851411dc685dae3bf`.
- **Permutations.** For each of seeds 42 to 46, eight permutations were generated. All are bijective, pairwise distinct, non-identity, reproducible, and persisted with checksums.
- **Minibatches.** For every seed and task, two independently built streams gave identical sequences of 100 batches. Every batch holds 128 training examples and has no repeat within a pass. A pass holds 78 batches, so the 100-update budget spans a deterministic reshuffle.
- **Repeatability.** An offline re-run reused the verified files, and all persisted records were byte-identical.
- **Resources.** Peak process memory during preparation was about 96.5 MiB, and the decompressed training images take 44.9 MiB. Free physical memory was about 709 MiB. Persisted records total about 0.2 MB.
- **Operational limits.** The research workspace approved the bounded network timeouts, the 50 MB maximum download size, and the 2 GiB minimum free disk space as operational safeguards. They are not changes to the scientific methodology.

The records are in `experiments/CC-001/results/dataset/`.

**Interpretation.** None. The hypothesis remains open and unverified.

## 2026-11-29 — CC-001A Stages 2 and 3 complete (architectures and distillation loss)

**Observation.** Stages 2 and 3 of the implementation plan were implemented and approved by the research workspace on 2026-11-29. The protocol parameters of revision 2 were not changed. The approved implementation decisions are: the distillation loss rejects teacher logits that carry an autograd graph, non-finite logits are rejected, classification labels must be `int64`, the additive Stage 1 infrastructure changes are kept, and memory is checked before PyTorch is imported.

- **Architectures.** Teacher A is 784 → 256 → 256 → 10 with 269322 trainable parameters. Students B, C, and D are 784 → 64 → 64 → 10 with 55050 trainable parameters each. All use ReLU hidden layers, biases, raw output logits, and PyTorch's default linear-layer initialization. There are no extra layers, normalization, dropout, or regularization.
- **Controlled initialization.** For each seed, the teacher state comes from its own stream, and one canonical student state comes from the student stream. B, C, and D each receive a separate copy with independent storage. In all five seeds the three students have identical starting checksums, the teacher differs from the student, and repeated initialization is identical within the recorded environment. Model initialization does not move the global PyTorch or NumPy generators or the dataset and minibatch streams. SHA-256 of the initial states (teacher; canonical student shared by B, C, and D):
  - Seed 42: teacher `49a1068b9fde566af4e695bca193f4680db3bb751bebccec6a8bd256668071dd`, student `fc7d3b9467dd5e0beb59a4199f07076b809f19cc58f518f5a502e31c0d82a00a`.
  - Seed 43: teacher `11d4fc5a1028f4d92ac9f75cb48631135ec6edb48395534d2d60a6a23c9a9388`, student `1b3dc0f7ced3fd62e1d19c4344e2f90238cc5f62925847bf41f96080bec7d858`.
  - Seed 44: teacher `1f1390971724c9eaeeffdf27707e4c2793344bd04605a578ac2fd60dcda6d73c`, student `468a0af8f06c849c2e43b0cad177e6701b0d12532278359a633dbbb84c8b8c5c`.
  - Seed 45: teacher `4289afe45709ebbad548ad1fa77fda2904fb4c40b067c6da92d8bfe585b2c820`, student `7e7714a5a5f75a003aa7489487b9e1204334eab29580ec134de31e0fe07f7a40`.
  - Seed 46: teacher `f13243c924f6d924cc4335267bedbc78423ad8acf53babcda18d50c9dedb3f37`, student `a4856983a98940255e261d010af61f34dd8015f53b66a485aebbd496813fb265`.
- **Distillation loss.** The objective is `(1 - alpha) * CE + alpha * T^2 * KL(teacher || student)` with `T = 2.0`, `alpha = 0.5`, and `batchmean` reduction. On a small synthetic example it matched an independently computed reference (standard-library arithmetic) to about 1e-15. The `alpha = 0` case equals plain cross-entropy, the `alpha = 1` case equals the scaled divergence, and the reverse divergence direction gives a clearly different value. With a frozen teacher, no gradient reaches teacher parameters and the teacher state is unchanged. The supervised control loss for model C has no auxiliary term.
- **Tests.** 197 automated tests passed, with none skipped and with Python warnings treated as errors. Peak process memory during the suite was about 261 MiB. No model was trained and no real data was used for these checks.

**Interpretation.** None. The hypothesis remains open and unverified.

## 2026-11-29 — CC-001A Stage 4 complete (controlled sequential training pipeline)

**Observation.** Stage 4 of the implementation plan was implemented and approved by the research workspace on 2026-11-29. It connects the dataset utilities to the models and adds the source-training, transition, and sequential-adaptation pipeline. The protocol parameters of revision 2 were not changed. The approved implementation decisions are: an available-memory floor of 1024 MiB, model-by-model sequential adaptation, separate source-end and pre-adaptation records, raw per-update gradient L2 norms, explicit non-protocol labelling of reduced-budget runs, and the rule that a memory-related test skip means validation is incomplete.

- **No real-data training has been run.** Every run so far used a small synthetic dataset and an explicitly non-protocol budget (4 updates per source task, 5 per adaptation task, evaluation at updates 0, 1, 3, 5). The official test split was not accessed.
- **Synthetic run results.** Update counts per seed were 37 for models A, B, and C and 25 for model D, 136 in total. Each count matched Adam's own per-parameter step counter. Under the frozen protocol the required counts are 800, 800, 800, and 500 per model, which is 2900 per seed and 14500 over five seeds. These are computed from the configuration and have not been executed.
- **Controls verified on the synthetic runs.** The teacher's frozen checksum was unchanged through the training of B and C. Model D equalled its canonical initialization until adaptation. All optimizers were replaced at the transition, with no source-phase optimizer left alive, and parameters were identical across the transition. B and C received identical source minibatches, and all four models received identical adaptation minibatches. Update 0 of every adaptation task was evaluated before its first update. Students have one source boundary (`source_end`), and no per-task history was invented for them.
- **Repeatability.** Two runs of seed 42, including one in a separate process, gave the same SHA-256 digest of the record content: `87c60bd9680938588f7685ed4d7dc5a3515be170d6a71c2ee1fcd3c80d521f70`. Seed 43 gave a different digest.
- **Tests.** 333 automated tests passed, with none failed, errored, or skipped, and Python warnings treated as errors. Peak process memory was about 324 MiB. A focused mutation check injected 18 deliberate bugs into a scratch copy, and the suite caught all 18.

**Interpretation.** None. The synthetic results describe the code only. The hypothesis remains open and unverified.
## 2026-11-29 — CC-001A Stage 5 complete (metrics, aggregation, and result recording)
**Observation.** Stage 5 of the implementation plan was implemented and approved by the research workspace on 2026-11-29, on the basis of its reported verification results, with all reported judgment calls. The protocol parameters of revision 2, `metrics.md`, and the protocol document were not changed. Stage 5 turns the raw records of the training pipeline into the metrics defined in `metrics.md`, cross-seed statistics, and sealed result files. Aggregation reads stored files only and needs no PyTorch.
- **No real-data training has been run.** Every check used hand-built records or a small synthetic run with an explicitly non-protocol budget. The official test split was not accessed.
- **Implemented.** Normalized LAUC with unequal spacing and exact arithmetic, per-curve and per-task metrics, baseline-adjusted LAUC with its consistency identity, source-task comparability in integer form, retention over previously trained tasks, signed forgetting with eligibility from the trained-task ledger, dead-ReLU fraction accumulated over probe minibatches, activation effective rank (float64, centered, zero-matrix rule), gradient-norm summaries, paired cross-seed statistics, and a result recorder that keeps raw measurements, derived tables, deterministic metadata, and machine-dependent metadata apart.
- **Forgetting.** Repeated evaluations of one unchanged model state form a single observation, so they cannot create an extra boundary. The first eligible observation of a task is undefined, not zero. Source-task and adaptation-task forgetting are never pooled. Model D's source tasks never enter its forgetting.
- **Statistical reporting.** Four statements are kept separate: the observed direction, whether the descriptive interval includes zero, the observed practical magnitude, and whether the interval crosses either practical-effect threshold. Uncertainty about direction and uncertainty about practical magnitude are different statements. For example, the interval [-0.0396, -0.0004] excludes zero but crosses the negative threshold of -0.02. The interval is produced only when all five seeds have a value. The statistics are descriptive. They are not hypothesis tests, they make no statistical equivalence claim, and they draw no conclusion about plasticity loss or any general scientific conclusion.
- **Repeatability.** Attaching the diagnostic observer left the pipeline digest unchanged. It equals the Stage 4 digest `87c60bd9680938588f7685ed4d7dc5a3515be170d6a71c2ee1fcd3c80d521f70`.
- **Tests.** 620 automated tests passed, with none failed, errored, or skipped, and Python warnings treated as errors. Peak process memory was about 335 MiB. A focused mutation check injected 31 deliberate bugs into a scratch copy, and the suite caught all 31.
- **Not yet built.** The experiment entry point, the preservation of final model states, and run provenance records belong to the next implementation checkpoint.
**Interpretation.** None. The synthetic results describe the code only. The hypothesis remains open and unverified.
