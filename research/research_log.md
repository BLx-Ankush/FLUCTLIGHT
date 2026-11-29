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
