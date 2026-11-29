# FLUCTLIGHT project context

Last updated 2026-11-29 for the CC-001A protocol freeze. The environment inspection record is in `docs/FL-000-initialization-report.md`.

## Purpose

FLUCTLIGHT is a long-term research program on efficient, persistent, adaptive artificial intelligence and human-machine neural interaction. It is in Phase 0: research planning. No models have been implemented or evaluated.

Research branches:

- **Cognitive Compiler** (`cognitive_compiler/`): reduce a trained network while preserving selected behavior. The first preservation target is the response to further training.
- **GENESIS** (`genesis/`): persistent artificial learners that keep learning across experiences. Planning only.
- **SYNAPSE** (`synapse/`): low-latency brain-computer interface. Planning only. Independent of CC-001.

## Roles

- The external research workspace decides hypotheses, methodology, research direction, and protocol parameters.
- Implementation contributors handle implementation, testing, experiment execution, debugging, reproducibility, and technical documentation.

## Decisions recorded (2026-11-29)

1. NumPy is a direct dependency.
2. CC-001 is the parent experiment directory. CC-001A is the baseline investigation conducted within `experiments/CC-001/`.
3. The CC-001 hypothesis keeps the label "Open hypothesis". Approval of a hypothesis for testing does not establish its scientific validity.
4. The research workspace will complete the literature review.
5. Experiments are CPU-compatible. Prefer D: for datasets, caches, and experimental storage on the reference machine.

## Active experiment

- **CC-001** is the parent experiment directory, "Does compression preserve future learning?" (`experiments/CC-001/README.md`). The CC-001A protocol is frozen (revision 2). No runs or results exist.
- **CC-001A** is the baseline investigation conducted within `experiments/CC-001/` (decision 2).
- CC-001A Stages 1 (dataset utilities), 2 (model architectures), 3 (distillation loss), and 4 (the source-training and adaptation pipeline) are complete and committed. Stage 5 (scientific metrics, aggregation, and reproducible result recording) is implemented, tested on synthetic data only, and awaiting the independent correctness audit. The experiment entry point and Stages 6 to 10 have not started. No real-data training has been run.

CC-001 models:

| Model | Role |
| --- | --- |
| A, large teacher | Larger network trained on the source tasks. Teacher for B and reference learner. |
| B, distilled student | Smaller student distilled from a frozen copy of A using the source data. |
| C, directly trained student | Same architecture as B, trained from the same initial parameters as B on the same source data stream with supervised cross-entropy. |
| D, fresh student | Same architecture as B, with no source-task training. Reference only. |
| E | Reserved identifier for a future proposed method. Outside the scope of CC-001A. |

The primary comparison is B versus C. The design, parameters, metrics, and build plan are in `experiments/CC-001/` (`README.md`, `configs/baseline.toml`, `metrics.md`, `implementation_plan.md`).

## Protocol decisions

The research workspace supplied the CC-001A baseline decisions on 2026-11-29. They are recorded as revision 2 in `experiments/CC-001/configs/baseline.toml`: tasks and task order, data splits, model sizes, training budgets, seeds, scoring intervals, the common update budget for the learning-curve area, and a provisional two-sided practical-effect threshold of -0.02 and +0.02. No tuning allowance applies, because hyperparameters are fixed. Revision 1 was never committed.

Revision 2 was frozen on 2026-11-29 and resolves all open items O1 to O15. The final wording is in `experiments/CC-001/README.md`. Key decisions: a 0.02 source-performance tolerance, a two-sided threshold, proportional stratification, minibatch and optimizer-state rules, signed forgetting, model naming (A to D, with E reserved), a fixed diagnostic probe using each seed's third source-task permutation, the MNIST source with checksums, and recorded software versions. The official test split stays locked until the unlock conditions in the protocol are met.

## Repository state

- At inspection, branch `main` was at commit `488af12` ("Document FLUCTLIGHT research vision and CC-001 baseline protocol"). That was the only commit, and it matched `origin/main`.
- Before FL-000, the repository held nine Markdown documents and no code, tests, datasets, configuration, or CI workflows.
- The FL-000 commit `5218015` adds the initialization files. FL-001 moved the project guidance into `docs/` and removed the local development-tool configuration from tracking. Use `git log` for the history.

## Environment (measured 2026-11-29)

Reference environment for reproducibility. Other machines will differ.

- Windows 11 Pro with PowerShell. Git 2.52.0.
- CPU: Intel Core i3-1115G4, 2 cores, 4 logical processors.
- RAM: 7.67 GB total. About 1.2 to 1.5 GB free during checks.
- GPU: no GPU usable by PyTorch. Intel UHD integrated graphics only. No NVIDIA driver tools and no CUDA toolkit. Experiments are CPU-compatible (decision 5).
- Disk: C: has 4.7 GB free. D: has 133.6 GB free. Prefer D: for datasets, caches, environments, and experimental storage (decision 5).
- Base Python: CPython 3.11.9, 64-bit. The interpreter location is machine-specific and is not recorded in tracked files.
- Project environment: `.venv/` in the repository root (git-ignored). Packages: `torch==2.15.0+cpu`, `numpy==2.4.6`, and their dependencies.

## Open items

- Protocol revision 2 is frozen and all open items are resolved. Implementation proceeds stage by stage under separate authorization, following `experiments/CC-001/implementation_plan.md`. No new dependency is required.
- The CC-001 hypothesis is approved for testing (decision 3). Its label stays "Open hypothesis", and its wording does not change. Approval for testing does not establish scientific validity.
- The literature review belongs to the research workspace (decision 4). The open question is which prior studies compare distilled and directly trained students as both learn new tasks.
- The scientific evaluation metrics and the experiment runner do not exist yet. Dependencies are pinned in `requirements.txt`, and setup is documented in `docs/environment-setup.md`.
