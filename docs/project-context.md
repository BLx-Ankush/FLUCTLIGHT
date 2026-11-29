# FLUCTLIGHT project context

Last updated 2026-11-29 during environment initialization (FL-000). The full inspection record is in `docs/FL-000-initialization-report.md`.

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

- **CC-001** is the parent experiment directory, "Does compression preserve future learning?" (`experiments/CC-001/README.md`). Its status is "Planned". No runs or results exist.
- **CC-001A** is the baseline investigation conducted within `experiments/CC-001/` (decision 2).
- CC-001A implementation has not started.

CC-001 models:

| Model | Role |
| --- | --- |
| A, original | Larger network trained on initial tasks. Teacher for B and reference learner. |
| B, distilled | Smaller student distilled from a frozen copy of A using the initial data. |
| C, scratch | Same architecture as B, trained from random initialization on the initial data with task labels only. |

## Protocol decisions not yet recorded

The CC-001 protocol requires these decisions before any outcome is observed. The repository records none of them. The research workspace owns them.

1. Definition of initial and future tasks, and the task order
2. Datasets and split definitions (training, validation, test, held-out scoring)
3. Model sizes for A, B, and C
4. Training budgets and tuning allowances
5. Paired seed set
6. Scoring intervals
7. Practical equivalence margins and the starting-score tolerance
8. The common budget for the area-under-curve speed metric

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
- Base Python: `D:\Python311\python.exe` (3.11.9, 64-bit).
- Project environment: `.venv/` in the repository root (git-ignored). Packages: `torch==2.15.0+cpu`, `numpy==2.4.6`, and their dependencies.

## Open items

- The protocol decisions above belong to the research workspace.
- The CC-001 hypothesis is approved for testing (decision 3). Its label stays "Open hypothesis", and its wording does not change. Approval for testing does not establish scientific validity.
- The literature review belongs to the research workspace (decision 4). The open question is which prior studies compare distilled and scratch students as both learn new tasks.
- No dependency manifest, tests, or code exist yet.
