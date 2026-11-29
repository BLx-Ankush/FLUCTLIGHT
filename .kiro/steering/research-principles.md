---
inclusion: always
---

# Research principles

These rules apply to every change, experiment, and document in this repository.

The external research workspace decides scientific hypotheses, methodology, and research direction. Implementation work supports those decisions and does not replace them.

## Scientific authority

- Do not redefine, reword, or add research hypotheses. The recorded hypotheses are in `research/hypotheses.md`. Changes to them come from the research workspace.
- Treat every unverified scientific claim as a hypothesis. Approval of a hypothesis for testing does not establish its scientific validity.
- Do not claim discoveries. Report only results backed by raw measurements that appear in a run record.
- Do not claim artificial consciousness, subjective experience, or biological equivalence from ordinary neural-network experiments.
- Do not start an experiment until its protocol decisions are recorded (see Pre-registration).

## Data separation and leakage

- Define training, validation, and test data before training starts. Record the splits, the dataset version, and how each split was built.
- Use validation data for all hyperparameter and budget tuning.
- Never tune on test data. Never use test results to choose a method, setting, seed, or conclusion.
- Keep test examples out of training and out of any preprocessing fitted to training data.
- For CC-001, reserve future tasks and held-out scoring examples before training, as the protocol requires.

## Pre-registration

- Before observing any outcome, record these in the repository: task sequences, data splits, model sizes, training budgets, tuning allowances, paired seeds, scoring intervals, and practical equivalence margins.
- If a protocol parameter changes after any outcome has been seen, record the change, the reason, and the date. Keep the earlier results.

## Fair comparison

- Compare every proposed method against the baselines in the protocol. For CC-001, these are models A, B, and C.
- Match baselines on the parameters the protocol specifies: training examples, update budget, seeds, and tuning allowance.
- Report starting-score gaps between models before adaptation. Do not omit them.

## Measurements and reporting

- Preserve raw measurements exactly as produced. Store derived tables and plots in separate files that name their source.
- Never edit, drop, or re-run a result to make it fit a conclusion.
- Record negative, inconclusive, and failed runs in the research log.
- Keep observations separate from interpretations in every log entry and document.
- Report uncertainty across seeds with every summary. Show individual learning curves, not only averages.

## Run records

Each run record includes:

- date and repository commit hash
- dataset version and split definitions
- configuration file and every parameter value used
- random seeds
- software versions (Python, PyTorch, NumPy, and other packages) and hardware
- the exact command used
- paths to raw measurement files
- departures from the protocol

Append run records to `research/research_log.md` as dated entries. Do not edit existing entries.

## Citations

- Add a citation only after confirming the source: title, authors, venue, year, and identifier (DOI, arXiv ID, or PMLR entry).
- Attribute literature claims to their source. Do not present them as results of this project.
