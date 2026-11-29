# CC-001 — Does compression preserve future learning?

**Status:** Planned. No runs or results.

## Models

| Model | Preparation on familiar tasks | Role |
| --- | --- | --- |
| A — original | Train a larger network on the initial tasks. Save its checkpoint. | Teacher for B and reference learner during adaptation. |
| B — distilled | Train a smaller student on the initial data with conventional distillation from a frozen copy of A. | Tests which aspects of A's later learning survive compression. |
| C — scratch | Train the same small architecture as B from random initialization on the initial data using task labels alone. | Controls for student size and provides an independent learning trajectory. |

## Proposed protocol

1. Reserve distinct future tasks and held-out scoring examples before training. Choose model sizes, paired seeds, task orders, tuning budgets, scoring intervals, and practical equivalence margins before looking at outcomes.
2. Prepare A, B, and C. Match B and C on initial training examples and update budget. Record familiar-task accuracy and teacher/student prediction agreement before adaptation. Report any starting gaps.
3. Continue training all three from their prepared checkpoints on identical future-task streams. Within each seed, match example order, batch size, number of updates, optimizer-state reset policy, and access to earlier data. Give each model the same tuning allowance using separate development data.
4. At update zero and fixed intervals thereafter, score held-out examples from new and familiar tasks. Plot new-task accuracy against examples seen. Summarize speed by the area under this curve over a common budget and retention by the change in each familiar-task score from its pre-adaptation value.
5. Report paired differences and uncertainty across seeds, alongside individual curves. Record parameter counts and time on the same hardware. Account separately for teacher preparation, distillation, scratch training, and subsequent learning so that the comparison includes the cost of creating each student.

## Decision after the baselines

Compare B with A to assess preservation and B with C to see whether distillation changes behavior at a fixed size. Read these comparisons alongside the starting scores. A marked initial mismatch limits what later differences can tell us about plasticity.

Consider model D, a student of the same size using a proposed learning-preservation method, only after documented A/B/C results identify a reproducible shortcoming. Specify the target metric then and reserve fresh evaluation tasks or sequences for confirmation. If the baselines show adequate preservation, record that finding. If they are inconclusive, resolve the uncertainty before designing D.
