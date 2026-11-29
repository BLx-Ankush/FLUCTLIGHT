# Research hypotheses

## CC-001 — future learning after compression

**Open hypothesis.** A distilled student can reproduce the original network's performance on familiar tasks yet learn differently when both receive the same new examples. Here, learning dynamics means the change in held-out task scores over successive training updates, including changes in scores on earlier tasks.

**What would support it?** If familiar-task scores start within a prespecified tolerance, a reproducible difference in the subsequent learning curves would support the hypothesis for this setting. Compare both models with a directly trained student (Model C) of the same size as the distilled student. If both smaller models show similar deficits, capacity or a shared training choice could explain the gap.

**What would change the plan?** If uncertainty bounds place the original and distilled curves within the chosen practical margins, conventional distillation is adequate on those measures for the tested setting. Wide uncertainty or a large starting-score mismatch leaves the question open. Define the margins and analysis before inspecting outcomes.

A future proposed method (Model E, outside the scope of CC-001A) would need a specific, reproducible shortcoming to address. The [CC-001 protocol](../experiments/CC-001/README.md) sets the order of comparisons.
