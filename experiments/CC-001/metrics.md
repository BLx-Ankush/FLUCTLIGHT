# CC-001A metrics

Mathematical definitions for the CC-001A baseline, revision 2. Numeric parameters come from [`configs/baseline.toml`](configs/baseline.toml). The experimental design is in the [CC-001 protocol](README.md). Items tagged [On] refer to the open items in that protocol.

All accuracies and LAUC values are fractions on a scale of 0 to 1. All measurements use the validation subset until the protocol is locked. The test split is not used here.

## Notation

- `s` is an experimental seed. `S` is the set of five seeds, and `n = 5`.
- `m` is a model in {A, B, C, D}.
- Task indices run 0 to 7. Tasks 0, 1, 2 are source tasks. Adaptation task `k` (k = 1 to 5) has task index `2 + k`.
- `acc(m, t)` is the fraction of the 2000 validation examples that model `m` classifies correctly under task `t`'s permutation. The prediction is the argmax of the raw logits.
- `a_k(u)` is `acc` of the model on adaptation task `k` after `u` optimizer updates on that task. Evaluation points are `u` in {0, 10, 25, 50, 75, 100}.
- `U = 100` is the number of updates per adaptation task.

Update 0 of adaptation task `k` is the state at the end of adaptation task `k - 1`. For task 1 it is the pre-adaptation state.

## Primary metric: normalized learning-curve area under the curve (LAUC)

For one model, seed, and adaptation task `k`, with evaluation points `u_0 = 0 < u_1 < ... < u_5 = U`:

```
LAUC_k = (1 / U) * sum over i = 1..5 of  (u_i - u_(i-1)) * (a_k(u_i) + a_k(u_(i-1))) / 2
```

This is the trapezoid rule over optimizer updates, divided by `U`. It equals the weighted sum of the six accuracy values with weights:

| Update `u` | 0 | 10 | 25 | 50 | 75 | 100 |
| --- | --- | --- | --- | --- | --- | --- |
| Weight `w_u` | 0.05 | 0.125 | 0.20 | 0.25 | 0.25 | 0.125 |

The weights sum to 1, so a constant accuracy `c` gives `LAUC_k = c`, and LAUC lies between 0 and 1.

Per seed and model, the LAUC is the mean over the five adaptation tasks:

```
LAUC(m, s) = (1 / 5) * sum over k = 1..5 of LAUC_k(m, s)
```

The primary metric is raw LAUC. Revision 2 does not change it.

### Paired difference and summary [O2]

```
Delta(s) = LAUC(B, s) - LAUC(C, s)
```

Over the five seeds, report:

- The five values `Delta(42)` through `Delta(46)`.
- The mean `Delta_bar = (1 / n) * sum Delta(s)`.
- The sample standard deviation `sd = sqrt( sum (Delta(s) - Delta_bar)^2 / (n - 1) )`.
- A descriptive 95% paired t confidence interval: `Delta_bar +/- t * sd / sqrt(n)`, with `t = 2.7764451` (Student t, 4 degrees of freedom, 0.975 quantile).

A negative `Delta` means lower measured learning-curve performance for the distilled model (B) than for the directly trained model (C).

The seeds are the independent statistical units. The 25 task-level values are not independent observations. LAUC for models A and D is reported in the same way as reference values. They are not part of the primary comparison.

### Provisional practical-effect threshold

The provisional practical-effect threshold is two-sided, with bounds -0.02 and +0.02 normalized LAUC (two percentage points). It applies to the primary metric only. It does not apply to adjusted LAUC or to any secondary metric.

Report direction, practical magnitude, and statistical uncertainty as three separate statements:

| Statement | Content |
| --- | --- |
| Direction | The sign of `Delta_bar`. The number of seeds with `Delta(s) < 0`, `= 0`, and `> 0`. Whether the confidence interval contains 0. |
| Practical magnitude | Whether the point estimate `Delta_bar` lies below -0.02, between -0.02 and +0.02, or above +0.02. |
| Statistical uncertainty | The sample standard deviation, the confidence interval and its width, and the position of the interval relative to -0.02, 0, and +0.02. |

The position of the interval is reported with one of these descriptive labels:

| Interval position | Label |
| --- | --- |
| Entirely below -0.02 | Interval lies beyond the negative bound |
| Entirely above +0.02 | Interval lies beyond the positive bound |
| Entirely between -0.02 and +0.02 | Interval lies within the bounds. This does not establish equivalence. |
| Otherwise | Interval overlaps at least one bound. The result is inconclusive with respect to the threshold. |

These labels describe where the interval falls. They are not decision rules. No equivalence test is specified, so no equivalence claim is made. A point estimate inside the bounds is not evidence of equivalence. An inconclusive result is reported as inconclusive. The interval is descriptive, and no hypothesis test is specified.

### Source-task performance comparability [O1]

For model `m` and seed `s`, let `correct(m, s)` be the number of correct predictions summed over the three source tasks at the pre-adaptation point, out of `3 * 2000 = 6000` validation predictions. The mean pre-adaptation source-task accuracy is

```
S(m, s) = correct(m, s) / 6000
g(s)    = S(B, s) - S(C, s)
```

Source performance is comparable for seed `s` when `|g(s)| <= 0.02`. In integer form, `|correct(B, s) - correct(C, s)| <= 120`. Use the integer form to avoid floating-point comparison errors. The tolerance is inclusive.

Report, for every seed:

- `S(B, s)`, `S(C, s)`, the signed difference `g(s)`, `|g(s)|`, and whether it is within tolerance.
- The number of seeds within tolerance.
- The initial adaptation-task accuracies `a_k(0)` of B and C, per task and averaged over tasks, separately from source performance.

Rules:

- Do not discard any seed. Do not retrain any model to satisfy the tolerance.
- If the tolerance is exceeded for any seed, report the source-performance imbalance as a limitation of the comparison for that seed and for the pooled summary.
- The tolerance is not an inclusion criterion. The primary analysis always uses all five seeds.

## Secondary metrics

Per-task secondary values are computed for each model and seed, averaged over the adaptation tasks where they are defined, and then summarized over seeds as mean and sample standard deviation. Differences between B and C are reported descriptively in the same paired layout. No inference is made from secondary metrics.

### Initial and final adaptation-task accuracy

```
initial_k = a_k(0)        final_k = a_k(U)
```

### Learning improvement

```
improvement_k = a_k(U) - a_k(0)
```

### Baseline-adjusted LAUC

Calculated independently for each adaptation task `k`, then averaged over the five tasks per seed and model:

```
AdjLAUC_k = LAUC_k - a_k(0)
AdjLAUC(m, s) = (1 / 5) * sum over k = 1..5 of AdjLAUC_k(m, s)
```

Because the weights sum to 1, `AdjLAUC_k = sum over u of w_u * ( a_k(u) - a_k(0) )`. Its range is -1 to 1. A positive value means that accuracy during the task averaged above the task's starting accuracy.

The paired difference follows from the definitions and serves as a consistency check:

```
Delta_adj(s) = AdjLAUC(B, s) - AdjLAUC(C, s) = Delta(s) - ( mean_k a_k(0; B, s) - mean_k a_k(0; C, s) )
```

Report raw and adjusted LAUC together, both with the same paired layout. The adjusted metric is a secondary diagnostic. Neither metric alone establishes intrinsic neural plasticity:

- Raw LAUC includes the starting accuracy of each task, which reflects earlier training.
- Adjusted LAUC removes the starting level but is limited by ceiling and floor effects. A model that starts a task higher has less room to improve.
- For adaptation tasks 2 to 5, the starting accuracy already reflects earlier adaptation.
- Both depend on the learning-curve grid, the optimizer, and the benchmark.

### Average accuracy across previously trained tasks

Let `P_k(m)` be the set of tasks that model `m` trained on before adaptation task `k` began. For models A, B, and C it is the three source tasks plus adaptation tasks 1 to `k - 1`. For model D it is adaptation tasks 1 to `k - 1`.

```
retention_k(m) = (1 / |P_k(m)|) * sum over t in P_k(m) of acc(m, t) at the end of adaptation task k
```

`retention_k(m)` is undefined when `P_k(m)` is empty (model D, k = 1). Undefined values are recorded as missing and left out of averages. Tasks the model has never trained on never enter `P_k(m)`.

### Forgetting [O9]

**Boundaries.** Evaluation boundaries are the points at which accuracy on trained tasks is recorded:

- The pre-adaptation point, called boundary 0.
- The end of each adaptation task, called boundary `b` for `b = 1` to `5`.
- For teacher A only, the end of each source task. A trains on source tasks one after another, so it has a boundary after source task 0, after source task 1, and after source task 2. The last of these is boundary 0.

Accuracy points inside an adaptation task (updates 10 to 75) are not boundaries. B and C train on the three source tasks in an interleaved stream, so for them boundary 0 is the first boundary on each source task.

**Eligible history.** For task `i`, the eligible history of model `m` starts at the first boundary at which the model has finished training on `i`:

- Source task `i`, model A: the boundary after source task `i`.
- Source task `i`, models B and C: boundary 0.
- Adaptation task `j`: boundary `j`, the end of its own training.
- Model D has no source tasks.

Tasks the model has never trained on have no eligible history and are excluded.

**Definition.** For a task `i` and a boundary `t` later than the first eligible boundary `e_i`:

```
F(i, t) = max over eligible boundaries b with e_i <= b < t of acc(m, i) at b   -   acc(m, i) at t
```

A positive value means accuracy on task `i` fell from its best earlier recorded level. A negative value means accuracy at `t` exceeds the previous recorded maximum.

**Treatment of negative values.** `F` is signed and is not clipped at zero, so such values stay visible. A negative value is read only as performance exceeding the previous recorded maximum at the eligible boundaries. It is not labelled backward transfer, because the metric compares recorded accuracies and does not isolate the cause of a change. Report the per-task values. A mean over tasks can hide losses on some tasks behind gains on others, so means are always shown with the per-task values.

**Aggregation.** At a boundary `t`, source-task forgetting is the mean of `F(i, t)` over source tasks with an eligible history. Adaptation-task forgetting is the mean over adaptation tasks `j < t`. The two are reported separately and are never pooled. A group with no eligible tasks is missing. For example, adaptation-task forgetting is missing at boundary 1 for every model, because no adaptation task precedes it, and source-task forgetting is always missing for model D. The headline boundary is the end of adaptation task 5. Values at every boundary are recorded.

For model A, the source-task value at boundary 0 describes forgetting inside the teacher's own source phase. Report it together with the per-task source accuracies of A after each source task, and the source-phase accuracies of B and C. Differences in source-task accuracy among the models, and teacher forgetting, are potential limitations and explanatory factors for any difference in `Delta`.

### Dead ReLU fraction

Diagnostics use a fixed probe of 500 validation examples (50 per class), selected deterministically with their indices preserved [O8]. Within each experimental seed, the probe is passed through that seed's third source-task permutation (task index 2). This is the same probe distribution for all models and for all diagnostic moments in the seed. It does not change with the last-trained task. For hidden layer `l` with `d_l` units, let `h[n, i]` be the post-ReLU activation of unit `i` on probe example `n`.

```
unit i is dead  if  h[n, i] = 0 for every probe example n
dead_l = (number of dead units in layer l) / d_l
dead   = (total dead units over both hidden layers) / (total hidden units)
```

A unit with zero activation on every probe example counts as dead for that moment only. The measure does not show that the unit can never activate on other inputs. Moments are the pre-adaptation point and the end of each adaptation task.

### Activation effective rank

For hidden layer `l`, let `H` be the `500 x d_l` matrix of post-ReLU probe activations, and `H_c` the same matrix with each column's mean subtracted. Let `sigma_1 >= ... >= sigma_r` be the singular values of `H_c`, computed in float64.

```
p_i = sigma_i / sum_j sigma_j
erank(H) = exp( - sum_i p_i * ln(p_i) ),  with 0 * ln(0) = 0
```

For a non-zero matrix, `erank` lies between 1 and `min(500, d_l)`. A zero matrix has no singular-value distribution. Zero case: if `sum_j sigma_j <= 1e-12`, set `erank = 0.0` and flag the record as `zero_matrix`. This covers all-dead layers and layers whose units are constant across the probe. Report `erank` per hidden layer, and the mean over the two hidden layers as the headline value.

### Gradient L2 norm

At every optimizer update, after backpropagation and before the optimizer step, record

```
g = sqrt( sum over all trainable parameters p of || dL/dp ||^2 )
```

for the loss used in that update, on that minibatch, with no clipping. Source-phase values for model B use the distillation loss and are not directly comparable with the cross-entropy gradients of C. Adaptation-phase values use cross-entropy for every model. Report the raw per-update values, the mean over each adaptation task's 100 updates, and the value at each task's first update.

### Trainable parameter count

The number of trainable parameters, `sum of numel(p)`. Expected: 269322 for A and 55050 for B, C, and D. A mismatch stops the run.

### Training runtime

Wall-clock seconds from a monotonic clock, covering minibatch preparation, forward pass, backward pass, and optimizer step. Evaluation and diagnostics are excluded. Report separately for:

- teacher source training (A),
- distillation source training (B),
- direct source training (C),
- adaptation (A, B, C, and D separately).

The cost of producing student B is the sum of the teacher source time, the distillation time, and B's adaptation time. Also record total wall-clock time per seed, with the hardware and thread settings. Timings come from one machine under varying load, so treat them as descriptive.

## Interpretation limits

- Internal diagnostics (dead fraction, effective rank, gradient norms) are descriptive. Dead fraction and effective rank are probe-dependent: they describe the activations on the fixed probe and its permutation, and other inputs could give other values. They do not establish causality. Do not read correlations between them and LAUC as causal evidence.
- The six-point learning-curve grid is coarse. LAUC is an estimate that depends on the grid.
- Later adaptation tasks start from models that have already adapted to earlier tasks. LAUC averages over this order, which is the same for all models within a seed.
- Permuted tasks reuse the same underlying images. Results apply to this benchmark and to the 10000 and 2000 example subsets.
- The training and validation subsets are fixed across seeds. Seed-to-seed variation reflects model initialization, task permutations, and minibatch order. It does not reflect sampling of the data subsets.
- With five seeds, the t interval relies on an approximately normal distribution of paired differences. That cannot be checked with five values. The interval is descriptive.
- Floating-point results can depend on the NumPy and PyTorch versions, the CPU, and the thread count. Repeatability is checked on one machine only [O15].
- These definitions say nothing about subjective experience or biological equivalence.

## Raw record layout

Raw measurements are stored unmodified. Derived tables name their source files. Each record carries `seed`, `model`, `phase`, `task_index`, `update`, `metric`, and `value`, and each run has a run record with the fields listed under `run_record` in the configuration.
