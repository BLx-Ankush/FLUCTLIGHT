# Literature

These papers inform the design of CC-001. The question for further review is which studies already compare distilled and independently trained students as both continue learning on unseen tasks.

- **Hinton, Vinyals, and Dean (2015).** The authors describe transferring knowledge to a student through a teacher's output distribution. Use this as the basis for the conventional distillation baseline. [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- **Dohare et al. (2024).** The authors observed a declining ability to learn new tasks in the continual-learning settings they studied. This motivates measuring acquisition throughout a task sequence. [Loss of plasticity in deep continual learning](https://pubmed.ncbi.nlm.nih.gov/39169245/)
- **Prakash et al. (2026).** The authors studied how curvature at the start of a new task relates to subsequent learning difficulty. This suggests a possible diagnostic if the baseline learning curves diverge. [Spectral Collapse Drives Loss of Plasticity in Deep Continual Learning](https://proceedings.mlr.press/v306/prakash26b.html)

For each closer comparison found in the review, record the compression method, whether the teacher continued training, how student sizes and training budgets were matched, and which later-task metrics were reported. The novelty of the proposed comparison remains open.
