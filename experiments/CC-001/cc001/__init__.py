"""CC-001A baseline experiment: implementation package.

Stages 1 to 3 cover configuration loading, resource paths, MNIST training-file acquisition and parsing,
deterministic splits, task permutations, minibatch streams, model architectures, and the distillation
loss. Stage 4 is the controlled sequential training pipeline. Stage 5 is the scientific metrics,
cross-seed aggregation, and reproducible result recording.

Modules that import PyTorch: ``models``, ``losses``, ``optimizers``, ``train``, ``evaluation``,
``datacontext``, ``pipeline``, ``diagnostics``, and ``seedrun``. Every other module, including all metric,
aggregation, and result-file code, needs only the standard library and NumPy.
"""
