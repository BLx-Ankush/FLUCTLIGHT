# Cognitive Compiler

The Cognitive Compiler is a proposed way to reduce a learned neural system while preserving selected behaviors. Its conceptual inputs are a trained source model, a size or compute budget, and a specification of what the smaller model should preserve. Its intended outputs are a smaller learner and measurements showing where it tracks or departs from the source.

The first preservation target is the response to further training. [CC-001](../experiments/CC-001/README.md) compares learning curves on new tasks and retention on familiar ones. Later work could test responses to internal perturbations or apply the same questions to models of biological circuits. The choice of a reduction algorithm depends on baseline evidence.
