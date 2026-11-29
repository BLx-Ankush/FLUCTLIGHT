"""Stage 2: the CC-001A MLP architectures and controlled initialization.

Every model is a plain multilayer perceptron: Linear layers with biases, a ReLU
after each hidden layer, and raw logits at the output. There is no
normalization, dropout, regularization, or custom initialization.

Parameters follow PyTorch's default ``nn.Linear`` scheme, drawn from a private
generator so that building a model never reads or moves the global PyTorch
random state. Nothing in this module writes to disk.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelSpec, Stage1Config
from .rng import torch_seed_from_entropy

FLOAT = torch.float32
STUDENT_KEYS = ("B", "C", "D")

State = Dict[str, torch.Tensor]


class ModelError(ValueError):
    """Raised for an invalid model request, input, or state."""


def make_torch_generator(entropy: Sequence[int]) -> torch.Generator:
    """A CPU generator seeded from an entropy list, as the configuration states."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(torch_seed_from_entropy(entropy))
    return generator


class MLP(nn.Module):
    """A fully connected network with ReLU hidden layers and raw-logit output."""

    def __init__(self, layer_sizes: Sequence[int], generator: torch.Generator) -> None:
        super().__init__()
        sizes = tuple(layer_sizes)
        if len(sizes) < 2 or any(isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in sizes):
            raise ModelError(f"layer_sizes must be at least two positive integers, found {layer_sizes!r}")
        saved = torch.get_rng_state()
        try:
            # nn.Linear draws its default values from the global generator while it is built.
            # Those draws are discarded: the global state is restored, and every parameter is
            # then redrawn from the private generator below.
            self.layers = nn.ModuleList(
                [nn.Linear(i, o, bias=True, dtype=FLOAT) for i, o in zip(sizes[:-1], sizes[1:])]
            )
        finally:
            torch.set_rng_state(saved)
        self.layer_sizes = sizes
        self.initialize_(generator)

    @property
    def in_features(self) -> int:
        return self.layer_sizes[0]

    @property
    def out_features(self) -> int:
        return self.layer_sizes[-1]

    @torch.no_grad()
    def initialize_(self, generator: torch.Generator) -> None:
        """Redraw all parameters with PyTorch's default Linear scheme from ``generator``.

        This performs the same two calls as ``nn.Linear.reset_parameters``, in the
        same order (weight, then bias, layer by layer), but with an explicit generator.
        """
        for layer in self.layers:
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
            fan_in = layer.in_features
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(layer.bias, -bound, bound, generator=generator)

    def _check_input(self, inputs: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor):
            raise ModelError(f"inputs must be a tensor, found {type(inputs).__name__}")
        if inputs.dim() != 2 or inputs.shape[1] != self.in_features:
            raise ModelError(
                f"inputs must have shape (batch, {self.in_features}), found {tuple(inputs.shape)}"
            )
        if inputs.dtype != FLOAT:
            raise ModelError(f"inputs must be {FLOAT}, found {inputs.dtype}")
        return inputs

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Raw logits, shape (batch, out_features). No output nonlinearity."""
        x = self._check_input(inputs)
        last = len(self.layers) - 1
        for position, layer in enumerate(self.layers):
            x = layer(x)
            if position < last:
                x = F.relu(x)
        return x

    @torch.no_grad()
    def hidden_activations(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Post-ReLU hidden activations, one tensor per hidden layer.

        For diagnostics only. The call runs without gradient tracking and returns
        new tensors that do not alias any parameter. The model stores nothing, so
        repeated calls cannot accumulate tensors, and no parameter changes.
        """
        x = self._check_input(inputs)
        activations = []
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
            activations.append(x)
        return tuple(activations)

    @torch.no_grad()
    def forward_with_hidden(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """Raw logits and post-ReLU hidden activations from one pass, without gradient tracking."""
        x = self._check_input(inputs)
        activations = []
        last = len(self.layers) - 1
        for position, layer in enumerate(self.layers):
            x = layer(x)
            if position < last:
                x = F.relu(x)
                activations.append(x)
        return x, tuple(activations)


def count_trainable_parameters(model: nn.Module) -> int:
    """The number of parameters that require gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_state(model: nn.Module) -> State:
    """A copy of the model's parameters, with storage independent of the model."""
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def set_state(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    """Copy a saved state into a model. Keys, shapes, and dtypes must match exactly."""
    current = model.state_dict()
    if list(state.keys()) != list(current.keys()):
        missing = [k for k in current if k not in state]
        unexpected = [k for k in state if k not in current]
        raise ModelError(f"state keys differ from the model: missing {missing}, unexpected {unexpected}")
    for name, tensor in current.items():
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ModelError(f"state entry {name!r} is not a tensor")
        if value.shape != tensor.shape or value.dtype != tensor.dtype:
            raise ModelError(
                f"state entry {name!r} has shape {tuple(value.shape)} and dtype {value.dtype}, "
                f"expected {tuple(tensor.shape)} and {tensor.dtype}"
            )
    with torch.no_grad():
        for name, tensor in current.items():
            tensor.copy_(state[name])


def state_sha256(source: Union[nn.Module, Mapping[str, torch.Tensor]]) -> str:
    """SHA-256 of a model state in a canonical form.

    The digest covers each entry's name, shape, and dtype, then its values as
    little-endian float32 in C order. It does not depend on memory layout.
    """
    state = source.state_dict() if isinstance(source, nn.Module) else source
    digest = hashlib.sha256()
    for name, tensor in state.items():
        if tensor.dtype != FLOAT:
            raise ModelError(f"state entry {name!r} must be {FLOAT} to be hashed, found {tensor.dtype}")
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}|{','.join(str(d) for d in array.shape)}|float32\n".encode("utf-8"))
        digest.update(np.ascontiguousarray(array, dtype="<f4").tobytes())
    return digest.hexdigest()


def freeze(model: nn.Module) -> nn.Module:
    """Stop gradients for every parameter and switch to evaluation mode. Returns the model."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model


def is_frozen(model: nn.Module) -> bool:
    return all(not parameter.requires_grad for parameter in model.parameters())


def build_model(spec: ModelSpec, generator: torch.Generator) -> MLP:
    """Build one configured model and check its parameter count against the protocol."""
    model = MLP(spec.layer_sizes, generator)
    actual = count_trainable_parameters(model)
    if actual != spec.trainable_parameters:
        raise ModelError(
            f"model {spec.key} has {actual} trainable parameters, the protocol states {spec.trainable_parameters}"
        )
    return model


def _checked_seed(cfg: Stage1Config, seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ModelError(f"seed must be an integer, found {seed!r}")
    if seed not in cfg.experimental_seeds and seed != cfg.smoke.seed:
        raise ModelError(f"seed {seed} is neither an experimental seed nor the smoke seed")
    return seed


def teacher_initial_state(cfg: Stage1Config, seed: int) -> State:
    """The teacher's initial parameters for a seed, from the independent teacher stream."""
    _checked_seed(cfg, seed)
    generator = make_torch_generator(cfg.stream("teacher_init").entropy(seed))
    return get_state(build_model(cfg.models.spec("A"), generator))


def canonical_student_state(cfg: Stage1Config, seed: int) -> State:
    """The one canonical student initialization for a seed."""
    _checked_seed(cfg, seed)
    generator = make_torch_generator(cfg.stream("student_init").entropy(seed))
    return get_state(build_model(cfg.models.spec("B"), generator))


@dataclass
class SeedModels:
    """The four models of one experimental seed, before any training."""

    seed: int
    teacher: MLP
    students: Dict[str, MLP]
    teacher_sha256: str
    canonical_student_sha256: str

    def record(self) -> Dict[str, object]:
        """A JSON-ready summary with checksums and parameter counts. It writes nothing."""
        return {
            "seed": self.seed,
            "teacher_sha256": self.teacher_sha256,
            "canonical_student_sha256": self.canonical_student_sha256,
            "student_sha256": {key: state_sha256(model) for key, model in self.students.items()},
            "trainable_parameters": {
                "A": count_trainable_parameters(self.teacher),
                **{key: count_trainable_parameters(model) for key, model in self.students.items()},
            },
        }


def build_seed_models(cfg: Stage1Config, seed: int) -> SeedModels:
    """Build A, B, C, and D for a seed with controlled initialization.

    The teacher comes from its own stream. One canonical student state comes from
    the student stream, and B, C, and D each receive a separate copy of it.
    """
    _checked_seed(cfg, seed)
    teacher_state = teacher_initial_state(cfg, seed)
    teacher = MLP(cfg.models.spec("A").layer_sizes, make_torch_generator([0]))
    set_state(teacher, teacher_state)
    if count_trainable_parameters(teacher) != cfg.models.spec("A").trainable_parameters:
        raise ModelError("teacher parameter count differs from the protocol")

    canonical = canonical_student_state(cfg, seed)
    students: Dict[str, MLP] = {}
    for key in STUDENT_KEYS:
        spec = cfg.models.spec(key)
        # The scratch generator only gives the constructor something to draw from.
        # Every value is then overwritten by the canonical state.
        student = MLP(spec.layer_sizes, make_torch_generator([0]))
        set_state(student, canonical)
        if count_trainable_parameters(student) != spec.trainable_parameters:
            raise ModelError(f"model {key} parameter count differs from the protocol")
        students[key] = student
    return SeedModels(
        seed=seed,
        teacher=teacher,
        students=students,
        teacher_sha256=state_sha256(teacher),
        canonical_student_sha256=state_sha256(canonical),
    )
