"""Adam construction and checks.

``build_optimizer`` passes every Adam argument explicitly from the frozen
configuration, so no library default can change a setting. Each optimizer is
bound to one model's parameters only, and starts with an empty state.
"""

from __future__ import annotations

from typing import Dict, List, Mapping

import torch
from torch import nn

from .config import OptimizerConfig
from .failures import ConfigurationInconsistencyError


def build_optimizer(config: OptimizerConfig, model: nn.Module) -> torch.optim.Adam:
    """A new Adam optimizer for one model, with the frozen settings."""
    if not isinstance(config, OptimizerConfig):
        raise ConfigurationInconsistencyError("config must be an OptimizerConfig")
    if config.name != "Adam":
        raise ConfigurationInconsistencyError(f"unsupported optimizer {config.name!r}; only Adam is supported")
    unsupported = [
        name for name in ("amsgrad", "maximize", "capturable", "differentiable", "decoupled_weight_decay")
        if getattr(config, name)
    ]
    if unsupported or config.weight_decay != 0.0 or config.foreach != "library_default" or config.fused != "library_default" \
            or config.gradient_clipping != "none" or config.learning_rate_schedule != "none":
        raise ConfigurationInconsistencyError(
            "the optimizer configuration is not the frozen one", {"unsupported_flags": unsupported}
        )
    parameters = list(model.parameters())
    if not parameters:
        raise ConfigurationInconsistencyError("the model has no parameters")
    frozen = [name for name, p in model.named_parameters() if not p.requires_grad]
    if frozen:
        raise ConfigurationInconsistencyError("an optimizer cannot be built for a frozen model", {"frozen_parameters": frozen[:4]})
    optimizer = torch.optim.Adam(
        parameters,
        lr=config.lr,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
        amsgrad=config.amsgrad,
        foreach=None,
        maximize=config.maximize,
        capturable=config.capturable,
        differentiable=config.differentiable,
        fused=None,
        decoupled_weight_decay=config.decoupled_weight_decay,
    )
    verify_optimizer(optimizer, model, config)
    return optimizer


def verify_optimizer(optimizer: torch.optim.Optimizer, model: nn.Module, config: OptimizerConfig) -> None:
    """Check that an optimizer has the frozen settings and references only this model's parameters."""
    if not isinstance(optimizer, torch.optim.Adam):
        raise ConfigurationInconsistencyError(f"expected Adam, found {type(optimizer).__name__}")
    if len(optimizer.param_groups) != 1:
        raise ConfigurationInconsistencyError(f"expected one parameter group, found {len(optimizer.param_groups)}")
    group = optimizer.param_groups[0]
    expected = {
        "lr": config.lr, "betas": config.betas, "eps": config.eps, "weight_decay": config.weight_decay,
        "amsgrad": config.amsgrad, "maximize": config.maximize, "capturable": config.capturable,
        "differentiable": config.differentiable, "decoupled_weight_decay": config.decoupled_weight_decay,
        "foreach": None, "fused": None,
    }
    for key, value in expected.items():
        actual = tuple(group[key]) if isinstance(value, tuple) else group[key]
        if actual != value:
            raise ConfigurationInconsistencyError(f"optimizer setting {key} is {group[key]!r}, expected {value!r}")
    bound = [id(p) for p in group["params"]]
    own = [id(p) for p in model.parameters()]
    if bound != own:
        raise ConfigurationInconsistencyError("the optimizer does not reference exactly this model's parameters")


def verify_independent(optimizers: Mapping[str, torch.optim.Optimizer]) -> None:
    """Check that no two optimizers share a parameter or a state object."""
    seen: Dict[int, str] = {}
    for name, optimizer in optimizers.items():
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if id(parameter) in seen:
                    raise ConfigurationInconsistencyError(f"optimizers {seen[id(parameter)]} and {name} share a parameter")
                seen[id(parameter)] = name
    states = [(name, id(optimizer.state)) for name, optimizer in optimizers.items()]
    if len({s for _, s in states}) != len(states):
        raise ConfigurationInconsistencyError("two optimizers share one state object")


def state_is_empty(optimizer: torch.optim.Optimizer) -> bool:
    """True when the optimizer holds no per-parameter state, as a new one does."""
    return len(optimizer.state) == 0


def step_counts(optimizer: torch.optim.Optimizer) -> List[int]:
    """Adam's own step counter for every parameter. This is independent of any pipeline counter."""
    counts = []
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter)
            counts.append(0 if not state else int(round(float(state["step"]))))
    return counts


def uniform_step_count(optimizer: torch.optim.Optimizer) -> int:
    """The step count shared by every parameter. All parameters must agree."""
    counts = set(step_counts(optimizer))
    if len(counts) != 1:
        raise ConfigurationInconsistencyError("parameters of one optimizer have different step counts", {"counts": sorted(counts)})
    return counts.pop()


def describe_optimizer(optimizer: torch.optim.Optimizer) -> Dict[str, object]:
    """A JSON-ready description for the run record."""
    group = optimizer.param_groups[0]
    return {
        "name": type(optimizer).__name__,
        "lr": group["lr"], "betas": list(group["betas"]), "eps": group["eps"],
        "weight_decay": group["weight_decay"], "amsgrad": group["amsgrad"], "maximize": group["maximize"],
        "capturable": group["capturable"], "differentiable": group["differentiable"],
        "decoupled_weight_decay": group["decoupled_weight_decay"],
        "foreach": group["foreach"], "fused": group["fused"],
        "resolved_implementation": "single_tensor (the library defaults foreach and fused to off for CPU tensors)",
        "parameter_tensors": len(group["params"]),
    }
