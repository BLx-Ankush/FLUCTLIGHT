"""Deterministic random streams.

Every stream is a NumPy ``Generator`` built from a ``SeedSequence`` whose entropy
is a list of non-negative integers. The entropy layouts come from the
configuration. Streams for permutations, model initialization, and minibatch
sampling use different stream identifiers, so they never share entropy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np

INDEX_TOKENS = ("task_index", "source_task_index", "adaptation_task_index")

Token = Union[int, str]


class StreamError(ValueError):
    """Raised for an invalid stream template or index."""


def parse_entropy_template(template: str) -> Tuple[Token, ...]:
    """Parse a template such as ``"[seed, 10, task_index]"`` into tokens."""
    text = template.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise StreamError(
            f"entropy template must look like '[seed, 10, task_index]', found {template!r}"
        )
    tokens = []
    for part in text[1:-1].split(","):
        part = part.strip()
        if part == "seed" or part in INDEX_TOKENS:
            tokens.append(part)
        elif re.fullmatch(r"[0-9]+", part):
            tokens.append(int(part))
        else:
            raise StreamError(f"unknown token {part!r} in entropy template {template!r}")
    if len(tokens) < 2 or tokens[0] != "seed" or not isinstance(tokens[1], int):
        raise StreamError(
            f"entropy template must start with 'seed' and a stream identifier, found {template!r}"
        )
    return tuple(tokens)


def _non_negative_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise StreamError(f"{label} must be an integer, found {type(value).__name__}")
    value = int(value)
    if value < 0:
        raise StreamError(f"{label} must be non-negative, found {value}")
    return value


@dataclass(frozen=True)
class StreamSpec:
    """A named stream: either fixed entropy or a template filled in per seed and index."""

    name: str
    fixed_entropy: Optional[Tuple[int, ...]] = None
    template: Optional[Tuple[Token, ...]] = None

    def __post_init__(self) -> None:
        if (self.fixed_entropy is None) == (self.template is None):
            raise StreamError(f"stream {self.name!r} needs exactly one of fixed entropy or a template")

    @property
    def stream_id(self) -> int:
        """The integer that identifies the stream inside its entropy list."""
        source = self.fixed_entropy if self.fixed_entropy is not None else self.template
        return int(source[1])

    @property
    def index_token(self) -> Optional[str]:
        if self.template is None:
            return None
        for token in self.template:
            if token in INDEX_TOKENS:
                return str(token)
        return None

    def entropy(self, seed: Optional[int] = None, index: Optional[int] = None) -> Tuple[int, ...]:
        """Return the entropy list for a seed and an optional task index."""
        if self.fixed_entropy is not None:
            return self.fixed_entropy
        values = []
        for token in self.template:
            if token == "seed":
                if seed is None:
                    raise StreamError(f"stream {self.name!r} needs an experimental seed")
                values.append(_non_negative_int(seed, "seed"))
            elif token in INDEX_TOKENS:
                if index is None:
                    raise StreamError(f"stream {self.name!r} needs a {token}")
                values.append(_non_negative_int(index, token))
            else:
                values.append(int(token))
        return tuple(values)


def make_generator(entropy: Sequence[int]) -> np.random.Generator:
    """Build a PCG64 generator from an entropy list."""
    values = [_non_negative_int(v, "entropy value") for v in entropy]
    if not values:
        raise StreamError("entropy must not be empty")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(values)))
