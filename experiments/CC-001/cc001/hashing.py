"""Checksums and canonical JSON records."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    """SHA-256 of an integer array in a canonical form.

    The array is converted to little-endian 32-bit integers in C order, so the
    digest does not depend on the array's dtype, byte order, or memory layout.
    """
    values = np.asarray(array)
    if values.size and (values.min() < 0 or values.max() >= 2**31):
        raise ValueError("array values must fit in a non-negative 32-bit integer")
    canonical = np.ascontiguousarray(values, dtype="<i4")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def canonical_json(obj: Any) -> bytes:
    """Compact, key-sorted JSON with a trailing newline."""
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def write_json(path, obj: Any) -> str:
    """Write canonical JSON to a path and return the SHA-256 of the written bytes."""
    data = canonical_json(obj)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    with open(temporary, "wb") as handle:
        handle.write(data)
    os.replace(temporary, target)
    return hashlib.sha256(data).hexdigest()
