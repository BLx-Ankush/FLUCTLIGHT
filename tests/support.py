"""Shared helpers for the CC-001A Stage 1 tests. No network access is used."""

import copy
import os
import sys
import tempfile
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "experiments" / "CC-001"
CONFIG_PATH = PACKAGE_ROOT / "configs" / "baseline.toml"
SOURCE_DIR = PACKAGE_ROOT / "cc001"

if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from cc001.config import Stage1Config, validate_config  # noqa: E402


def raw_config():
    """A fresh parsed copy of the real configuration."""
    return tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def set_path(raw, path, value):
    node = raw
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value


def del_path(raw, path):
    node = raw
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]


def make_config(mutate=None, require_frozen=True) -> Stage1Config:
    raw = copy.deepcopy(raw_config())
    if mutate is not None:
        mutate(raw)
    return validate_config(raw, config_sha256="0" * 64, require_frozen=require_frozen)


def scratch_dir():
    """A temporary directory. It is placed under FLUCTLIGHT_WORK_ROOT when that variable names a directory."""
    base = os.environ.get("FLUCTLIGHT_WORK_ROOT")
    if base and Path(base).is_dir():
        return tempfile.TemporaryDirectory(dir=base)
    return tempfile.TemporaryDirectory()
