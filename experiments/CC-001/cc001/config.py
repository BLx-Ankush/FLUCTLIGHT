"""Load and validate the CC-001A TOML configuration (standard library only).

The loader checks the fields that Stage 1 uses. A missing or invalid value is an
error that names the key. No value is replaced by a default.
"""

from __future__ import annotations

import hashlib
import math
import re
import tomllib
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from .rng import StreamError, StreamSpec, parse_entropy_template

TRAIN_ROLES = ("train_images", "train_labels")
TEST_ROLES = ("test_images", "test_labels")
ALL_ROLES = TRAIN_ROLES + TEST_ROLES

_SHA256 = re.compile(r"[0-9a-f]{64}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.gz")


class ConfigError(ValueError):
    """Raised when the configuration is missing a value or holds an invalid one."""


def _fail(path: str, message: str):
    raise ConfigError(f"{path}: {message}")


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _table(parent: Any, key: str, path: str) -> Tuple[Dict[str, Any], str]:
    full = _join(path, key)
    if not isinstance(parent, dict) or key not in parent:
        _fail(full, "required table is missing")
    value = parent[key]
    if not isinstance(value, dict):
        _fail(full, f"must be a table, found {type(value).__name__}")
    return value, full


def _raw(table: Mapping[str, Any], key: str, path: str) -> Tuple[Any, str]:
    full = _join(path, key)
    if key not in table:
        _fail(full, "required value is missing, and no default is applied")
    return table[key], full


def _int(table, key, path, *, minimum=None, maximum=None) -> int:
    value, full = _raw(table, key, path)
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(full, f"must be an integer, found {type(value).__name__}")
    if minimum is not None and value < minimum:
        _fail(full, f"must be at least {minimum}, found {value}")
    if maximum is not None and value > maximum:
        _fail(full, f"must be at most {maximum}, found {value}")
    return value


def _float(table, key, path, *, minimum=None, maximum=None) -> float:
    value, full = _raw(table, key, path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(full, f"must be a number, found {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        _fail(full, f"must be finite, found {value}")
    if minimum is not None and value < minimum:
        _fail(full, f"must be at least {minimum}, found {value}")
    if maximum is not None and value > maximum:
        _fail(full, f"must be at most {maximum}, found {value}")
    return value


def _str(table, key, path, *, equals=None) -> str:
    value, full = _raw(table, key, path)
    if not isinstance(value, str) or not value:
        _fail(full, f"must be a non-empty string, found {value!r}")
    if equals is not None and value != equals:
        _fail(full, f"must be {equals!r}, found {value!r}")
    return value


def _bool(table, key, path, *, expected=None) -> bool:
    value, full = _raw(table, key, path)
    if not isinstance(value, bool):
        _fail(full, f"must be true or false, found {type(value).__name__}")
    if expected is not None and value is not expected:
        _fail(full, f"must be {str(expected).lower()}, found {str(value).lower()}")
    return value


def _int_list(table, key, path, *, minimum=0) -> Tuple[int, ...]:
    value, full = _raw(table, key, path)
    if not isinstance(value, list) or not value:
        _fail(full, "must be a non-empty list of integers")
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            _fail(full, f"must contain only integers, found {item!r}")
        if item < minimum:
            _fail(full, f"values must be at least {minimum}, found {item}")
    return tuple(value)


def _str_list(table, key, path) -> Tuple[str, ...]:
    value, full = _raw(table, key, path)
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        _fail(full, "must be a non-empty list of strings")
    return tuple(value)


@dataclass(frozen=True)
class FileSpec:
    name: str
    role: str
    sha256: str


@dataclass(frozen=True)
class AcquisitionConfig:
    base_url: str
    files: Tuple[FileSpec, ...]
    network_timeout_seconds: int
    total_download_timeout_seconds: int
    max_download_bytes: int

    def spec(self, role: str) -> FileSpec:
        for item in self.files:
            if item.role == role:
                return item
        raise KeyError(role)

    def url(self, spec: FileSpec) -> str:
        return self.base_url + spec.name


@dataclass(frozen=True)
class IdxConfig:
    image_magic: int
    label_magic: int
    train_count: int
    test_count: int
    rows: int
    cols: int
    label_min: int
    label_max: int


@dataclass(frozen=True)
class StorageConfig:
    data_root_env: str
    work_root_env: str
    forbid_system_drive: bool
    min_free_gib: float


@dataclass(frozen=True)
class SmokeConfig:
    seed: int
    train_size: int
    validation_size: int
    probe_size: int


@dataclass(frozen=True)
class OptimizerConfig:
    """The frozen Adam settings. Every field is explicit, and unsupported values are rejected."""

    name: str
    lr: float
    betas: Tuple[float, float]
    eps: float
    weight_decay: float
    amsgrad: bool
    maximize: bool
    capturable: bool
    differentiable: bool
    decoupled_weight_decay: bool
    foreach: str
    fused: str
    gradient_clipping: str
    learning_rate_schedule: str


@dataclass(frozen=True)
class ExecutionConfig:
    intra_op_threads: int
    inter_op_threads: int
    dataloader_workers: int
    deterministic_algorithms: bool


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    layer_sizes: Tuple[int, ...]
    trainable_parameters: int
    init_stream: str


@dataclass(frozen=True)
class ModelsConfig:
    hidden_activation: str
    output: str
    initialization: str
    specs: Mapping[str, ModelSpec]

    def spec(self, key: str) -> ModelSpec:
        return self.specs[key]


@dataclass(frozen=True)
class DistillationConfig:
    temperature: float
    alpha: float


@dataclass(frozen=True)
class AnalysisConfig:
    """Analysis constants from the frozen configuration, for the Stage 5 metrics.

    ``source_examples`` is the number of validation predictions behind one source comparability
    value: source tasks x validation examples (3 x 2000 = 6000).
    """

    primary_metric: str
    practical_threshold: float
    threshold_bounds: Tuple[float, float]
    t_critical: float
    required_seeds: int
    source_tolerance: float
    source_tolerance_correct_count: int
    source_examples: int
    effective_rank_zero_value: float
    effective_rank_zero_tolerance: float


@dataclass(frozen=True)
class Stage1Config:
    """The validated view of the configuration used by Stages 1 to 5."""

    experiment: str
    revision: int
    experimental_seeds: Tuple[int, ...]
    dataset_split_seed: int
    num_classes: int
    input_dim: int
    train_size: int
    validation_size: int
    probe_size: int
    probe_per_class: int
    probe_permutation_task_index: int
    source_count: int
    adaptation_count: int
    task_count: int
    batch_size: int
    source_updates_per_task: int
    adaptation_updates_per_task: int
    streams: Mapping[str, StreamSpec]
    acquisition: AcquisitionConfig
    idx: IdxConfig
    storage: StorageConfig
    smoke: SmokeConfig
    models: ModelsConfig
    distillation: DistillationConfig
    optimizer: OptimizerConfig
    execution: ExecutionConfig
    curve_updates: Tuple[int, ...]
    analysis: AnalysisConfig
    config_sha256: str

    def stream(self, name: str) -> StreamSpec:
        return self.streams[name]


_FIXED_STREAMS = ("dataset_split", "probe_selection")
_TEMPLATE_STREAMS = {
    "permutation": "task_index",
    "teacher_init": None,
    "student_init": None,
    "source_minibatch": "source_task_index",
    "adaptation_minibatch": "adaptation_task_index",
}


def _parse_streams(raw: Mapping[str, Any], split_seed: int) -> Dict[str, StreamSpec]:
    rng_table, rng_path = _table(raw, "rng", "")
    table, path = _table(rng_table, "streams", rng_path)
    streams: Dict[str, StreamSpec] = {}
    for name in _FIXED_STREAMS:
        entry, entry_path = _table(table, name, path)
        entropy = _int_list(entry, "entropy", entry_path)
        if len(entropy) < 2:
            _fail(_join(entry_path, "entropy"), "must hold the split seed and a stream identifier")
        if entropy[0] != split_seed:
            _fail(
                _join(entry_path, "entropy"),
                f"first value must equal seeds.dataset_split ({split_seed}), found {entropy[0]}",
            )
        streams[name] = StreamSpec(name=name, fixed_entropy=tuple(entropy))
    for name, index_token in _TEMPLATE_STREAMS.items():
        entry, entry_path = _table(table, name, path)
        template = _str(entry, "entropy_template", entry_path)
        try:
            tokens = parse_entropy_template(template)
        except StreamError as error:
            _fail(_join(entry_path, "entropy_template"), str(error))
        found = [t for t in tokens if t in ("task_index", "source_task_index", "adaptation_task_index")]
        expected = [index_token] if index_token else []
        if found != expected:
            _fail(
                _join(entry_path, "entropy_template"),
                f"must use index token {expected}, found {found}",
            )
        streams[name] = StreamSpec(name=name, template=tokens)
    identifiers = [spec.stream_id for spec in streams.values()]
    if len(set(identifiers)) != len(identifiers):
        _fail(path, f"stream identifiers must all differ so that streams stay independent, found {sorted(identifiers)}")
    return streams


def _parse_acquisition(raw: Mapping[str, Any]) -> AcquisitionConfig:
    dataset, dpath = _table(raw, "dataset", "")
    acq, apath = _table(dataset, "acquisition", dpath)
    base_url = _str(acq, "base_url", apath)
    if not base_url.startswith("https://") or not base_url.endswith("/"):
        _fail(_join(apath, "base_url"), "must be an https URL that ends with '/'")
    roles = _str_list(acq, "download_roles_before_test_unlock", apath)
    if tuple(roles) != TRAIN_ROLES:
        _fail(
            _join(apath, "download_roles_before_test_unlock"),
            f"must be exactly {list(TRAIN_ROLES)} while the test split is locked, found {list(roles)}",
        )
    limits, lpath = _table(acq, "limits", apath)
    timeout = _int(limits, "network_timeout_seconds", lpath, minimum=1, maximum=600)
    total = _int(limits, "total_download_timeout_seconds", lpath, minimum=timeout, maximum=3600)
    max_bytes = _int(limits, "max_download_bytes", lpath, minimum=1, maximum=10**9)
    files_value, fpath = _raw(acq, "files", apath)
    if not isinstance(files_value, list) or not files_value:
        _fail(fpath, "must be a non-empty list of file tables")
    specs = []
    for position, entry in enumerate(files_value):
        epath = f"{fpath}[{position}]"
        if not isinstance(entry, dict):
            _fail(epath, "must be a table")
        name = _str(entry, "name", epath)
        if not _FILE_NAME.fullmatch(name):
            _fail(_join(epath, "name"), f"must be a plain .gz file name, found {name!r}")
        role = _str(entry, "role", epath)
        digest = _str(entry, "sha256", epath)
        if not _SHA256.fullmatch(digest):
            _fail(_join(epath, "sha256"), "must be 64 lowercase hexadecimal characters")
        specs.append(FileSpec(name=name, role=role, sha256=digest))
    if sorted(s.role for s in specs) != sorted(ALL_ROLES):
        _fail(fpath, f"must list exactly the roles {list(ALL_ROLES)}, found {[s.role for s in specs]}")
    if len({s.name for s in specs}) != len(specs):
        _fail(fpath, "file names must be unique")
    return AcquisitionConfig(
        base_url=base_url,
        files=tuple(specs),
        network_timeout_seconds=timeout,
        total_download_timeout_seconds=total,
        max_download_bytes=max_bytes,
    )


def _parse_idx(raw: Mapping[str, Any]) -> IdxConfig:
    dataset, dpath = _table(raw, "dataset", "")
    table, path = _table(dataset, "idx_validation", dpath)
    return IdxConfig(
        image_magic=_int(table, "image_magic", path, minimum=1),
        label_magic=_int(table, "label_magic", path, minimum=1),
        train_count=_int(table, "train_count", path, minimum=1),
        test_count=_int(table, "test_count", path, minimum=1),
        rows=_int(table, "image_rows", path, minimum=1),
        cols=_int(table, "image_cols", path, minimum=1),
        label_min=_int(table, "label_min", path, minimum=0),
        label_max=_int(table, "label_max", path, minimum=0),
    )


def _parse_storage(raw: Mapping[str, Any]) -> StorageConfig:
    resources, rpath = _table(raw, "resources", "")
    table, path = _table(resources, "storage", rpath)
    data_env = _str(table, "data_root_env", path, equals="FLUCTLIGHT_DATA_ROOT")
    work_env = _str(table, "work_root_env", path, equals="FLUCTLIGHT_WORK_ROOT")
    for key, name in (("data_root_env", data_env), ("work_root_env", work_env)):
        if not _ENV_NAME.fullmatch(name):
            _fail(_join(path, key), f"is not a valid environment variable name: {name!r}")
    return StorageConfig(
        data_root_env=data_env,
        work_root_env=work_env,
        forbid_system_drive=_bool(table, "forbid_system_drive", path),
        min_free_gib=_float(table, "min_free_gib", path, minimum=0.001),
    )


_MODEL_STREAMS = {"A": "teacher_init", "B": "student_init", "C": "student_init", "D": "student_init"}


def _parse_models(raw: Mapping[str, Any], input_dim: int, num_classes: int) -> ModelsConfig:
    models, path = _table(raw, "models", "")
    activation = _str(models, "hidden_activation", path, equals="relu")
    output = _str(models, "output", path, equals="raw_logits")
    initialization = _str(models, "initialization", path, equals="pytorch_default_linear")
    specs: Dict[str, ModelSpec] = {}
    for key, stream in _MODEL_STREAMS.items():
        entry, entry_path = _table(models, key, path)
        name = _str(entry, "name", entry_path)
        sizes = _int_list(entry, "layer_sizes", entry_path, minimum=1)
        if len(sizes) != 4:
            _fail(
                _join(entry_path, "layer_sizes"),
                f"must hold the input size, two hidden sizes, and the output size, found {len(sizes)} values",
            )
        if sizes[0] != input_dim or sizes[-1] != num_classes:
            _fail(
                _join(entry_path, "layer_sizes"),
                f"must start with dataset.input_dim ({input_dim}) and end with dataset.num_classes ({num_classes}), found {list(sizes)}",
            )
        count = _int(entry, "trainable_parameters", entry_path, minimum=1)
        implied = sum(i * o + o for i, o in zip(sizes[:-1], sizes[1:]))
        if count != implied:
            _fail(
                _join(entry_path, "trainable_parameters"),
                f"must equal the count implied by layer_sizes ({implied}), found {count}",
            )
        _str(entry, "init_stream", entry_path, equals=stream)
        specs[key] = ModelSpec(key=key, name=name, layer_sizes=tuple(sizes), trainable_parameters=count, init_stream=stream)
    if not (specs["B"].layer_sizes == specs["C"].layer_sizes == specs["D"].layer_sizes):
        _fail(path, "models B, C, and D must have identical layer_sizes")
    reserved, reserved_path = _table(models, "E", path)
    _bool(reserved, "in_scope", reserved_path, expected=False)
    return ModelsConfig(hidden_activation=activation, output=output, initialization=initialization, specs=specs)


def _parse_distillation(training: Mapping[str, Any], training_path: str) -> DistillationConfig:
    table, path = _table(training, "distillation", training_path)
    temperature = _float(table, "temperature", path, minimum=0.0)
    if temperature <= 0.0:
        _fail(_join(path, "temperature"), f"must be greater than 0, found {temperature}")
    alpha = _float(table, "alpha", path, minimum=0.0, maximum=1.0)
    if tuple(_str_list(table, "applies_to", path)) != ("B",):
        _fail(_join(path, "applies_to"), "distillation applies to model B only")
    return DistillationConfig(temperature=temperature, alpha=alpha)


def _parse_optimizer(training: Mapping[str, Any], training_path: str) -> OptimizerConfig:
    table, path = _table(training, "optimizer", training_path)
    name = _str(table, "name", path, equals="Adam")
    lr = _float(table, "lr", path, minimum=0.0, maximum=1.0)
    if lr <= 0.0:
        _fail(_join(path, "lr"), f"must be greater than 0, found {lr}")
    betas_value, betas_path = _raw(table, "betas", path)
    if not isinstance(betas_value, list) or len(betas_value) != 2:
        _fail(betas_path, "must be a list of two numbers")
    betas = []
    for item in betas_value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not (0.0 <= float(item) < 1.0):
            _fail(betas_path, f"each value must be a number in [0, 1), found {item!r}")
        betas.append(float(item))
    eps = _float(table, "eps", path, minimum=0.0)
    if eps <= 0.0:
        _fail(_join(path, "eps"), f"must be greater than 0, found {eps}")
    weight_decay = _float(table, "weight_decay", path, minimum=0.0, maximum=0.0)
    flags = {key: _bool(table, key, path, expected=False)
             for key in ("amsgrad", "maximize", "capturable", "differentiable", "decoupled_weight_decay")}
    return OptimizerConfig(
        name=name,
        lr=lr,
        betas=(betas[0], betas[1]),
        eps=eps,
        weight_decay=weight_decay,
        foreach=_str(table, "foreach", path, equals="library_default"),
        fused=_str(table, "fused", path, equals="library_default"),
        gradient_clipping=_str(table, "gradient_clipping", path, equals="none"),
        learning_rate_schedule=_str(table, "learning_rate_schedule", path, equals="none"),
        **flags,
    )


def _parse_curve(raw: Mapping[str, Any], adaptation_updates: int) -> Tuple[int, ...]:
    evaluation, path = _table(raw, "evaluation", "")
    values = _int_list(evaluation, "adaptation_curve_updates", path)
    key_path = _join(path, "adaptation_curve_updates")
    if values[0] != 0:
        _fail(key_path, f"must start at update 0, found {values[0]}")
    if any(b <= a for a, b in zip(values, values[1:])):
        _fail(key_path, f"must be strictly increasing, found {list(values)}")
    if values[-1] != adaptation_updates:
        _fail(key_path, f"must end at training.adaptation_phase.updates_per_task ({adaptation_updates}), found {values[-1]}")
    pre, pre_path = _table(evaluation, "pre_adaptation", path)
    if tuple(_str_list(pre, "models", pre_path)) != ("A", "B", "C", "D"):
        _fail(_join(pre_path, "models"), "must be A, B, C, D")
    return tuple(values)


_STUDENT_T_975_DF4 = 2.776445105


def _parse_analysis(raw: Mapping[str, Any], source_count: int, validation_size: int, seed_count: int) -> AnalysisConfig:
    analysis, apath = _table(raw, "analysis", "")
    primary, ppath = _table(analysis, "primary", apath)
    metric = _str(primary, "metric", ppath, equals="normalized_lauc")
    threshold = _float(primary, "practical_effect_threshold", ppath, minimum=0.0, maximum=1.0)
    if threshold <= 0.0:
        _fail(_join(ppath, "practical_effect_threshold"), f"must be greater than 0, found {threshold}")
    _str(primary, "threshold_sides", ppath, equals="two-sided")
    bounds_value, bounds_path = _raw(primary, "threshold_bounds", ppath)
    if (not isinstance(bounds_value, list) or len(bounds_value) != 2
            or any(isinstance(b, bool) or not isinstance(b, (int, float)) for b in bounds_value)):
        _fail(bounds_path, "must be a list of two numbers")
    bounds = (float(bounds_value[0]), float(bounds_value[1]))
    if bounds != (-threshold, threshold):
        _fail(bounds_path, f"must be [-{threshold}, {threshold}] to match practical_effect_threshold, found {list(bounds)}")
    _str(primary, "equivalence_claims", ppath, equals="none")
    if seed_count != 5:
        _fail(_join(apath, "seeds_per_group"), f"the fixed critical value is for 4 degrees of freedom, so five seeds are required, found {seed_count}")
    t_critical = _float(primary, "t_critical_two_sided_95_df4", ppath, minimum=0.0)
    if abs(t_critical - _STUDENT_T_975_DF4) > 1e-6:
        _fail(
            _join(ppath, "t_critical_two_sided_95_df4"),
            f"must be the 0.975 quantile of Student t with 4 degrees of freedom ({_STUDENT_T_975_DF4}), found {t_critical}",
        )
    comparability, cpath = _table(analysis, "source_comparability", apath)
    tolerance = _float(comparability, "tolerance", cpath, minimum=0.0, maximum=1.0)
    if tolerance <= 0.0:
        _fail(_join(cpath, "tolerance"), f"must be greater than 0, found {tolerance}")
    count = _int(comparability, "tolerance_correct_count", cpath, minimum=0)
    examples = source_count * validation_size
    if Fraction(str(tolerance)) * examples != count:
        _fail(
            _join(cpath, "tolerance_correct_count"),
            f"must equal tolerance x source tasks x validation examples ({tolerance} x {examples}), found {count}",
        )
    evaluation, epath = _table(raw, "evaluation", "")
    diagnostics, dpath = _table(evaluation, "diagnostics", epath)
    zero_value = _float(diagnostics, "effective_rank_zero_matrix_value", dpath, minimum=0.0, maximum=0.0)
    zero_tolerance = _float(diagnostics, "effective_rank_zero_tolerance", dpath, minimum=0.0, maximum=1e-6)
    if zero_tolerance <= 0.0:
        _fail(_join(dpath, "effective_rank_zero_tolerance"), f"must be greater than 0, found {zero_tolerance}")
    return AnalysisConfig(
        primary_metric=metric,
        practical_threshold=threshold,
        threshold_bounds=bounds,
        t_critical=t_critical,
        required_seeds=seed_count,
        source_tolerance=tolerance,
        source_tolerance_correct_count=count,
        source_examples=examples,
        effective_rank_zero_value=zero_value,
        effective_rank_zero_tolerance=zero_tolerance,
    )


def _check_budgets(training, training_path, source_count, adaptation_count, source_updates, adaptation_updates) -> None:
    source, source_path = _table(training, "source_phase", training_path)
    for key, order in (("A", "sequential_by_task"), ("B_and_C", "round_robin_by_task")):
        entry, entry_path = _table(source, key, source_path)
        _str(entry, "order", entry_path, equals=order)
        total = _int(entry, "total_updates", entry_path, minimum=1)
        if total != source_count * source_updates:
            _fail(_join(entry_path, "total_updates"), f"must equal source tasks x updates per task ({source_count * source_updates}), found {total}")
    _bool(source, "teacher_frozen_after_source_phase", source_path, expected=True)
    adaptation, adaptation_path = _table(training, "adaptation_phase", training_path)
    if tuple(_str_list(adaptation, "models", adaptation_path)) != ("A", "B", "C", "D"):
        _fail(_join(adaptation_path, "models"), "must be A, B, C, D")
    total = _int(adaptation, "total_updates_per_model", adaptation_path, minimum=1)
    if total != adaptation_count * adaptation_updates:
        _fail(_join(adaptation_path, "total_updates_per_model"), f"must equal adaptation tasks x updates per task ({adaptation_count * adaptation_updates}), found {total}")
    _bool(adaptation, "teacher_supervision", adaptation_path, expected=False)
    _str(adaptation, "earlier_task_data_access", adaptation_path, equals="none")


def validate_config(raw: Mapping[str, Any], *, config_sha256: str, require_frozen: bool = True) -> Stage1Config:
    """Validate a parsed configuration and return the typed Stage 1 view."""
    if not isinstance(raw, dict):
        _fail("config", "the top level must be a table")

    protocol, ppath = _table(raw, "protocol", "")
    experiment = _str(protocol, "experiment", ppath, equals="CC-001A")
    revision = _int(protocol, "revision", ppath, minimum=1)
    status = _str(protocol, "status", ppath)
    if require_frozen and status != "frozen":
        _fail(_join(ppath, "status"), f"must be 'frozen' to run, found {status!r}")

    seeds, spath = _table(raw, "seeds", "")
    experimental = _int_list(seeds, "experimental", spath)
    if len(set(experimental)) != len(experimental):
        _fail(_join(spath, "experimental"), f"seeds must be distinct, found {list(experimental)}")
    split_seed = _int(seeds, "dataset_split", spath, minimum=0)
    smoke_seed = _int(seeds, "smoke", spath, minimum=0)
    if smoke_seed in experimental:
        _fail(_join(spath, "smoke"), "the smoke seed must not be an experimental seed")
    analysis, apath = _table(raw, "analysis", "")
    group = _int(analysis, "seeds_per_group", apath, minimum=1)
    if group != len(experimental):
        _fail(_join(apath, "seeds_per_group"), f"must equal the number of experimental seeds ({len(experimental)}), found {group}")

    idx = _parse_idx(raw)
    if idx.label_min > idx.label_max:
        _fail("dataset.idx_validation", "label_min must not exceed label_max")

    dataset, dpath = _table(raw, "dataset", "")
    _str(dataset, "name", dpath, equals="MNIST")
    num_classes = _int(dataset, "num_classes", dpath, minimum=2, maximum=1000)
    if idx.label_max - idx.label_min + 1 != num_classes:
        _fail("dataset.idx_validation", "label_min and label_max must span exactly dataset.num_classes labels")
    input_dim = _int(dataset, "input_dim", dpath, minimum=1)
    if input_dim != idx.rows * idx.cols:
        _fail(_join(dpath, "input_dim"), f"must equal image rows x cols ({idx.rows * idx.cols}), found {input_dim}")
    _bool(dataset, "fixed_across_experimental_seeds", dpath, expected=True)
    train_table, tpath = _table(dataset, "train", dpath)
    train_size = _int(train_table, "size", tpath, minimum=1)
    val_table, vpath = _table(dataset, "validation", dpath)
    validation_size = _int(val_table, "size", vpath, minimum=1)
    _bool(val_table, "disjoint_from_train", vpath, expected=True)
    if train_size + validation_size > idx.train_count:
        _fail(
            "dataset",
            f"train size + validation size ({train_size + validation_size}) exceeds the training pool ({idx.train_count})",
        )
    split_table, split_path = _table(dataset, "split", dpath)
    _str(split_table, "stratification", split_path, equals="proportional")
    _bool(split_table, "exact_sizes", split_path, expected=True)
    test_table, test_path = _table(dataset, "test", dpath)
    _bool(test_table, "locked", test_path, expected=True)

    acquisition = _parse_acquisition(raw)

    tasks, kpath = _table(raw, "tasks", "")
    source_count = _int(tasks, "source_count", kpath, minimum=3)
    adaptation_count = _int(tasks, "adaptation_count", kpath, minimum=1)
    per_seed = _int(tasks, "permutations_per_seed", kpath, minimum=1)
    if per_seed != source_count + adaptation_count:
        _fail(_join(kpath, "permutations_per_seed"), f"must equal source_count + adaptation_count ({source_count + adaptation_count}), found {per_seed}")
    indices, ipath = _table(tasks, "task_indices", kpath)
    source_indices = _int_list(indices, "source", ipath)
    adaptation_indices = _int_list(indices, "adaptation", ipath)
    if list(source_indices) != list(range(source_count)):
        _fail(_join(ipath, "source"), f"must be {list(range(source_count))}, found {list(source_indices)}")
    if list(adaptation_indices) != list(range(source_count, per_seed)):
        _fail(_join(ipath, "adaptation"), f"must be {list(range(source_count, per_seed))}, found {list(adaptation_indices)}")
    rules, rpath = _table(tasks, "permutation_rules", kpath)
    for key in ("bijective", "pairwise_distinct", "none_equal_to_identity", "independent_of_model_init_and_minibatch_sampling"):
        _bool(rules, key, rpath, expected=True)

    evaluation, epath = _table(raw, "evaluation", "")
    diagnostics, gpath = _table(evaluation, "diagnostics", epath)
    probe_index = _int(diagnostics, "probe_permutation_task_index", gpath, minimum=0)
    if probe_index != source_indices[2]:
        _fail(_join(gpath, "probe_permutation_task_index"), f"must be the third source-task index ({source_indices[2]}), found {probe_index}")
    probe_table, ppath2 = _table(diagnostics, "probe", gpath)
    probe_size = _int(probe_table, "size", ppath2, minimum=1)
    probe_per_class = _int(probe_table, "per_class", ppath2, minimum=1)
    if probe_size != probe_per_class * num_classes:
        _fail(_join(ppath2, "size"), f"must equal per_class x num_classes ({probe_per_class * num_classes}), found {probe_size}")
    if probe_size > validation_size:
        _fail(_join(ppath2, "size"), f"must not exceed the validation size ({validation_size}), found {probe_size}")

    training, trpath = _table(raw, "training", "")
    _str(training, "device", trpath, equals="cpu")
    batch_size = _int(training, "batch_size", trpath, minimum=1)
    if batch_size > train_size:
        _fail(_join(trpath, "batch_size"), f"must not exceed the training size ({train_size}), found {batch_size}")
    stream_table, mpath = _table(training, "minibatch_stream", trpath)
    _bool(stream_table, "drop_last", mpath, expected=True)
    _bool(stream_table, "reshuffle_each_pass", mpath, expected=True)
    source_phase, sppath = _table(training, "source_phase", trpath)
    source_updates = _int(source_phase, "updates_per_task", sppath, minimum=1)
    adaptation_phase, adpath = _table(training, "adaptation_phase", trpath)
    adaptation_updates = _int(adaptation_phase, "updates_per_task", adpath, minimum=1)

    execution, xpath = _table(raw, "execution", "")
    _str(execution, "device", xpath, equals="cpu")
    intra_threads = _int(execution, "intra_op_threads", xpath, minimum=1, maximum=1024)
    inter_threads = _int(execution, "inter_op_threads", xpath, minimum=1, maximum=1024)
    workers = _int(execution, "dataloader_workers", xpath, minimum=0, maximum=0)
    _bool(execution, "sequential_execution", xpath, expected=True)
    _bool(execution, "parallel_runs", xpath, expected=False)
    deterministic = _bool(execution, "deterministic_algorithms", xpath, expected=True)
    execution_config = ExecutionConfig(intra_threads, inter_threads, workers, deterministic)

    storage = _parse_storage(raw)

    smoke_table, mpath2 = _table(raw, "smoke", "")
    smoke_train = _int(smoke_table, "train_size", mpath2, minimum=batch_size)
    smoke_validation = _int(smoke_table, "validation_size", mpath2, minimum=1)
    smoke_probe = _int(smoke_table, "probe_size", mpath2, minimum=num_classes)
    _str(smoke_table, "test_access", mpath2, equals="forbidden")
    if smoke_probe % num_classes != 0 or smoke_probe > smoke_validation:
        _fail(_join(mpath2, "probe_size"), "must be a multiple of the class count and not exceed the smoke validation size")
    if smoke_train + smoke_validation > idx.train_count:
        _fail(mpath2, "smoke train size + validation size exceeds the training pool")

    streams = _parse_streams(raw, split_seed)
    models_config = _parse_models(raw, input_dim, num_classes)
    distillation = _parse_distillation(training, trpath)
    optimizer = _parse_optimizer(training, trpath)
    curve_updates = _parse_curve(raw, adaptation_updates)
    _check_budgets(training, trpath, source_count, adaptation_count, source_updates, adaptation_updates)
    analysis_config = _parse_analysis(raw, source_count, validation_size, len(experimental))

    return Stage1Config(
        experiment=experiment,
        revision=revision,
        experimental_seeds=tuple(experimental),
        dataset_split_seed=split_seed,
        num_classes=num_classes,
        input_dim=input_dim,
        train_size=train_size,
        validation_size=validation_size,
        probe_size=probe_size,
        probe_per_class=probe_per_class,
        probe_permutation_task_index=probe_index,
        source_count=source_count,
        adaptation_count=adaptation_count,
        task_count=per_seed,
        batch_size=batch_size,
        source_updates_per_task=source_updates,
        adaptation_updates_per_task=adaptation_updates,
        streams=streams,
        acquisition=acquisition,
        idx=idx,
        storage=storage,
        smoke=SmokeConfig(smoke_seed, smoke_train, smoke_validation, smoke_probe),
        models=models_config,
        distillation=distillation,
        optimizer=optimizer,
        execution=execution_config,
        curve_updates=curve_updates,
        analysis=analysis_config,
        config_sha256=config_sha256,
    )


def load_config(path, *, require_frozen: bool = True) -> Stage1Config:
    """Read a TOML file and return the validated Stage 1 configuration."""
    source = Path(path)
    try:
        data = source.read_bytes()
    except OSError as error:
        raise ConfigError(f"{source}: cannot read the configuration file ({error})") from error
    try:
        raw = tomllib.loads(data.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"{source}: not valid TOML ({error})") from error
    return validate_config(raw, config_sha256=hashlib.sha256(data).hexdigest(), require_frozen=require_frozen)
