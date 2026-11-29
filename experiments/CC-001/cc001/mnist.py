"""MNIST training-file acquisition and IDX parsing (standard library and NumPy).

Only the two training files can be fetched or loaded here. The official test
split is locked by the protocol, so no function in this package fetches, parses,
or reads it, and ``load_test_split`` always refuses.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import os
import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np

from .config import TRAIN_ROLES, AcquisitionConfig, FileSpec, IdxConfig
from .hashing import sha256_file

CHUNK_BYTES = 64 * 1024
SUBDIRECTORY = "mnist"


class DownloadError(RuntimeError):
    """Raised when a download fails, times out, or exceeds its limits."""


class ChecksumMismatchError(RuntimeError):
    """Raised when a file's SHA-256 differs from the configured value."""


class IdxFormatError(ValueError):
    """Raised when IDX data is malformed, truncated, or inconsistent."""


class TestSplitLockedError(RuntimeError):
    """Raised for any attempt to use the locked official test split."""


@dataclass(frozen=True)
class FileRecord:
    name: str
    role: str
    url: str
    expected_sha256: str
    observed_sha256: str
    size_bytes: int
    status: str
    date_utc: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingData:
    """Read-only uint8 images, shape (count, rows * cols), and uint8 labels."""

    images: np.ndarray
    labels: np.ndarray
    class_counts: Tuple[int, ...]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _remove(path: Path) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def default_opener(url: str, timeout: float):
    return urllib.request.urlopen(url, timeout=timeout)


def _require_training_role(spec: FileSpec) -> None:
    if spec.role not in TRAIN_ROLES:
        raise TestSplitLockedError(
            f"file role {spec.role!r} is not a training file. The official test split is locked and cannot be fetched."
        )


def ensure_file(
    spec: FileSpec,
    acquisition: AcquisitionConfig,
    directory,
    *,
    opener: Callable = default_opener,
    clock: Callable[[], float] = time.monotonic,
) -> FileRecord:
    """Return a verified local copy of one training file, downloading it only if absent.

    A completed download is moved to its final name only after its SHA-256 matches.
    A mismatch removes the temporary file and stops. An existing file that does not
    match is left untouched and reported.
    """
    _require_training_role(spec)
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / spec.name
    url = acquisition.url(spec)
    if not url.startswith("https://"):
        raise DownloadError(f"refusing a non-https URL: {url}")

    if final.exists():
        observed = sha256_file(final)
        if observed != spec.sha256:
            raise ChecksumMismatchError(
                f"existing file {final} has SHA-256 {observed}, expected {spec.sha256}. "
                "It was left in place. Inspect or remove it, then run again."
            )
        return FileRecord(spec.name, spec.role, url, spec.sha256, observed, final.stat().st_size, "already_verified", _now())

    temporary = folder / (spec.name + ".part")
    digest = hashlib.sha256()
    size = 0
    deadline = clock() + acquisition.total_download_timeout_seconds
    try:
        with opener(url, acquisition.network_timeout_seconds) as response:
            reported = getattr(response, "geturl", None)
            if callable(reported):
                address = reported()
                if address and not str(address).startswith("https://"):
                    raise DownloadError(f"redirected to a non-https address: {address}")
            with open(temporary, "wb") as handle:
                while True:
                    if clock() > deadline:
                        raise DownloadError(
                            f"{spec.name}: exceeded the {acquisition.total_download_timeout_seconds} s download limit"
                        )
                    chunk = response.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > acquisition.max_download_bytes:
                        raise DownloadError(
                            f"{spec.name}: exceeded the {acquisition.max_download_bytes} byte download limit"
                        )
                    digest.update(chunk)
                    handle.write(chunk)
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        _remove(temporary)
        raise DownloadError(f"{spec.name}: download failed ({error})") from error
    except BaseException:
        _remove(temporary)
        raise

    observed = digest.hexdigest()
    if observed != spec.sha256:
        _remove(temporary)
        raise ChecksumMismatchError(
            f"{spec.name}: downloaded SHA-256 {observed} does not match the expected {spec.sha256}. "
            "The download was discarded. Stopping."
        )
    os.replace(temporary, final)
    return FileRecord(spec.name, spec.role, url, spec.sha256, observed, size, "downloaded", _now())


def ensure_training_files(acquisition: AcquisitionConfig, data_root, *, opener: Callable = default_opener) -> Dict[str, FileRecord]:
    """Ensure the two training files exist under the data root and match their checksums."""
    folder = Path(data_root) / SUBDIRECTORY
    return {
        role: ensure_file(acquisition.spec(role), acquisition, folder, opener=opener)
        for role in TRAIN_ROLES
    }


def verify_training_files(acquisition: AcquisitionConfig, data_root) -> Dict[str, FileRecord]:
    """Check existing training files against their checksums without any network access."""
    folder = Path(data_root) / SUBDIRECTORY
    records = {}
    for role in TRAIN_ROLES:
        spec = acquisition.spec(role)
        path = folder / spec.name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run the preparation command with --download.")
        observed = sha256_file(path)
        if observed != spec.sha256:
            raise ChecksumMismatchError(
                f"{path} has SHA-256 {observed}, expected {spec.sha256}. Stopping."
            )
        records[role] = FileRecord(spec.name, role, acquisition.url(spec), spec.sha256, observed, path.stat().st_size, "verified_existing", _now())
    return records


def read_gzip_payload(path, max_bytes: int) -> bytes:
    """Decompress a gzip file, reading at most ``max_bytes`` and rejecting anything longer."""
    try:
        with gzip.open(path, "rb") as handle:
            payload = handle.read(max_bytes + 1)
    except (EOFError, gzip.BadGzipFile, zlib.error, OSError) as error:
        raise IdxFormatError(f"{path}: truncated or corrupt gzip data ({error})") from error
    if len(payload) > max_bytes:
        raise IdxFormatError(f"{path}: decompressed data is longer than the expected {max_bytes} bytes")
    return payload


def parse_idx_images(payload, idx: IdxConfig, expected_count: int) -> np.ndarray:
    """Validate IDX image data and return a read-only uint8 array of shape (count, rows * cols)."""
    view = memoryview(payload)
    if len(view) < 16:
        raise IdxFormatError(f"image data has {len(view)} bytes, too short for the 16-byte header")
    magic, count, rows, cols = struct.unpack(">IIII", bytes(view[:16]))
    if magic != idx.image_magic:
        raise IdxFormatError(f"image magic number is {magic}, expected {idx.image_magic}")
    if count != expected_count:
        raise IdxFormatError(f"image count is {count}, expected {expected_count}")
    if (rows, cols) != (idx.rows, idx.cols):
        raise IdxFormatError(f"image dimensions are {rows}x{cols}, expected {idx.rows}x{idx.cols}")
    expected_length = 16 + count * rows * cols
    if len(view) < expected_length:
        raise IdxFormatError(f"image data is truncated: {len(view)} bytes, expected exactly {expected_length}")
    if len(view) > expected_length:
        raise IdxFormatError(f"image data has {len(view) - expected_length} trailing bytes after the expected {expected_length}")
    pixels = np.frombuffer(payload, dtype=np.uint8, count=count * rows * cols, offset=16)
    return pixels.reshape(count, rows * cols)


def parse_idx_labels(payload, idx: IdxConfig, expected_count: int) -> np.ndarray:
    """Validate IDX label data and return a read-only uint8 array of shape (count,)."""
    view = memoryview(payload)
    if len(view) < 8:
        raise IdxFormatError(f"label data has {len(view)} bytes, too short for the 8-byte header")
    magic, count = struct.unpack(">II", bytes(view[:8]))
    if magic != idx.label_magic:
        raise IdxFormatError(f"label magic number is {magic}, expected {idx.label_magic}")
    if count != expected_count:
        raise IdxFormatError(f"label count is {count}, expected {expected_count}")
    expected_length = 8 + count
    if len(view) < expected_length:
        raise IdxFormatError(f"label data is truncated: {len(view)} bytes, expected exactly {expected_length}")
    if len(view) > expected_length:
        raise IdxFormatError(f"label data has {len(view) - expected_length} trailing bytes after the expected {expected_length}")
    labels = np.frombuffer(payload, dtype=np.uint8, count=count, offset=8)
    if count and (int(labels.min()) < idx.label_min or int(labels.max()) > idx.label_max):
        raise IdxFormatError(
            f"labels span {int(labels.min())} to {int(labels.max())}, outside {idx.label_min} to {idx.label_max}"
        )
    return labels


def check_image_label_consistency(images: np.ndarray, labels: np.ndarray) -> None:
    if images.shape[0] != labels.shape[0]:
        raise IdxFormatError(f"{images.shape[0]} images but {labels.shape[0]} labels")


def class_counts_of(labels: np.ndarray, idx: IdxConfig) -> Tuple[int, ...]:
    """Per-class counts. Every class must be present."""
    counts = np.bincount(labels, minlength=idx.label_max + 1)[idx.label_min : idx.label_max + 1]
    if int(counts.sum()) != labels.shape[0]:
        raise IdxFormatError("class counts do not sum to the number of labels")
    if (counts == 0).any():
        raise IdxFormatError(f"some classes are absent: counts {counts.tolist()}")
    return tuple(int(c) for c in counts)


def load_training_data(acquisition: AcquisitionConfig, idx: IdxConfig, data_root) -> TrainingData:
    """Parse the verified training files. Checksums must already have been verified."""
    folder = Path(data_root) / SUBDIRECTORY
    image_path = folder / acquisition.spec("train_images").name
    label_path = folder / acquisition.spec("train_labels").name
    count = idx.train_count
    pixel_bytes = idx.rows * idx.cols
    images = parse_idx_images(read_gzip_payload(image_path, 16 + count * pixel_bytes), idx, count)
    labels = parse_idx_labels(read_gzip_payload(label_path, 8 + count), idx, count)
    check_image_label_consistency(images, labels)
    return TrainingData(images=images, labels=labels, class_counts=class_counts_of(labels, idx))


def load_test_split(*_args, **_kwargs):
    """The official test split is locked. This function always refuses."""
    raise TestSplitLockedError(
        "the official test split is locked. It is unlocked only after the full validation pilot is "
        "complete, configurations and model states are preserved, and final evaluation is explicitly authorized."
    )
