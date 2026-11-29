"""Resource paths, disk checks, temporary-path redirection, and memory probes.

Data and working files live under two directories named by environment
variables. There is no default location. On Windows the roots must not be on the
operating-system drive when the configuration forbids it.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, MutableMapping, Mapping, Optional

from .config import StorageConfig

GIB = 2**30


class ResourceError(RuntimeError):
    """Raised when a resource path or a resource limit is not acceptable."""


@dataclass(frozen=True)
class ResourcePaths:
    data_root: Path
    work_root: Path
    temp_dir: Optional[Path] = None


def system_drive(env: Mapping[str, str]) -> Optional[str]:
    """Return the operating-system drive (for example ``"C:"``) when the environment names one."""
    value = env.get("SystemDrive")
    if not value:
        return None
    return value.strip().rstrip("\\/").upper()


def _validate_root(raw_value: str, label: str, storage: StorageConfig, env: Mapping[str, str]) -> Path:
    path = Path(raw_value).expanduser()
    if not path.is_absolute():
        raise ResourceError(f"{label} must be an absolute path, found {raw_value!r}")
    path = path.resolve()
    if storage.forbid_system_drive:
        forbidden = system_drive(env)
        if forbidden and path.drive.upper() == forbidden:
            raise ResourceError(
                f"{label} is on the system drive {forbidden}: {path}. "
                "Choose a directory on another drive."
            )
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ResourceError(f"{label} cannot be created: {path} ({error})") from error
    if not path.is_dir():
        raise ResourceError(f"{label} is not a directory: {path}")
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix=".write-check-", delete=True) as handle:
            handle.write(b"x")
            handle.flush()
    except OSError as error:
        raise ResourceError(f"{label} is not writable: {path} ({error})") from error
    free = shutil.disk_usage(path).free
    needed = int(storage.min_free_gib * GIB)
    if free < needed:
        raise ResourceError(
            f"{label} has {free / GIB:.2f} GiB free, below the required {storage.min_free_gib:.2f} GiB: {path}"
        )
    return path


def resolve_roots(storage: StorageConfig, env: Optional[Mapping[str, str]] = None) -> ResourcePaths:
    """Resolve and validate the data and work roots from the environment."""
    environment = os.environ if env is None else env
    roots: Dict[str, Path] = {}
    for label, variable in (("data root", storage.data_root_env), ("work root", storage.work_root_env)):
        value = environment.get(variable)
        if value is None or not value.strip():
            raise ResourceError(f"environment variable {variable} is not set; it names the {label}")
        roots[label] = _validate_root(value.strip(), f"{label} ({variable})", storage, environment)
    if roots["data root"] == roots["work root"]:
        raise ResourceError("the data root and the work root must be different directories")
    return ResourcePaths(data_root=roots["data root"], work_root=roots["work root"])


def redirect_temp(paths: ResourcePaths, environ: Optional[MutableMapping[str, str]] = None) -> ResourcePaths:
    """Point temporary-file locations at a folder under the work root.

    Sets ``TMP``, ``TEMP``, and ``TMPDIR`` in the given environment mapping. When
    that mapping is the process environment, it also sets ``tempfile.tempdir``.
    """
    target = os.environ if environ is None else environ
    temp = paths.work_root / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    for name in ("TMP", "TEMP", "TMPDIR"):
        target[name] = str(temp)
    if target is os.environ:
        tempfile.tempdir = str(temp)
    return ResourcePaths(data_root=paths.data_root, work_root=paths.work_root, temp_dir=temp)


def disk_free_bytes(path) -> int:
    return shutil.disk_usage(path).free


def _windows_memory_counters() -> Optional[Dict[str, int]]:
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return {
            "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
            "working_set_bytes": int(counters.WorkingSetSize),
        }
    except Exception:
        return None


def process_memory() -> Optional[Dict[str, int]]:
    """Current and peak working set of this process in bytes, or None when unavailable."""
    return _windows_memory_counters()


def free_physical_memory_bytes() -> Optional[int]:
    """Free physical memory in bytes, or None when unavailable."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullAvailPhys)
    except Exception:
        return None
