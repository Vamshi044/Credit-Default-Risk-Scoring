"""Record the execution environment.

Every metric in this repository was produced on a specific machine with
specific library versions. Training time, inference latency and the choice
of a chunked feature pipeline over an in-memory one are all consequences of
that machine. This script writes the facts to
``reports/metrics/environment.json`` so those numbers can be read in context.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load import available_memory_mb, available_tables  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.reproducibility import provenance, write_json  # noqa: E402

logger = get_logger("env_report")


def total_memory_mb() -> float | None:
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

        class _Mem(ctypes.Structure):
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

        stat = _Mem()
        stat.dwLength = ctypes.sizeof(_Mem)
        kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullTotalPhys / 1024**2
    except Exception:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**2
    except (ValueError, AttributeError, OSError):
        return None


def redact(value: str, project_root: str, data_root: str) -> str:
    """Replace machine-specific absolute paths with stable placeholders.

    This report is committed, so it must not carry a developer's username or
    local directory layout. Hardware, software, package-version and dataset
    metadata is left untouched - that is what the report exists for.
    """
    import re

    if data_root and data_root in value:
        value = value.replace(data_root, "<DATA_ROOT>")
    if project_root and project_root in value:
        value = value.replace(project_root, "<PROJECT_ROOT>")
    value = re.sub(r"[A-Za-z]:\\Users\\[^\\]+", "<USER_HOME>", value)
    return re.sub(r"[A-Za-z]:/Users/[^/]+", "<USER_HOME>", value)


def redact_tree(node, project_root: str, data_root: str):
    if isinstance(node, dict):
        return {k: redact_tree(v, project_root, data_root) for k, v in node.items()}
    if isinstance(node, list):
        return [redact_tree(v, project_root, data_root) for v in node]
    if isinstance(node, str):
        return redact(node, project_root, data_root)
    return node


def gpu_report() -> dict:
    """Detect a CUDA GPU without adding a dependency to do it."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return {"cuda_available": False, "detection": "nvidia-smi not on PATH"}
    import subprocess

    try:
        out = subprocess.check_output(
            [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=20,
        ).strip()
        return {"cuda_available": bool(out), "devices": out.splitlines()}
    except Exception as exc:  # noqa: BLE001 - any failure means "no usable GPU"
        return {"cuda_available": False, "detection": f"nvidia-smi failed: {exc}"}


def main() -> int:
    cfg = load_config()

    raw_dir = Path(cfg["paths.raw"])
    tables = available_tables(cfg)
    table_report = {
        name: {"path": str(path), "size_mb": round(path.stat().st_size / 1024**2, 1)}
        for name, path in tables.items()
    }
    expected = set(cfg["data.files"])
    missing = sorted(expected - set(tables))

    disk = {}
    for label, path in (("data_root", cfg["paths.data_root"]), ("repo", str(Path.cwd()))):
        try:
            usage = shutil.disk_usage(path)
            disk[label] = {
                "path": str(path),
                "total_gb": round(usage.total / 1024**3, 1),
                "free_gb": round(usage.free / 1024**3, 1),
            }
        except OSError:
            disk[label] = {"path": str(path), "error": "unreadable"}

    report = {
        "hardware": {
            "cpu": platform.processor() or "unknown",
            "logical_cores": os.cpu_count(),
            "total_memory_mb": round(total_memory_mb() or -1),
            "available_memory_mb": round(available_memory_mb() or -1),
            "gpu": gpu_report(),
            "disk": disk,
        },
        "software": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "dataset": {
            "raw_dir": str(raw_dir),
            "raw_dir_exists": raw_dir.exists(),
            "tables_found": table_report,
            "tables_missing": missing,
            "total_raw_mb": round(sum(t["size_mb"] for t in table_report.values()), 1),
        },
        "_provenance": provenance(),
    }

    report = redact_tree(report, str(Path.cwd()), str(cfg["paths.data_root"]))
    report["_redaction"] = (
        "Absolute local paths replaced with <PROJECT_ROOT>, <DATA_ROOT> and "
        "<USER_HOME> placeholders. All hardware, software, package-version and "
        "dataset metadata is unmodified."
    )

    out = Path(cfg["paths.metrics"]) / "environment.json"
    write_json(report, out, with_provenance=False)

    logger.info("CPU              : %s (%s logical cores)",
                report["hardware"]["cpu"], report["hardware"]["logical_cores"])
    logger.info("RAM              : %s MB total, %s MB available",
                report["hardware"]["total_memory_mb"], report["hardware"]["available_memory_mb"])
    logger.info("GPU              : %s", report["hardware"]["gpu"])
    logger.info("Python           : %s", report["software"]["python"])
    logger.info("Raw tables found : %d of %d", len(table_report), len(expected))
    if missing:
        logger.warning("Missing tables   : %s", missing)
        logger.warning("Run: python scripts/download_data.py")
    logger.info("written -> %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
