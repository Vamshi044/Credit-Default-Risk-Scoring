"""Seeding and run provenance.

Every artifact this project writes carries a provenance block, so that a
metric found in ``reports/`` six months from now can be traced back to the
exact code, config and library versions that produced it.
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "lightgbm",
    "xgboost",
    "shap",
    "pyarrow",
    "fastapi",
    "pydantic",
    "joblib",
)


def set_seed(seed: int = 42) -> None:
    """Seed every source of randomness we can reach.

    ``PYTHONHASHSEED`` is set for completeness but only takes effect in
    subprocesses; it is recorded in provenance either way.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def _package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def _git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def provenance(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a JSON-serialisable description of the current run."""
    block: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_revision": _git_revision(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": _package_versions(),
    }
    if extra:
        block.update(extra)
    return block


def write_json(payload: Any, path: str | Path, *, with_provenance: bool = True) -> Path:
    """Write a metrics/report JSON with a provenance block attached."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if with_provenance and isinstance(payload, dict):
        payload = {**payload, "_provenance": provenance()}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    return path


def _json_default(obj: Any) -> Any:
    """Make numpy scalars and paths JSON-serialisable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")
