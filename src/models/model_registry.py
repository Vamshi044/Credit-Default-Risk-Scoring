"""Persist and reload model artifacts with their provenance.

An artifact is only useful if you can tell, months later, what data it was
fitted on, which feature columns it expects in which order, and which library
versions produced it. A bare pickle answers none of those questions, and a
model unpickled under a different scikit-learn or LightGBM version can load
without error and predict differently.

So every saved model carries a metadata block, and :func:`load_model` verifies
the feature contract on the way back in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.utils.logging import get_logger
from src.utils.reproducibility import provenance

logger = get_logger(__name__)


def save_model(
    model: Any,
    path: str | Path,
    *,
    feature_columns: list[str],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a model plus the contract needed to use it safely."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model,
        "feature_columns": list(feature_columns),
        "n_features": len(feature_columns),
        "metadata": metadata or {},
        "provenance": provenance(),
    }
    joblib.dump(payload, path, compress=3)
    logger.info("saved %s (%.1f MB, %d features)",
                path.name, path.stat().st_size / 1024**2, len(feature_columns))
    return path


def load_model(path: str | Path, *, expected_columns: list[str] | None = None) -> dict[str, Any]:
    """Load an artifact and check its feature contract.

    Passing ``expected_columns`` turns a silent misalignment - the most common
    way a served model quietly returns nonsense - into an immediate error.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no model artifact at {path}")

    payload = joblib.load(path)
    if expected_columns is not None:
        stored = payload["feature_columns"]
        if list(expected_columns) != list(stored):
            missing = set(stored) - set(expected_columns)
            extra = set(expected_columns) - set(stored)
            raise ValueError(
                f"feature contract mismatch for {path.name}: "
                f"{len(missing)} expected columns absent, {len(extra)} unexpected. "
                f"First missing: {sorted(missing)[:5]}"
            )
    return payload
