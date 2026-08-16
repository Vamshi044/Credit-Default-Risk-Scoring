"""Feature-matrix loading, feature-set definitions and linear-model pruning.

Every model in the benchmark reads its data through here, so the split
boundaries and the feature-set definitions are stated once rather than
re-derived in each script.

Memory
------
The matrix is 307,511 x 357 and costs roughly 440 MB in memory at float32.
With ~1.2 GB free, two copies is a failure. So:

* the parquet is read once per script,
* splits are taken as views where possible and copies are deleted eagerly,
* :func:`select_columns` returns column *names*, not sliced frames, so the
  caller decides when a copy is made.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.split import load_splits
from src.utils.logging import get_logger

logger = get_logger(__name__)

RELATIONAL_PREFIXES = ("BUREAU_", "PREV_", "INST_", "POS_", "CC_", "XR_", "HAS_")

# Feature sets compared in Phase 5. "RAW" means the untouched application
# columns, which carry no prefix.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "application_only": ("RAW", "APP_"),
    "application_plus_relational": ("RAW", "APP_", "BUREAU_", "PREV_", "INST_", "POS_", "CC_", "HAS_"),
    "full": ("RAW", "APP_", "BUREAU_", "PREV_", "INST_", "POS_", "CC_", "HAS_", "XR_"),
}

# Correlation at or above this makes one of a pair redundant for a linear
# model. Trees are unaffected and keep everything.
LINEAR_CORRELATION_CUTOFF = 0.99
NEAR_CONSTANT_CUTOFF = 0.9995


def load_matrix(cfg, *, with_splits: bool = True) -> pd.DataFrame:
    """Read the engineered feature matrix and attach split labels."""
    path = Path(cfg["paths.processed"]) / "features_train.parquet"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run scripts/build_features.py first.")

    frame = pd.read_parquet(path)
    logger.info("loaded feature matrix: %s rows x %d columns (%.0f MB)",
                f"{len(frame):,}", frame.shape[1],
                frame.memory_usage(deep=True).sum() / 1024**2)

    if with_splits:
        key = cfg["data.primary_key"]
        splits = load_splits(Path(cfg["paths.processed"]) / "splits.parquet")
        frame = frame.merge(splits[[key, "split"]], on=key, how="left", validate="one_to_one")
        if frame["split"].isna().any():
            raise RuntimeError("some applicants have no split assignment")
    return frame


def select_columns(frame: pd.DataFrame, feature_set: str, cfg) -> list[str]:
    """Column names belonging to a named feature set."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}; have {sorted(FEATURE_SETS)}")
    prefixes = FEATURE_SETS[feature_set]
    key, target = cfg["data.primary_key"], cfg["data.target"]

    selected = []
    for column in frame.columns:
        if column in (key, target, "split"):
            continue
        if column.startswith(RELATIONAL_PREFIXES):
            if any(column.startswith(p) for p in prefixes if p != "RAW"):
                selected.append(column)
        elif column.startswith("APP_"):
            if "APP_" in prefixes:
                selected.append(column)
        elif "RAW" in prefixes:
            selected.append(column)
    return selected


def split_mask(frame: pd.DataFrame, *names: str) -> np.ndarray:
    return frame["split"].isin(names).to_numpy()


def categorical_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    return [
        c for c in columns
        if frame[c].dtype == "object" or isinstance(frame[c].dtype, pd.CategoricalDtype)
    ]


def as_category(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Cast object columns to pandas ``category``.

    Both LightGBM and XGBoost consume this dtype natively. Categories come from
    the column's own values across the whole matrix, which is unsupervised - no
    target is involved - so applying it globally does not leak.
    """
    out = frame[columns].copy()
    for column in out.columns:
        if out[column].dtype == "object":
            out[column] = out[column].astype("category")
    return out


# ---------------------------------------------------------------------------
# pruning for the linear model
# ---------------------------------------------------------------------------

def find_near_constant(frame: pd.DataFrame, columns: list[str],
                       cutoff: float = NEAR_CONSTANT_CUTOFF) -> list[str]:
    """Columns where a single value covers almost every row.

    Fitted on the training rows only - the caller passes a train-restricted
    frame.
    """
    flagged = []
    for column in columns:
        counts = frame[column].value_counts(dropna=True, normalize=True)
        if len(counts) and counts.iloc[0] >= cutoff:
            flagged.append(column)
    return sorted(flagged)


def find_redundant_pairs(frame: pd.DataFrame, columns: list[str],
                         cutoff: float = LINEAR_CORRELATION_CUTOFF) -> tuple[list[str], list[dict]]:
    """Drop one column from each near-perfectly correlated pair.

    Phase 4 found 43 pairs at |r| >= 0.95 and ten at exactly 1.0000, several of
    them duplicates the pipeline created itself: ``categorical_share`` re-derives
    quantities like ``PREV_APPROVAL_RATIO`` that also exist as explicit ratio
    features, and ``APP_AGE_YEARS`` is a linear rescale of ``DAYS_BIRTH``.

    Trees are indifferent to this. A regularised linear model is not: perfectly
    collinear columns make the coefficients unidentifiable and destroy the
    interpretability that is the baseline's entire justification.

    Computed on training rows only.
    """
    numeric = frame[columns].select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        return [], []

    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    stacked = upper.stack()
    pairs = stacked[stacked >= cutoff].sort_values(ascending=False)

    dropped: set[str] = set()
    records = []
    for (a, b), r in pairs.items():
        if a in dropped or b in dropped:
            continue
        # Keep the better-populated column; ties break on the shorter name,
        # which favours the original over the derived duplicate.
        na_a, na_b = numeric[a].isna().mean(), numeric[b].isna().mean()
        drop = b if (na_b, len(b)) >= (na_a, len(a)) else a
        keep = a if drop == b else b
        dropped.add(drop)
        records.append({"kept": keep, "dropped": drop, "r": float(r)})

    del corr, upper, stacked
    gc.collect()
    return sorted(dropped), records


def linear_feature_columns(
    frame: pd.DataFrame, columns: list[str], train_mask: np.ndarray
) -> tuple[list[str], dict]:
    """Feature list for the logistic baseline, pruned on training rows only."""
    train_frame = frame.loc[train_mask, columns]

    near_constant = find_near_constant(train_frame, columns)
    remaining = [c for c in columns if c not in near_constant]
    redundant, pairs = find_redundant_pairs(train_frame, remaining)
    kept = [c for c in remaining if c not in redundant]

    del train_frame
    gc.collect()

    report = {
        "n_input": len(columns),
        "n_near_constant_dropped": len(near_constant),
        "near_constant": near_constant,
        "n_redundant_dropped": len(redundant),
        "redundant_pairs": pairs,
        "n_kept": len(kept),
    }
    logger.info("linear pruning: %d -> %d columns (%d near-constant, %d redundant)",
                len(columns), len(kept), len(near_constant), len(redundant))
    return kept, report
