"""Train / validation / calibration / test assignment.

Why this runs before EDA
------------------------
Exploratory analysis is a form of model fitting done by a human. Looking at
default rates across every categorical level of the full labelled dataset, then
choosing which features to build, leaks information from the evaluation data
into the model through the analyst.

The effect is small compared with, say, fitting a target encoder on test data,
but it is real and it is free to avoid: assign the splits first, explore only
the training portion, and the claim "the test set was never inspected" becomes
literally true rather than approximately true.

The four splits
---------------
============  ======================================================
Split         What may be fitted on it
============  ======================================================
``train``     model parameters; EDA; any target-derived encoding
``valid``     early stopping, hyperparameters, the decision threshold
``calib``     the probability calibrator, and nothing else
``test``      nothing - read once, at final evaluation
============  ======================================================

``calib`` is separate from ``valid`` because a calibrator fitted on data that
also drove early stopping inherits that data's optimism, and reliability curves
come out flatter than the model deserves.

Assignment is by ``SK_ID_CURR`` and is persisted, so every downstream script
sees identical splits regardless of execution order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logging import get_logger

logger = get_logger(__name__)

SPLIT_NAMES = ("train", "valid", "calib", "test")


def make_splits(
    ids: pd.Series,
    target: pd.Series,
    *,
    test_size: float,
    calib_size: float,
    valid_size: float,
    seed: int,
    stratify: bool = True,
) -> pd.DataFrame:
    """Assign each applicant to exactly one split.

    ``calib_size`` and ``valid_size`` are fractions **of the non-test
    remainder**, not of the whole dataset, so changing ``test_size`` does not
    silently resize the others.

    Stratification keeps the ~8% default rate stable across all four splits;
    without it, the calibration split in particular can end up with a
    materially different base rate, which would bias the calibrator.
    """
    ids = pd.Series(ids).reset_index(drop=True)
    target = pd.Series(target).reset_index(drop=True)
    if len(ids) != len(target):
        raise ValueError("ids and target must have the same length")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1)")
    if not 0 < calib_size + valid_size < 1:
        raise ValueError("calib_size + valid_size must be in (0, 1)")

    strata = target if stratify else None

    idx = np.arange(len(ids))
    rest_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed,
        stratify=strata, shuffle=True,
    )

    rest_strata = target.iloc[rest_idx] if stratify else None
    train_idx, holdout_idx = train_test_split(
        rest_idx, test_size=calib_size + valid_size, random_state=seed,
        stratify=rest_strata, shuffle=True,
    )

    holdout_strata = target.iloc[holdout_idx] if stratify else None
    # Split the holdout into calibration and validation in proportion.
    valid_share = valid_size / (calib_size + valid_size)
    calib_idx, valid_idx = train_test_split(
        holdout_idx, test_size=valid_share, random_state=seed,
        stratify=holdout_strata, shuffle=True,
    )

    assignment = pd.Series(index=idx, dtype="object")
    assignment.iloc[train_idx] = "train"
    assignment.iloc[valid_idx] = "valid"
    assignment.iloc[calib_idx] = "calib"
    assignment.iloc[test_idx] = "test"

    if assignment.isna().any():
        raise RuntimeError("split assignment left gaps - this is a bug")

    out = pd.DataFrame({
        "SK_ID_CURR": ids.astype("int32"),
        "split": assignment.astype("category"),
        "TARGET": target.astype("int8"),
    })
    return out


def split_summary(splits: pd.DataFrame) -> pd.DataFrame:
    """Row counts and default rates per split, for the report."""
    grouped = splits.groupby("split", observed=True)["TARGET"]
    summary = pd.DataFrame({
        "n": grouped.size(),
        "n_defaults": grouped.sum(),
        "default_rate": grouped.mean(),
    })
    summary["share_of_total"] = summary["n"] / len(splits)
    return summary.reindex([s for s in SPLIT_NAMES if s in summary.index])


def save_splits(splits: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(path, index=False)
    logger.info("wrote split assignment -> %s (%s rows)", path, f"{len(splits):,}")
    return path


def load_splits(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"split assignment not found at {path}. Run scripts/make_splits.py first."
        )
    return pd.read_parquet(path)


def ids_for(splits: pd.DataFrame, *names: str) -> np.ndarray:
    """SK_ID_CURR values belonging to the named splits."""
    unknown = set(names) - set(SPLIT_NAMES)
    if unknown:
        raise ValueError(f"unknown split(s): {sorted(unknown)}")
    mask = splits["split"].isin(names)
    return splits.loc[mask, "SK_ID_CURR"].to_numpy()
