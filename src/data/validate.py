"""Data validation that never materialises a whole table.

Design constraint
-----------------
`bureau_balance.csv` is 27.3M rows and `installments_payments.csv` is 13.6M,
against roughly 1 GB of free RAM. So every statistic here is computed from a
**streaming accumulator**: chunks arrive, update running state, and are freed.
Nothing accumulates proportionally to row count except where that is
unavoidable and bounded (see :func:`duplicate_key_analysis`).

What can and cannot be computed this way
----------------------------------------
Exact and combinable across chunks: count, missing count, min, max, sum,
sum of squares (hence mean and variance), zero/negative counts, and value
counts for low-cardinality columns.

**Not** combinable: medians and quantiles. They are deliberately absent from
the streaming path rather than silently approximated. Where a quantile is
genuinely needed, it is computed on a single column read in isolation, which
is cheap because one column of even the largest table is a few hundred MB at
int32/float32.

Distinct-value counts are exact only below a cardinality cap; above it the
column is reported as high-cardinality rather than given a wrong number.
"""

from __future__ import annotations

import gc
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.load import infer_dtype_map, iter_chunks
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Above this many distinct values a column is reported as high-cardinality and
# individual values stop being tracked. Keeps memory bounded on ID-like columns.
CARDINALITY_CAP = 500

# Home Credit's sentinel for "not currently employed" in DAYS_EMPLOYED. It is a
# positive value in a column that is otherwise negative, and it is the single
# most important data-quality artefact in the application table.
DAYS_EMPLOYED_SENTINEL = 365243


@dataclass
class NumericAccumulator:
    """Running numeric statistics, all exactly combinable across chunks."""

    n: int = 0
    n_missing: int = 0
    n_zero: int = 0
    n_negative: int = 0
    n_infinite: int = 0
    minimum: float = math.inf
    maximum: float = -math.inf
    total: float = 0.0
    total_sq: float = 0.0
    distinct: set[float] | None = field(default_factory=set)

    def update(self, series: pd.Series) -> None:
        self.n += len(series)
        values = series.to_numpy(dtype="float64", copy=False)
        missing = np.isnan(values)
        self.n_missing += int(missing.sum())

        clean = values[~missing]
        if clean.size == 0:
            return

        infinite = np.isinf(clean)
        if infinite.any():
            self.n_infinite += int(infinite.sum())
            clean = clean[~infinite]
            if clean.size == 0:
                return

        self.n_zero += int((clean == 0).sum())
        self.n_negative += int((clean < 0).sum())
        self.minimum = min(self.minimum, float(clean.min()))
        self.maximum = max(self.maximum, float(clean.max()))
        self.total += float(clean.sum())
        self.total_sq += float(np.square(clean).sum())

        if self.distinct is not None:
            self.distinct.update(np.unique(clean).tolist())
            if len(self.distinct) > CARDINALITY_CAP:
                self.distinct = None  # stop tracking; bounded memory

    def result(self) -> dict[str, Any]:
        n_valid = self.n - self.n_missing - self.n_infinite
        mean = self.total / n_valid if n_valid else float("nan")
        # Variance from sum and sum-of-squares. Guarded against the small
        # negative values floating-point cancellation can produce.
        var = (self.total_sq / n_valid - mean**2) if n_valid else float("nan")
        std = math.sqrt(max(var, 0.0)) if n_valid else float("nan")
        return {
            "kind": "numeric",
            "count": self.n,
            "missing": self.n_missing,
            "missing_pct": self.n_missing / self.n if self.n else float("nan"),
            "infinite": self.n_infinite,
            "zeros": self.n_zero,
            "negatives": self.n_negative,
            "min": self.minimum if math.isfinite(self.minimum) else None,
            "max": self.maximum if math.isfinite(self.maximum) else None,
            "mean": mean,
            "std": std,
            "n_distinct": len(self.distinct) if self.distinct is not None else None,
            "high_cardinality": self.distinct is None,
        }


@dataclass
class CategoricalAccumulator:
    """Running value counts for a non-numeric column."""

    n: int = 0
    n_missing: int = 0
    counts: Counter = field(default_factory=Counter)
    overflowed: bool = False

    def update(self, series: pd.Series) -> None:
        self.n += len(series)
        self.n_missing += int(series.isna().sum())
        if self.overflowed:
            return
        for value, count in series.value_counts(dropna=True).items():
            self.counts[str(value)] += int(count)
        if len(self.counts) > CARDINALITY_CAP:
            self.overflowed = True
            self.counts = Counter(dict(self.counts.most_common(20)))

    def result(self) -> dict[str, Any]:
        top = self.counts.most_common(15)
        return {
            "kind": "categorical",
            "count": self.n,
            "missing": self.n_missing,
            "missing_pct": self.n_missing / self.n if self.n else float("nan"),
            "n_distinct": None if self.overflowed else len(self.counts),
            "high_cardinality": self.overflowed,
            "top_values": [
                {"value": v, "count": c, "pct": c / self.n if self.n else float("nan")}
                for v, c in top
            ],
        }


def profile_table(
    path: str | Path,
    *,
    chunk_size: int = 1_000_000,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    """Stream a CSV and return per-column statistics.

    Memory is bounded by one chunk plus the accumulators, regardless of how
    large the file is.
    """
    path = Path(path)
    dtype_map, all_columns = infer_dtype_map(path)
    use = columns or all_columns

    accumulators: dict[str, NumericAccumulator | CategoricalAccumulator] = {}
    n_rows = 0
    n_chunks = 0

    for chunk in iter_chunks(path, chunk_size=chunk_size, usecols=use, dtype_map=dtype_map):
        n_rows += len(chunk)
        n_chunks += 1
        for col in chunk.columns:
            series = chunk[col]
            if col not in accumulators:
                is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
                accumulators[col] = NumericAccumulator() if is_numeric else CategoricalAccumulator()
            accumulators[col].update(series)
        del chunk
        gc.collect()

    return {
        "path": str(path),
        "file_size_mb": path.stat().st_size / 1024**2,
        "n_rows": n_rows,
        "n_columns": len(use),
        "n_chunks_read": n_chunks,
        "columns": {col: acc.result() for col, acc in accumulators.items()},
    }


def key_column_ranges(
    path: str | Path, key_columns: list[str], *, chunk_size: int = 2_000_000
) -> dict[str, tuple[int, int]]:
    """Global min/max for each key column, from one streaming pass."""
    ranges: dict[str, tuple[int, int]] = {}
    for chunk in iter_chunks(path, chunk_size=chunk_size, usecols=key_columns):
        for col in key_columns:
            values = chunk[col].to_numpy(dtype="int64", copy=False)
            if values.size == 0:
                continue
            lo, hi = int(values.min()), int(values.max())
            if col in ranges:
                ranges[col] = (min(ranges[col][0], lo), max(ranges[col][1], hi))
            else:
                ranges[col] = (lo, hi)
        del chunk
        gc.collect()
    return ranges


def encode_composite_key(
    frame: pd.DataFrame,
    key_columns: list[str],
    ranges: dict[str, tuple[int, int]],
) -> np.ndarray:
    """Pack several integer key columns into one int64 array.

    Duplicate detection needs global state, so the keys - and only the keys -
    are held in memory. Packing them into a single int64 keeps that state
    small: 27.3M rows of a two-column key costs ~218 MB as one int64 array,
    versus roughly 5 GB as a Python set of tuples.

    ``ranges`` MUST be global minima and maxima computed across the whole file,
    not per chunk. An earlier version derived the offset and multiplier from
    each chunk independently, which made encodings from different chunks
    incomparable and reported millions of duplicates that did not exist. The
    ranges are now passed in explicitly so that mistake cannot recur silently.
    """
    encoded = np.zeros(len(frame), dtype="int64")
    for col in key_columns:
        lo, hi = ranges[col]
        span = hi - lo + 1
        values = frame[col].to_numpy(dtype="int64", copy=False)
        encoded = encoded * span + (values - lo)
    return encoded


def duplicate_key_analysis(
    path: str | Path,
    key_columns: list[str],
    *,
    chunk_size: int = 2_000_000,
) -> dict[str, Any]:
    """Count duplicate key combinations without loading the table.

    Two streaming passes: the first establishes global ranges for the key
    columns, the second encodes each chunk consistently against those ranges.
    The encoded keys are then sorted in place and duplicates counted from
    adjacent equality, which avoids building any hash structure.
    """
    path = Path(path)
    parts: list[np.ndarray] = []

    ranges = (
        key_column_ranges(path, key_columns, chunk_size=chunk_size)
        if len(key_columns) > 1
        else {}
    )
    if len(key_columns) > 1:
        # Guard against silent int64 overflow in the packed representation.
        product = 1
        for col in key_columns:
            lo, hi = ranges[col]
            product *= hi - lo + 1
        if product > np.iinfo("int64").max:
            raise OverflowError(
                f"composite key space {product} exceeds int64 for {key_columns}"
            )

    for chunk in iter_chunks(path, chunk_size=chunk_size, usecols=key_columns):
        if len(key_columns) == 1:
            parts.append(chunk[key_columns[0]].to_numpy(dtype="int64", copy=True))
        else:
            parts.append(encode_composite_key(chunk, key_columns, ranges))
        del chunk
        gc.collect()

    if not parts:
        return {"key": key_columns, "n_rows": 0, "n_unique": 0, "n_duplicate_rows": 0}

    keys = np.concatenate(parts)
    del parts
    gc.collect()

    keys.sort(kind="stable")
    n_rows = int(keys.size)
    is_new = np.empty(n_rows, dtype=bool)
    is_new[0] = True
    np.not_equal(keys[1:], keys[:-1], out=is_new[1:])
    n_unique = int(is_new.sum())
    del keys, is_new
    gc.collect()

    return {
        "key": key_columns,
        "n_rows": n_rows,
        "n_unique": n_unique,
        "n_duplicate_rows": n_rows - n_unique,
        "is_unique": n_rows == n_unique,
    }


def range_check(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Flag values that violate the semantics implied by column naming.

    Home Credit's naming is systematic, which makes these checks meaningful
    rather than arbitrary:

    * ``AMT_*``  monetary amounts, should not be negative
    * ``CNT_*``  counts, should not be negative
    * ``DAYS_*`` measured backwards from the application date, so they should
      be negative - except for the ``DAYS_EMPLOYED`` sentinel

    Violations are reported, never corrected here. Correction is a feature
    engineering decision and belongs in Phase 4.
    """
    findings: list[dict[str, Any]] = []
    for col, stats in profile["columns"].items():
        if stats["kind"] != "numeric":
            continue
        lo, hi = stats["min"], stats["max"]
        if lo is None or hi is None:
            continue

        if col.startswith("AMT_") and lo < 0:
            findings.append({
                "column": col, "issue": "negative monetary amount",
                "min": lo, "n_negative": stats["negatives"], "severity": "review",
            })
        if col.startswith("CNT_") and lo < 0:
            findings.append({
                "column": col, "issue": "negative count",
                "min": lo, "n_negative": stats["negatives"], "severity": "review",
            })
        if col.startswith("DAYS_") and hi > 0:
            is_sentinel = abs(hi - DAYS_EMPLOYED_SENTINEL) < 1
            findings.append({
                "column": col,
                "issue": "sentinel value in a backwards-dated column"
                         if is_sentinel else "positive value in a backwards-dated column",
                "max": hi,
                "severity": "known-sentinel" if is_sentinel else "review",
            })
    return findings


_MISSING_COLUMNS = ["column", "kind", "missing", "missing_pct", "n_distinct"]


def missing_value_report(profile: dict[str, Any], *, threshold: float = 0.0) -> pd.DataFrame:
    """Per-column missingness, worst first.

    Returns an empty frame *with the expected columns* when nothing clears the
    threshold, so callers can sort and filter it unconditionally. A bare
    ``pd.DataFrame([])`` has no columns at all and raises on ``sort_values``.
    """
    rows = [
        {
            "column": col,
            "kind": stats["kind"],
            "missing": stats["missing"],
            "missing_pct": stats["missing_pct"],
            "n_distinct": stats["n_distinct"],
        }
        for col, stats in profile["columns"].items()
        if stats["missing_pct"] >= threshold
    ]
    if not rows:
        return pd.DataFrame(columns=_MISSING_COLUMNS)
    return pd.DataFrame(rows).sort_values("missing_pct", ascending=False).reset_index(drop=True)


def cardinality_report(profile: dict[str, Any]) -> pd.DataFrame:
    """Categorical columns and how many levels each has."""
    rows = [
        {
            "column": col,
            "n_distinct": stats["n_distinct"],
            "high_cardinality": stats["high_cardinality"],
            "missing_pct": stats["missing_pct"],
            "top_value": stats["top_values"][0]["value"] if stats.get("top_values") else None,
            "top_value_pct": stats["top_values"][0]["pct"] if stats.get("top_values") else None,
        }
        for col, stats in profile["columns"].items()
        if stats["kind"] == "categorical"
    ]
    if not rows:
        return pd.DataFrame(columns=["column", "n_distinct", "high_cardinality",
                                     "missing_pct", "top_value", "top_value_pct"])
    return pd.DataFrame(rows).sort_values("n_distinct", ascending=False, na_position="first").reset_index(drop=True)


def column_quantiles(
    path: str | Path, column: str, quantiles: tuple[float, ...] = (0.01, 0.25, 0.5, 0.75, 0.99)
) -> dict[str, float]:
    """Exact quantiles for one column, read in isolation.

    Quantiles cannot be combined across chunks, so this is the deliberate
    exception to the streaming rule: a single column of even the largest table
    is a few hundred MB at float32, which is affordable when nothing else is
    resident.
    """
    series = pd.read_csv(path, usecols=[column]).iloc[:, 0].astype("float32")
    values = series.dropna().to_numpy()
    del series
    gc.collect()
    if values.size == 0:
        return {f"q{int(q*100)}": float("nan") for q in quantiles}
    out = {f"q{int(q*100)}": float(np.quantile(values, q)) for q in quantiles}
    del values
    gc.collect()
    return out
