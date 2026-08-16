"""Streaming group aggregation and join-safety assertions.

Streaming aggregation
---------------------
Chunk boundaries cut through groups, so a per-chunk ``groupby.mean()`` is
wrong. What *is* correct is to accumulate only combinable partials - count,
sum, sum of squares, min, max - and derive mean and standard deviation at the
end:

    mean = sum / count
    var  = sumsq / count - mean^2

Both are exact, not approximations. Median and quantiles are **not**
combinable and are deliberately unavailable here; asking for one raises rather
than silently returning something wrong.

Running state is folded after every chunk instead of collecting partials in a
list, so memory is bounded by ``n_groups x n_statistics`` rather than by the
size of the file.

Join safety
-----------
Every join in this pipeline goes through :func:`safe_left_join`, which asserts
that the applicant count is unchanged and that no row multiplication occurred.
A silent one-to-many join is the classic way a feature pipeline corrupts a
dataset while every individual step looks fine.
"""

from __future__ import annotations

import gc
from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

COMBINABLE = {"count", "sum", "min", "max", "mean", "std", "nonzero"}


class JoinSafetyError(RuntimeError):
    """Raised when a join changes the applicant population unexpectedly."""


class StreamingGroupAggregator:
    """Accumulate per-group statistics across chunks.

    Parameters
    ----------
    key:
        Column to group by.
    specs:
        ``{column: [statistics]}``. Supported statistics are ``count``, ``sum``,
        ``min``, ``max``, ``mean``, ``std`` and ``nonzero`` (the count of rows
        where the column is non-zero and not null).
    prefix:
        Prepended to every output column name.
    """

    def __init__(self, key: str, specs: dict[str, Iterable[str]], prefix: str = "") -> None:
        self.key = key
        self.prefix = prefix
        self.specs = {col: list(stats) for col, stats in specs.items()}

        unsupported = {s for stats in self.specs.values() for s in stats} - COMBINABLE
        if unsupported:
            raise ValueError(
                f"statistics {sorted(unsupported)} cannot be combined across chunks. "
                "Median and quantiles require a full-table pass."
            )
        self._state: pd.DataFrame | None = None
        self._n_rows = 0
        self._n_chunks = 0

    def update(self, chunk: pd.DataFrame) -> None:
        """Fold one chunk into the running state."""
        if chunk.empty:
            return
        self._n_rows += len(chunk)
        self._n_chunks += 1

        frames = []
        grouped = chunk.groupby(self.key, observed=True)

        # Row count per group, needed by every derived mean.
        frames.append(grouped.size().rename("__rows__").to_frame())

        for col, stats in self.specs.items():
            if col not in chunk.columns:
                continue
            g = grouped[col]
            wanted = set(stats)
            if wanted & {"count", "mean", "std"}:
                frames.append(g.count().rename(f"{col}__count").to_frame())
            if wanted & {"sum", "mean", "std"}:
                frames.append(g.sum(min_count=1).rename(f"{col}__sum").to_frame())
            if wanted & {"std"}:
                sq = chunk[[self.key]].assign(_sq=chunk[col].astype("float64") ** 2)
                frames.append(
                    sq.groupby(self.key, observed=True)["_sq"].sum(min_count=1)
                    .rename(f"{col}__sumsq").to_frame()
                )
            if "min" in wanted:
                frames.append(g.min().rename(f"{col}__min").to_frame())
            if "max" in wanted:
                frames.append(g.max().rename(f"{col}__max").to_frame())
            if "nonzero" in wanted:
                nz = chunk[[self.key]].assign(_nz=(chunk[col].fillna(0) != 0).astype("int32"))
                frames.append(
                    nz.groupby(self.key, observed=True)["_nz"].sum()
                    .rename(f"{col}__nonzero").to_frame()
                )

        partial = pd.concat(frames, axis=1)
        del frames
        self._state = partial if self._state is None else self._fold(self._state, partial)
        del partial
        gc.collect()

    @staticmethod
    def _fold(state: pd.DataFrame, partial: pd.DataFrame) -> pd.DataFrame:
        """Combine two partial-statistic frames."""
        combined = pd.concat([state, partial], axis=0)
        grouped = combined.groupby(level=0)

        pieces = {}
        for column in combined.columns:
            if column.endswith("__min"):
                pieces[column] = grouped[column].min()
            elif column.endswith("__max"):
                pieces[column] = grouped[column].max()
            else:  # counts, sums, sums of squares and row counts all add
                pieces[column] = grouped[column].sum(min_count=1)
        del combined, grouped
        return pd.DataFrame(pieces)

    def result(self) -> pd.DataFrame:
        """Derive the final statistics from the accumulated state."""
        if self._state is None:
            return pd.DataFrame()

        state = self._state
        out = pd.DataFrame(index=state.index)
        out[f"{self.prefix}COUNT"] = state["__rows__"].astype("int32")

        for col, stats in self.specs.items():
            wanted = set(stats)
            count_col = f"{col}__count"
            sum_col = f"{col}__sum"

            if "count" in wanted and count_col in state:
                out[f"{self.prefix}{col}_COUNT"] = state[count_col].astype("int32")
            if "sum" in wanted and sum_col in state:
                out[f"{self.prefix}{col}_SUM"] = state[sum_col]
            if "min" in wanted and f"{col}__min" in state:
                out[f"{self.prefix}{col}_MIN"] = state[f"{col}__min"]
            if "max" in wanted and f"{col}__max" in state:
                out[f"{self.prefix}{col}_MAX"] = state[f"{col}__max"]
            if "nonzero" in wanted and f"{col}__nonzero" in state:
                out[f"{self.prefix}{col}_NONZERO"] = state[f"{col}__nonzero"].astype("int32")

            if wanted & {"mean", "std"} and count_col in state and sum_col in state:
                counts = state[count_col].replace(0, np.nan)
                mean = state[sum_col] / counts
                if "mean" in wanted:
                    out[f"{self.prefix}{col}_MEAN"] = mean
                if "std" in wanted and f"{col}__sumsq" in state:
                    var = state[f"{col}__sumsq"] / counts - mean**2
                    # Cancellation can push a mathematically non-negative
                    # variance slightly below zero; clip rather than emit NaN.
                    out[f"{self.prefix}{col}_STD"] = np.sqrt(var.clip(lower=0))

        out.index.name = self.key
        logger.info("%saggregated %s rows over %d chunks -> %s groups, %d features",
                    self.prefix, f"{self._n_rows:,}", self._n_chunks,
                    f"{len(out):,}", out.shape[1])
        return out

    @property
    def n_rows_seen(self) -> int:
        return self._n_rows


def iter_id_partitions(
    path,
    partition_key: str,
    n_partitions: int,
    *,
    usecols: list[str],
    chunk_size: int = 2_000_000,
    keep_ids: np.ndarray | None = None,
):
    """Yield the table one applicant-partition at a time, fully materialised.

    Why this exists
    ---------------
    Some aggregations cannot be done chunk-by-chunk because they need every row
    of a group at once. Collapsing split payments is the example that forces
    the issue: an installment settled in two payments must be summed across
    both rows, and if those rows land in different chunks a per-chunk collapse
    silently produces two half-paid installments instead of one paid one.

    Chunking by row position cannot fix this, because the file is **not**
    grouped by ``SK_ID_PREV``: measurement shows 13,457,849 runs of equal
    ``SK_ID_PREV`` for only 997,752 distinct values, so a given loan's rows are
    scattered throughout the file.

    Partitioning by ``SK_ID_CURR % n`` instead guarantees that every row
    belonging to an applicant - and therefore every row of every loan and
    installment of that applicant - lands in the same partition, whatever the
    file order. Each partition is then small enough to collapse exactly in
    memory.

    The cost is ``n_partitions`` passes over the file. That is the right trade:
    correctness here is not negotiable, and a pass over the largest table takes
    a few seconds.
    """
    from src.data.load import iter_chunks

    for p in range(n_partitions):
        parts = []
        for chunk in iter_chunks(path, chunk_size=chunk_size, usecols=usecols):
            selected = chunk[chunk[partition_key] % n_partitions == p]
            if keep_ids is not None and not selected.empty:
                selected = selected[selected[partition_key].isin(keep_ids)]
            if not selected.empty:
                parts.append(selected)
            del chunk, selected
            gc.collect()

        if not parts:
            continue
        frame = pd.concat(parts, ignore_index=True)
        del parts
        gc.collect()
        logger.info("partition %d/%d: %s rows", p + 1, n_partitions, f"{len(frame):,}")
        yield frame
        del frame
        gc.collect()


def categorical_share(
    frame: pd.DataFrame,
    key: str,
    column: str,
    prefix: str,
    *,
    min_share: float = 0.0,
) -> pd.DataFrame:
    """Share of a group's rows falling in each level of a categorical column.

    Produces features such as ``PREV_NAME_CONTRACT_STATUS_Refused_SHARE`` -
    "what fraction of this applicant's previous applications were refused".
    Shares rather than counts, so the feature is comparable between an
    applicant with 2 prior applications and one with 40.
    """
    dummies = pd.get_dummies(frame[column].astype("object"), prefix="", prefix_sep="")
    if dummies.empty:
        return pd.DataFrame(index=pd.Index([], name=key))

    dummies[key] = frame[key].to_numpy()
    shares = dummies.groupby(key, observed=True).mean()

    if min_share > 0:
        keep = shares.columns[(shares > 0).mean() >= min_share]
        shares = shares[keep]

    shares.columns = [
        f"{prefix}{column}_{str(c).replace(' ', '_').replace('/', '_')}_SHARE"
        for c in shares.columns
    ]
    return shares.astype("float32")


def safe_left_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    on: str,
    label: str,
    expect_rows: int | None = None,
) -> pd.DataFrame:
    """Left-join and assert nothing was lost or duplicated.

    Raises :class:`JoinSafetyError` rather than warning, because a join that
    quietly multiplies rows produces a feature matrix that looks fine and
    trains a model that is wrong.
    """
    n_before = len(left)
    expect = expect_rows if expect_rows is not None else n_before

    if right.index.name == on:
        right_keys = right.index
    elif on in right.columns:
        right_keys = pd.Index(right[on])
    else:
        raise JoinSafetyError(f"[{label}] right frame has no key '{on}'")

    if not right_keys.is_unique:
        n_dupes = len(right_keys) - right_keys.nunique()
        raise JoinSafetyError(
            f"[{label}] right frame has {n_dupes:,} duplicate '{on}' values; "
            "joining would multiply rows"
        )

    merged = left.merge(right, how="left", on=on) if on in right.columns else \
        left.merge(right, how="left", left_on=on, right_index=True)

    if len(merged) != expect:
        raise JoinSafetyError(
            f"[{label}] row count changed: {n_before:,} -> {len(merged):,} (expected {expect:,})"
        )
    if merged[on].nunique() != merged.shape[0]:
        raise JoinSafetyError(f"[{label}] '{on}' is no longer unique after the join")

    matched = merged[right.columns[0] if on in right.columns else right.columns[0]].notna().sum() \
        if len(right.columns) else 0
    coverage = matched / n_before if n_before else 0.0
    logger.info("[%s] joined %s features, %s of %s applicants matched (%.1f%%)",
                label, right.shape[1], f"{matched:,}", f"{n_before:,}", 100 * coverage)
    return merged


def assert_unique_key(frame: pd.DataFrame, key: str, label: str) -> None:
    if key in frame.columns:
        values = frame[key]
    elif frame.index.name == key:
        values = frame.index.to_series()
    else:
        raise JoinSafetyError(f"[{label}] key '{key}' not found")
    if values.duplicated().any():
        raise JoinSafetyError(
            f"[{label}] '{key}' has {int(values.duplicated().sum()):,} duplicates"
        )


def downcast(frame: pd.DataFrame) -> pd.DataFrame:
    """Shrink float64/int64 columns produced by aggregation."""
    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_float_dtype(series):
            frame[col] = series.astype("float32")
        elif pd.api.types.is_integer_dtype(series):
            frame[col] = pd.to_numeric(series, downcast="integer")
    return frame


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide, mapping division by zero to NaN rather than infinity.

    Infinities break LightGBM's histogram binning and silently poison the
    logistic baseline's scaler, so they are never allowed into the matrix.
    """
    result = numerator / denominator.replace(0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)
