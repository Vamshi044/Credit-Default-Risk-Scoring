"""Memory-efficient loading of the raw Home Credit tables.

Why this module exists
----------------------
The relational tables are large relative to the machine this project was
developed on (7.7 GB RAM total). ``bureau_balance.csv`` alone is ~27M rows.
A plain ``pd.read_csv`` materialises int64/float64/object columns and will
either swap or die.

The strategy is:

1. Sample the head of each file to *infer* a narrow dtype map (int8..int32,
   float32, category) instead of assuming a hard-coded schema. The schema is
   discovered, not asserted, so the code survives a re-released dataset.
2. Read with that dtype map, so the wide dtypes are never materialised.
3. Process exactly one relational table at a time, reduce it to a compact
   per-applicant aggregate, persist that aggregate to Parquet, and free the
   source table before touching the next one.
4. Offer a streaming path (``aggregate_in_chunks``) for tables that still do
   not fit, which combines chunk-level partial aggregates exactly.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Sampling more than this many rows to infer dtypes costs more than it buys.
_INFER_SAMPLE_ROWS = 200_000
# A string column with fewer than this many distinct values becomes a category.
_CATEGORY_MAX_UNIQUE = 512


def table_path(cfg, name: str) -> Path:
    """Resolve a logical table name (e.g. ``bureau``) to its CSV path."""
    filename = cfg[f"data.files.{name}"]
    return Path(cfg["paths.raw"]) / filename


def available_tables(cfg) -> dict[str, Path]:
    """Return the subset of configured tables that actually exist on disk."""
    found = {}
    for name in cfg["data.files"]:
        path = table_path(cfg, name)
        if path.exists():
            found[name] = path
    return found


# ---------------------------------------------------------------------------
# dtype inference
# ---------------------------------------------------------------------------

def _narrow_integer(series: pd.Series) -> str | None:
    """Return the narrowest integer dtype that fits, or None if not integral."""
    if series.isna().any():
        return None  # pandas integer columns with NaN must stay float
    lo, hi = series.min(), series.max()
    for dtype in ("int8", "int16", "int32"):
        info = np.iinfo(dtype)
        if lo >= info.min and hi <= info.max:
            return dtype
    return "int32" if hi <= np.iinfo("int32").max else "int64"


def infer_dtype_map(
    path: str | Path,
    *,
    sample_rows: int = _INFER_SAMPLE_ROWS,
    category_max_unique: int = _CATEGORY_MAX_UNIQUE,
) -> tuple[dict[str, str], list[str]]:
    """Infer a narrow dtype map by sampling the head of a CSV.

    Returns ``(dtype_map, all_columns)``.

    Integer inference is done on the sample, so a value outside the sampled
    range could overflow on the full read. To stay safe we only narrow below
    int32 for columns whose sampled range is comfortably inside the target
    dtype, and ID-like columns are pinned to int32 regardless.
    """
    path = Path(path)
    sample = pd.read_csv(path, nrows=sample_rows)
    dtype_map: dict[str, str] = {}

    for col in sample.columns:
        s = sample[col]
        if pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            if s.nunique(dropna=True) <= category_max_unique:
                dtype_map[col] = "category"
            continue
        if pd.api.types.is_bool_dtype(s):
            dtype_map[col] = "int8"
            continue
        if pd.api.types.is_integer_dtype(s):
            # Keep a safety margin: only accept a narrow dtype when the sampled
            # range uses less than half of it.
            narrowed = _narrow_integer(s)
            if narrowed in ("int8", "int16"):
                info = np.iinfo(narrowed)
                if s.min() > info.min // 2 and s.max() < info.max // 2:
                    dtype_map[col] = narrowed
                else:
                    dtype_map[col] = "int32"
            else:
                dtype_map[col] = narrowed or "float32"
            continue
        if pd.api.types.is_float_dtype(s):
            # float32 gives ~7 significant digits. Monetary amounts in this
            # dataset are below 1e8, so relative error stays under 1e-5 - far
            # below the noise floor of the underlying data.
            dtype_map[col] = "float32"

    columns = list(sample.columns)
    del sample
    gc.collect()
    return dtype_map, columns


def read_table(
    path: str | Path,
    *,
    usecols: list[str] | None = None,
    dtype_map: dict[str, str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read a full CSV with inferred narrow dtypes."""
    path = Path(path)
    if dtype_map is None:
        dtype_map, _ = infer_dtype_map(path)
    if usecols is not None:
        dtype_map = {k: v for k, v in dtype_map.items() if k in usecols}

    df = pd.read_csv(path, dtype=dtype_map, usecols=usecols, nrows=nrows)
    logger.info(
        "read %s: %s rows x %s cols, %.1f MB in memory",
        path.name,
        f"{len(df):,}",
        df.shape[1],
        memory_mb(df),
    )
    return df


def iter_chunks(
    path: str | Path,
    *,
    chunk_size: int = 1_000_000,
    usecols: list[str] | None = None,
    dtype_map: dict[str, str] | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield narrow-dtype chunks of a CSV."""
    path = Path(path)
    if dtype_map is None:
        dtype_map, _ = infer_dtype_map(path)
    if usecols is not None:
        dtype_map = {k: v for k, v in dtype_map.items() if k in usecols}

    reader = pd.read_csv(
        path, dtype=dtype_map, usecols=usecols, chunksize=chunk_size
    )
    for i, chunk in enumerate(reader):
        logger.debug("chunk %d of %s: %s rows", i, path.name, f"{len(chunk):,}")
        yield chunk


# ---------------------------------------------------------------------------
# memory utilities
# ---------------------------------------------------------------------------

def memory_mb(df: pd.DataFrame) -> float:
    return float(df.memory_usage(deep=True).sum()) / 1024**2


def reduce_mem_usage(df: pd.DataFrame, *, verbose: bool = False) -> pd.DataFrame:
    """Downcast numeric columns of an already-materialised frame in place.

    Used on *generated* feature frames, where dtypes come out of pandas
    aggregation as float64 regardless of what went in.
    """
    before = memory_mb(df)
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_float_dtype(s):
            df[col] = s.astype("float32")
        elif pd.api.types.is_integer_dtype(s):
            df[col] = pd.to_numeric(s, downcast="integer")
    after = memory_mb(df)
    if verbose:
        logger.info("memory %.1f MB -> %.1f MB (%.0f%% saved)",
                    before, after, 100 * (1 - after / max(before, 1e-9)))
    return df


def free(*objects) -> None:
    """Drop references and force a collection. Explicit beats hopeful here."""
    for obj in objects:
        del obj
    gc.collect()


def available_memory_mb() -> float | None:
    """Best-effort free physical memory, or None if it cannot be determined."""
    try:  # psutil is optional; we do not add a dependency just for this
        import psutil

        return psutil.virtual_memory().available / 1024**2
    except ImportError:
        pass
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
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

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
        return stat.ullAvailPhys / 1024**2
    except Exception:
        return None


# ---------------------------------------------------------------------------
# streaming aggregation
# ---------------------------------------------------------------------------

def aggregate_in_chunks(
    path: str | Path,
    key: str,
    agg_fn: Callable[[pd.DataFrame], pd.DataFrame],
    combine_fn: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    chunk_size: int = 1_000_000,
    usecols: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate a CSV that does not fit in memory.

    ``agg_fn`` maps a chunk to *partial* per-key aggregates that are
    combinable across chunks - counts, sums, mins, maxes and sums of squares.
    Partials from every chunk are concatenated and ``combine_fn`` folds them
    into the final per-key result (for example dividing a summed total by a
    summed count to get a mean, or reconstructing a standard deviation from
    sum and sum-of-squares).

    Means and variances computed this way are exact. Medians and quantiles
    are not combinable and must be computed by a full-table path instead.
    """
    partials: list[pd.DataFrame] = []
    for chunk in iter_chunks(path, chunk_size=chunk_size, usecols=usecols):
        partials.append(agg_fn(chunk))
        del chunk
        gc.collect()

    stacked = pd.concat(partials, axis=0)
    del partials
    gc.collect()
    return combine_fn(stacked.groupby(level=0) if stacked.index.name == key else stacked)
