"""Tests for the streaming validation primitives.

The streaming accumulators are checked against the obvious in-memory answer.
If a streamed statistic disagrees with pandas on a small table, it will
disagree on a 27M-row one too - and there it would be invisible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.validate import (
    CategoricalAccumulator,
    NumericAccumulator,
    duplicate_key_analysis,
    missing_value_report,
    profile_table,
    range_check,
)


@pytest.fixture
def csv_path(tmp_path):
    """A small table with known, deliberately awkward contents."""
    rng = np.random.default_rng(0)
    n = 5_000
    frame = pd.DataFrame({
        "SK_ID_CURR": np.arange(100_000, 100_000 + n, dtype="int64"),
        "MONTHS_BALANCE": rng.integers(-96, 1, n),
        "AMT_CREDIT": rng.uniform(0, 1e6, n),
        "AMT_NEGATIVE": rng.uniform(-500, 500, n),
        "CNT_CHILDREN": rng.integers(0, 5, n),
        "DAYS_BIRTH": -rng.integers(7_000, 25_000, n),
        "CATEGORY": rng.choice(["alpha", "beta", "gamma"], n),
    })
    # Inject missing values into two columns at known rates.
    frame.loc[: n // 4 - 1, "AMT_CREDIT"] = np.nan
    frame.loc[: n // 10 - 1, "CATEGORY"] = None
    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)
    return path, frame


# ---------------------------------------------------------------------------
# accumulators
# ---------------------------------------------------------------------------

def test_numeric_accumulator_matches_pandas_across_chunks():
    rng = np.random.default_rng(1)
    values = pd.Series(rng.normal(100, 25, 10_000))
    values[:500] = np.nan

    acc = NumericAccumulator()
    for start in range(0, len(values), 997):        # deliberately uneven chunks
        acc.update(values.iloc[start:start + 997])
    result = acc.result()

    assert result["count"] == len(values)
    assert result["missing"] == 500
    assert result["min"] == pytest.approx(values.min())
    assert result["max"] == pytest.approx(values.max())
    assert result["mean"] == pytest.approx(values.mean(), rel=1e-9)
    # Population standard deviation; pandas defaults to the sample version.
    assert result["std"] == pytest.approx(values.std(ddof=0), rel=1e-6)


def test_numeric_accumulator_counts_signs_and_zeros():
    acc = NumericAccumulator()
    acc.update(pd.Series([-3.0, -1.0, 0.0, 0.0, 5.0]))
    result = acc.result()
    assert result["negatives"] == 2
    assert result["zeros"] == 2


def test_numeric_accumulator_stops_tracking_distinct_above_cap():
    acc = NumericAccumulator()
    acc.update(pd.Series(np.arange(10_000, dtype=float)))
    result = acc.result()
    assert result["high_cardinality"] is True
    assert result["n_distinct"] is None


def test_categorical_accumulator_matches_pandas_across_chunks():
    values = pd.Series(["a"] * 600 + ["b"] * 300 + ["c"] * 100)
    acc = CategoricalAccumulator()
    for start in range(0, len(values), 137):
        acc.update(values.iloc[start:start + 137])
    result = acc.result()

    assert result["count"] == 1000
    assert result["n_distinct"] == 3
    top = {d["value"]: d["count"] for d in result["top_values"]}
    assert top == {"a": 600, "b": 300, "c": 100}


# ---------------------------------------------------------------------------
# duplicate detection - the regression that matters
# ---------------------------------------------------------------------------

def test_composite_key_duplicates_match_pandas(csv_path):
    """Regression test for a real bug.

    The first implementation derived the packing offset and multiplier from
    each chunk's own min/max, so keys encoded in different chunks were not
    comparable. On bureau_balance it reported 4.3M duplicates that did not
    exist. Global ranges are now computed in a separate pass.

    A chunk size far smaller than the table is essential here: with a single
    chunk the bug is invisible.
    """
    path, frame = csv_path
    keys = ["SK_ID_CURR", "MONTHS_BALANCE"]
    result = duplicate_key_analysis(path, keys, chunk_size=250)

    expected_unique = len(frame[keys].drop_duplicates())
    assert result["n_rows"] == len(frame)
    assert result["n_unique"] == expected_unique
    assert result["n_duplicate_rows"] == len(frame) - expected_unique


def test_duplicate_detection_finds_planted_duplicates(tmp_path):
    frame = pd.DataFrame({
        "SK_ID_PREV": [1, 1, 2, 2, 3, 3, 3],
        "MONTHS_BALANCE": [-1, -1, -1, -2, -5, -5, -5],
    })
    path = tmp_path / "dupes.csv"
    frame.to_csv(path, index=False)

    result = duplicate_key_analysis(path, ["SK_ID_PREV", "MONTHS_BALANCE"], chunk_size=2)
    # Unique combinations: (1,-1), (2,-1), (2,-2), (3,-5) -> 4
    assert result["n_unique"] == 4
    assert result["n_duplicate_rows"] == 3
    assert result["is_unique"] is False


def test_single_key_duplicates(csv_path):
    path, frame = csv_path
    result = duplicate_key_analysis(path, ["SK_ID_CURR"], chunk_size=300)
    assert result["is_unique"] is True
    assert result["n_unique"] == len(frame)


def test_chunk_size_does_not_change_the_answer(csv_path):
    """Any chunking must give an identical result - that is the whole point."""
    path, _ = csv_path
    keys = ["SK_ID_CURR", "MONTHS_BALANCE"]
    answers = {
        duplicate_key_analysis(path, keys, chunk_size=size)["n_unique"]
        for size in (100, 999, 5_000, 50_000)
    }
    assert len(answers) == 1


# ---------------------------------------------------------------------------
# profiling and reports
# ---------------------------------------------------------------------------

def test_profile_matches_pandas(csv_path):
    path, frame = csv_path
    profile = profile_table(path, chunk_size=400)

    assert profile["n_rows"] == len(frame)
    assert profile["n_columns"] == frame.shape[1]

    credit = profile["columns"]["AMT_CREDIT"]
    assert credit["missing"] == int(frame["AMT_CREDIT"].isna().sum())
    assert credit["missing_pct"] == pytest.approx(frame["AMT_CREDIT"].isna().mean())
    assert credit["mean"] == pytest.approx(frame["AMT_CREDIT"].mean(), rel=1e-6)

    category = profile["columns"]["CATEGORY"]
    assert category["kind"] == "categorical"
    assert category["missing"] == int(frame["CATEGORY"].isna().sum())


def test_range_check_flags_negative_amounts_and_positive_days(csv_path):
    path, _ = csv_path
    findings = {f["column"]: f for f in range_check(profile_table(path, chunk_size=1_000))}
    assert "AMT_NEGATIVE" in findings
    assert findings["AMT_NEGATIVE"]["issue"] == "negative monetary amount"
    # DAYS_BIRTH is negative throughout, so it must not be flagged.
    assert "DAYS_BIRTH" not in findings


def test_range_check_recognises_the_employment_sentinel(tmp_path):
    frame = pd.DataFrame({"DAYS_EMPLOYED": [-1000, -2000, 365243, 365243]})
    path = tmp_path / "s.csv"
    frame.to_csv(path, index=False)
    findings = range_check(profile_table(path))
    assert len(findings) == 1
    assert findings[0]["severity"] == "known-sentinel"


def test_missing_report_returns_typed_empty_frame(csv_path):
    """Regression: an unfiltered empty frame has no columns and breaks sorting."""
    path, _ = csv_path
    report = missing_value_report(profile_table(path, chunk_size=1_000), threshold=0.99)
    assert report.empty
    assert list(report.columns) == ["column", "kind", "missing", "missing_pct", "n_distinct"]
