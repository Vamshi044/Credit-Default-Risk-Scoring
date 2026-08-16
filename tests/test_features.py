"""Tests for feature generation.

The split-payment tests use the real example found during validation:

    SK_ID_PREV 1000005, installment 9, AMT_INSTALMENT 14,713.61
        payment 1:  14,710.82  on day -1445
        payment 2:       2.79  on day -1484

That installment was paid essentially in full. Any implementation that treats
the 2.79 row as its own installment will report a catastrophic shortfall, and
these tests exist to make that failure loud.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.aggregation import (
    JoinSafetyError,
    StreamingGroupAggregator,
    categorical_share,
    safe_left_join,
    safe_ratio,
)
from src.features.installment_features import (
    _slope,
    installment_level_frame,
)

# The real rows, verified against the raw file.
REAL_SPLIT_EXAMPLE = pd.DataFrame({
    "SK_ID_CURR": [100003, 100003],
    "SK_ID_PREV": [1000005, 1000005],
    "NUM_INSTALMENT_NUMBER": [9, 9],
    "AMT_INSTALMENT": [14713.605469, 14713.605469],
    "AMT_PAYMENT": [14710.815430, 2.790000],
    "DAYS_INSTALMENT": [-1450.0, -1450.0],
    "DAYS_ENTRY_PAYMENT": [-1445.0, -1484.0],
})


# ---------------------------------------------------------------------------
# split payments
# ---------------------------------------------------------------------------

def test_split_payment_collapses_to_one_installment():
    result = installment_level_frame(REAL_SPLIT_EXAMPLE)
    assert len(result) == 1, "two payment rows must collapse to one installment"
    assert result.iloc[0]["n_payments"] == 2
    assert result.iloc[0]["is_split"] == 1


def test_split_payment_sums_to_full_completion():
    """The whole point: this installment was paid, not 0.02% paid."""
    row = installment_level_frame(REAL_SPLIT_EXAMPLE).iloc[0]
    assert row["paid"] == pytest.approx(14713.605, rel=1e-5)
    assert row["completion_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert row["shortfall"] == pytest.approx(0.0, abs=0.01)


def test_naive_row_level_ratio_would_be_wrong():
    """Documents the bug this design prevents, so the test fails loudly if
    someone 'simplifies' the collapse away."""
    naive = REAL_SPLIT_EXAMPLE["AMT_PAYMENT"] / REAL_SPLIT_EXAMPLE["AMT_INSTALMENT"]
    assert naive.min() < 0.001          # the 2.79 row looks like a total default
    correct = installment_level_frame(REAL_SPLIT_EXAMPLE)["completion_ratio"].iloc[0]
    assert correct == pytest.approx(1.0, abs=1e-5)


def test_settling_payment_date_is_used_for_delay():
    """days_paid takes the max (least negative) date - when the debt was
    actually cleared - not the earliest partial payment."""
    row = installment_level_frame(REAL_SPLIT_EXAMPLE).iloc[0]
    assert row["days_paid"] == -1445.0
    assert row["delay"] == pytest.approx(5.0)      # -1445 - (-1450)
    assert row["is_late"] == 1


def test_genuine_shortfall_is_still_detected():
    """The collapse must not paper over a real underpayment."""
    frame = pd.DataFrame({
        "SK_ID_CURR": [1, 1],
        "SK_ID_PREV": [10, 10],
        "NUM_INSTALMENT_NUMBER": [1, 1],
        "AMT_INSTALMENT": [1000.0, 1000.0],
        "AMT_PAYMENT": [300.0, 200.0],
        "DAYS_INSTALMENT": [-100.0, -100.0],
        "DAYS_ENTRY_PAYMENT": [-95.0, -90.0],
    })
    row = installment_level_frame(frame).iloc[0]
    assert row["paid"] == pytest.approx(500.0)
    assert row["completion_ratio"] == pytest.approx(0.5)
    assert row["shortfall"] == pytest.approx(500.0)
    assert row["excess"] == 0.0


def test_overpayment_records_excess_not_negative_shortfall():
    frame = pd.DataFrame({
        "SK_ID_CURR": [1], "SK_ID_PREV": [10], "NUM_INSTALMENT_NUMBER": [1],
        "AMT_INSTALMENT": [1000.0], "AMT_PAYMENT": [1500.0],
        "DAYS_INSTALMENT": [-100.0], "DAYS_ENTRY_PAYMENT": [-110.0],
    })
    row = installment_level_frame(frame).iloc[0]
    assert row["shortfall"] == 0.0
    assert row["excess"] == pytest.approx(500.0)
    assert row["is_early"] == 1 and row["is_late"] == 0


def test_missed_payment_is_flagged():
    frame = pd.DataFrame({
        "SK_ID_CURR": [1], "SK_ID_PREV": [10], "NUM_INSTALMENT_NUMBER": [1],
        "AMT_INSTALMENT": [1000.0], "AMT_PAYMENT": [np.nan],
        "DAYS_INSTALMENT": [-100.0], "DAYS_ENTRY_PAYMENT": [np.nan],
    })
    row = installment_level_frame(frame).iloc[0]
    assert row["is_missed"] == 1


def test_distinct_installments_are_not_merged():
    """Different NUM_INSTALMENT_NUMBER values must stay separate."""
    frame = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 1],
        "SK_ID_PREV": [10, 10, 10],
        "NUM_INSTALMENT_NUMBER": [1, 2, 3],
        "AMT_INSTALMENT": [100.0, 100.0, 100.0],
        "AMT_PAYMENT": [100.0, 100.0, 100.0],
        "DAYS_INSTALMENT": [-300.0, -270.0, -240.0],
        "DAYS_ENTRY_PAYMENT": [-300.0, -270.0, -240.0],
    })
    assert len(installment_level_frame(frame)) == 3


def test_same_installment_number_across_different_loans_stays_separate():
    frame = pd.DataFrame({
        "SK_ID_CURR": [1, 1],
        "SK_ID_PREV": [10, 11],           # different loans
        "NUM_INSTALMENT_NUMBER": [1, 1],  # same installment number
        "AMT_INSTALMENT": [100.0, 200.0],
        "AMT_PAYMENT": [100.0, 200.0],
        "DAYS_INSTALMENT": [-300.0, -300.0],
        "DAYS_ENTRY_PAYMENT": [-300.0, -300.0],
    })
    assert len(installment_level_frame(frame)) == 2


# ---------------------------------------------------------------------------
# trend guard
# ---------------------------------------------------------------------------

def test_slope_returns_nan_below_minimum_observations():
    x = np.array([-100.0, -90.0, -80.0])
    y = np.array([1.0, 2.0, 3.0])
    assert np.isnan(_slope(y, x))


def test_slope_is_correct_with_enough_observations():
    x = np.arange(-100.0, -20.0, 10.0)          # 8 points
    y = 2.0 * x + 5.0
    assert _slope(y, x) == pytest.approx(2.0)


def test_slope_handles_constant_x():
    x = np.full(8, -50.0)
    y = np.arange(8.0)
    assert np.isnan(_slope(y, x))


# ---------------------------------------------------------------------------
# streaming aggregation
# ---------------------------------------------------------------------------

@pytest.fixture
def grouped_frame():
    rng = np.random.default_rng(0)
    n = 4_000
    return pd.DataFrame({
        "SK_ID_CURR": rng.integers(1, 200, n),
        "amount": rng.uniform(0, 1000, n),
        "flag": rng.integers(0, 2, n),
    })


def test_streaming_aggregation_matches_pandas(grouped_frame):
    agg = StreamingGroupAggregator(
        "SK_ID_CURR", {"amount": ["sum", "mean", "min", "max", "std", "count"]}, prefix="T_"
    )
    for start in range(0, len(grouped_frame), 271):     # uneven chunks
        agg.update(grouped_frame.iloc[start:start + 271])
    result = agg.result()

    truth = grouped_frame.groupby("SK_ID_CURR")["amount"]
    assert result["T_amount_SUM"].sort_index().values == pytest.approx(
        truth.sum().sort_index().values, rel=1e-9)
    assert result["T_amount_MEAN"].sort_index().values == pytest.approx(
        truth.mean().sort_index().values, rel=1e-9)
    assert result["T_amount_MIN"].sort_index().values == pytest.approx(
        truth.min().sort_index().values)
    assert result["T_amount_MAX"].sort_index().values == pytest.approx(
        truth.max().sort_index().values)
    # Population standard deviation, so ddof=0 on the pandas side.
    assert result["T_amount_STD"].sort_index().values == pytest.approx(
        truth.std(ddof=0).sort_index().values, rel=1e-5)


def test_streaming_row_count_matches(grouped_frame):
    agg = StreamingGroupAggregator("SK_ID_CURR", {"amount": ["sum"]}, prefix="T_")
    for start in range(0, len(grouped_frame), 500):
        agg.update(grouped_frame.iloc[start:start + 500])
    result = agg.result()
    truth = grouped_frame.groupby("SK_ID_CURR").size()
    assert result["T_COUNT"].sort_index().values.tolist() == truth.sort_index().values.tolist()


def test_chunk_size_does_not_change_aggregation(grouped_frame):
    def run(size):
        agg = StreamingGroupAggregator("SK_ID_CURR", {"amount": ["mean", "std"]}, prefix="T_")
        for start in range(0, len(grouped_frame), size):
            agg.update(grouped_frame.iloc[start:start + size])
        return agg.result().sort_index()

    a, b = run(97), run(4_000)
    assert a["T_amount_MEAN"].values == pytest.approx(b["T_amount_MEAN"].values, rel=1e-9)
    assert a["T_amount_STD"].values == pytest.approx(b["T_amount_STD"].values, rel=1e-6)


def test_non_combinable_statistic_is_rejected():
    with pytest.raises(ValueError, match="cannot be combined"):
        StreamingGroupAggregator("k", {"x": ["median"]})


# ---------------------------------------------------------------------------
# join safety
# ---------------------------------------------------------------------------

def test_safe_left_join_preserves_rows():
    left = pd.DataFrame({"SK_ID_CURR": [1, 2, 3]})
    right = pd.DataFrame({"F": [10.0, 20.0]}, index=pd.Index([1, 2], name="SK_ID_CURR"))
    merged = safe_left_join(left, right, on="SK_ID_CURR", label="test")
    assert len(merged) == 3
    assert merged["F"].isna().sum() == 1


def test_safe_left_join_rejects_duplicate_keys():
    left = pd.DataFrame({"SK_ID_CURR": [1, 2]})
    right = pd.DataFrame({"SK_ID_CURR": [1, 1], "F": [1.0, 2.0]})
    with pytest.raises(JoinSafetyError, match="duplicate"):
        safe_left_join(left, right, on="SK_ID_CURR", label="dupes")


def test_categorical_share_sums_to_one_per_group():
    frame = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 1, 2, 2],
        "STATUS": ["Approved", "Refused", "Approved", "Refused", "Refused"],
    })
    shares = categorical_share(frame, "SK_ID_CURR", "STATUS", "PREV_")
    assert shares.sum(axis=1).values == pytest.approx([1.0, 1.0])
    assert shares.loc[1, "PREV_STATUS_Approved_SHARE"] == pytest.approx(2 / 3)
    assert shares.loc[2, "PREV_STATUS_Refused_SHARE"] == pytest.approx(1.0)


def test_safe_ratio_maps_zero_denominator_to_nan():
    result = safe_ratio(pd.Series([1.0, 2.0, 3.0]), pd.Series([2.0, 0.0, 1.0]))
    assert result.iloc[0] == pytest.approx(0.5)
    assert np.isnan(result.iloc[1])
    assert not np.isinf(result).any()
