"""Tests for PSI drift detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.monitoring.psi import (
    classify_psi,
    feature_psi_report,
    psi_categorical,
    psi_numeric,
    score_psi,
)


def test_identical_distributions_give_zero_psi():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20_000)
    assert psi_numeric(x, x) == pytest.approx(0.0, abs=1e-9)


def test_resampled_same_distribution_stays_stable():
    """Two independent draws from one distribution must fall below the
    warning threshold; otherwise the metric would fire on sampling noise."""
    rng = np.random.default_rng(1)
    a = rng.normal(size=20_000)
    b = rng.normal(size=20_000)
    assert psi_numeric(a, b) < 0.10


def test_large_mean_shift_is_flagged_critical():
    rng = np.random.default_rng(2)
    reference = rng.normal(0, 1, 20_000)
    shifted = rng.normal(2.0, 1, 20_000)
    psi = psi_numeric(reference, shifted)
    assert psi > 0.25
    assert classify_psi(psi) == "critical"


def test_psi_increases_monotonically_with_shift_size():
    rng = np.random.default_rng(3)
    reference = rng.normal(0, 1, 20_000)
    values = [psi_numeric(reference, rng.normal(d, 1, 20_000)) for d in (0.1, 0.3, 0.6, 1.2)]
    assert values == sorted(values)


def test_variance_change_is_detected_without_a_mean_change():
    """A distribution can drift in shape while its mean is unchanged; PSI
    should catch that, which a simple mean-comparison monitor would not."""
    rng = np.random.default_rng(4)
    reference = rng.normal(0, 1, 20_000)
    widened = rng.normal(0, 3, 20_000)
    assert psi_numeric(reference, widened) > 0.10


def test_missingness_jump_is_treated_as_drift():
    """A feature that stops being collected has stable observed values but is
    a serious production incident. It must not read as stable."""
    rng = np.random.default_rng(5)
    reference = rng.normal(size=10_000)
    current = reference.copy()
    current[: 5_000] = np.nan
    assert psi_numeric(reference, current) > 0.25


def test_values_outside_the_reference_range_are_counted():
    """Outer bin edges are infinite, so new extreme values land in the end
    bins rather than being silently dropped."""
    reference = np.linspace(0, 1, 10_000)
    current = np.concatenate([np.linspace(0, 1, 5_000), np.full(5_000, 99.0)])
    assert psi_numeric(reference, current) > 0.25


def test_constant_reference_does_not_crash():
    assert not np.isnan(psi_numeric(np.ones(100), np.ones(100)))


def test_empty_input_returns_nan():
    assert np.isnan(psi_numeric(np.array([]), np.array([1.0, 2.0])))
    assert classify_psi(float("nan")) == "unknown"


def test_categorical_psi_zero_when_unchanged():
    x = pd.Series(["a"] * 60 + ["b"] * 30 + ["c"] * 10)
    assert psi_categorical(x, x) == pytest.approx(0.0, abs=1e-9)


def test_categorical_psi_detects_a_new_level():
    reference = pd.Series(["a"] * 700 + ["b"] * 300)
    current = pd.Series(["a"] * 400 + ["b"] * 300 + ["NEW"] * 300)
    assert psi_categorical(reference, current) > 0.25


def test_categorical_psi_handles_missing_as_a_level():
    reference = pd.Series(["a"] * 500 + ["b"] * 500)
    current = pd.Series(["a"] * 500 + [None] * 500)
    assert psi_categorical(reference, current) > 0.25


def test_classify_psi_boundaries():
    assert classify_psi(0.05) == "stable"
    assert classify_psi(0.10) == "warning"
    assert classify_psi(0.24) == "warning"
    assert classify_psi(0.25) == "critical"


def test_detail_frame_contributions_sum_to_psi():
    rng = np.random.default_rng(6)
    reference = rng.normal(0, 1, 10_000)
    current = rng.normal(0.5, 1, 10_000)
    psi, detail = psi_numeric(reference, current, return_detail=True)
    assert detail["contribution"].sum() == pytest.approx(psi)
    assert detail["reference_pct"].sum() == pytest.approx(1.0, abs=1e-3)


def test_feature_report_ranks_the_drifted_feature_first():
    rng = np.random.default_rng(7)
    n = 10_000
    reference = pd.DataFrame({
        "stable_num": rng.normal(0, 1, n),
        "drifted_num": rng.normal(0, 1, n),
        "stable_cat": rng.choice(["x", "y", "z"], n),
    })
    current = pd.DataFrame({
        "stable_num": rng.normal(0, 1, n),
        "drifted_num": rng.normal(2.5, 1, n),
        "stable_cat": rng.choice(["x", "y", "z"], n),
    })
    report = feature_psi_report(reference, current)
    assert report.iloc[0]["feature"] == "drifted_num"
    assert report.iloc[0]["status"] == "critical"
    assert set(report.loc[report["feature"] != "drifted_num", "status"]) == {"stable"}
    assert report.loc[report["feature"] == "stable_cat", "kind"].iloc[0] == "categorical"


def test_feature_report_rejects_unknown_columns():
    df = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(KeyError):
        feature_psi_report(df, df, columns=["a", "nonexistent"])


def test_score_psi_reports_distribution_summary():
    rng = np.random.default_rng(8)
    reference = rng.beta(1.5, 17, 10_000)
    current = rng.beta(3.0, 17, 10_000)          # riskier applicant mix
    result = score_psi(reference, current)
    assert result["score_psi"] > 0.10
    assert result["current_mean"] > result["reference_mean"]
    assert result["status"] in {"warning", "critical"}
    assert len(result["detail"]) > 0
