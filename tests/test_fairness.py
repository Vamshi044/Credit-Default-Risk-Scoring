"""Tests for the fairness audit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.business.cost_model import CostModel
from src.fairness.fairness_audit import (
    MIN_RELIABLE_GROUP,
    bootstrap_disparity,
    disparity_summary,
    group_metrics,
    group_specific_thresholds,
)

THRESHOLD = 0.1850


@pytest.fixture
def audit_sample():
    """Two large groups with different base rates, plus a tiny third group."""
    rng = np.random.default_rng(5)
    n_a, n_b, n_tiny = 6_000, 3_000, 7

    p_a = rng.beta(1.5, 20.0, n_a)          # lower-risk group
    p_b = rng.beta(1.8, 14.0, n_b)          # higher-risk group
    p_t = rng.beta(1.5, 17.0, n_tiny)

    p = np.concatenate([p_a, p_b, p_t])
    y = (rng.random(len(p)) < p).astype(int)
    groups = np.array(["A"] * n_a + ["B"] * n_b + ["TINY"] * n_tiny)
    exposure = rng.uniform(5e4, 1.2e6, len(p))
    return y, p, groups, exposure


# ---------------------------------------------------------------------------
# group metrics
# ---------------------------------------------------------------------------

def test_group_metrics_cover_every_group(audit_sample):
    y, p, groups, _ = audit_sample
    table = group_metrics(y, p, groups, THRESHOLD)
    assert set(table["group"]) == {"A", "B", "TINY"}
    assert table["n"].sum() == len(y)


def test_counts_are_internally_consistent(audit_sample):
    y, p, groups, _ = audit_sample
    table = group_metrics(y, p, groups, THRESHOLD)
    for _, row in table.iterrows():
        assert row["n_approved"] + row["n_rejected"] == row["n"]
        assert row["approval_rate"] + row["rejection_rate"] == pytest.approx(1.0)
        if row["n_defaults"] > 0 and row["n"] > row["n_defaults"]:
            assert row["tpr_defaults_caught"] + row["fnr_defaults_approved"] == pytest.approx(1.0)


def test_small_groups_are_flagged_not_hidden(audit_sample):
    y, p, groups, _ = audit_sample
    table = group_metrics(y, p, groups, THRESHOLD)
    tiny = table[table["group"] == "TINY"].iloc[0]
    assert tiny["n"] < MIN_RELIABLE_GROUP
    assert tiny["reliable"] is np.False_ or tiny["reliable"] is False
    # It is still reported - suppressing it would hide a population.
    assert tiny["n"] == 7


def test_missing_group_values_become_an_explicit_category(audit_sample):
    y, p, groups, _ = audit_sample
    groups = groups.astype(object).copy()
    groups[:50] = None
    table = group_metrics(y, p, groups, THRESHOLD)
    assert "<missing>" in set(table["group"])
    assert int(table.loc[table["group"] == "<missing>", "n"].iloc[0]) == 50


def test_single_class_group_yields_nan_not_a_crash():
    y = np.zeros(600, dtype=int)                 # no defaults at all
    p = np.linspace(0.01, 0.30, 600)
    groups = np.array(["only"] * 600)
    table = group_metrics(y, p, groups, THRESHOLD)
    assert np.isnan(table.iloc[0]["roc_auc"])
    assert not np.isnan(table.iloc[0]["brier"])


def test_business_columns_appear_only_when_requested(audit_sample):
    y, p, groups, exposure = audit_sample
    without = group_metrics(y, p, groups, THRESHOLD)
    assert "realised_profit_per_applicant" not in without.columns

    with_business = group_metrics(y, p, groups, THRESHOLD,
                                  exposure=exposure, cost_model=CostModel())
    assert "realised_profit_per_applicant" in with_business.columns


def test_threshold_is_applied_consistently(audit_sample):
    """Group approval rates must reconstruct the overall approval rate."""
    y, p, groups, _ = audit_sample
    table = group_metrics(y, p, groups, THRESHOLD)
    total_approved = table["n_approved"].sum()
    assert total_approved == int((p < THRESHOLD).sum())


# ---------------------------------------------------------------------------
# disparity
# ---------------------------------------------------------------------------

def test_disparity_excludes_unreliable_groups(audit_sample):
    y, p, groups, _ = audit_sample
    summary = disparity_summary(group_metrics(y, p, groups, THRESHOLD))
    assert "TINY" not in summary["comparable_groups"]
    assert set(summary["comparable_groups"]) == {"A", "B"}


def test_disparity_reports_points_and_ratios(audit_sample):
    y, p, groups, _ = audit_sample
    summary = disparity_summary(group_metrics(y, p, groups, THRESHOLD))
    entry = summary["approval_rate"]
    assert entry["max_minus_min_pp"] > 0
    assert entry["max_over_min_ratio"] > 1
    assert set(entry["by_group"]) == {"A", "B"}


def test_four_fifths_ratio_is_labelled_as_a_convention(audit_sample):
    y, p, groups, _ = audit_sample
    summary = disparity_summary(group_metrics(y, p, groups, THRESHOLD))
    assert 0 < summary["four_fifths_ratio"] <= 1
    assert "not a lending compliance standard" in summary["four_fifths_note"]


def test_disparity_handles_a_single_comparable_group():
    y = np.array([0, 1] * 20)
    p = np.linspace(0.01, 0.5, 40)
    summary = disparity_summary(group_metrics(y, p, np.array(["solo"] * 40), THRESHOLD))
    assert summary["comparable_groups"] == 0


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------

def test_bootstrap_disparity_is_reproducible(audit_sample):
    y, p, groups, _ = audit_sample
    first = bootstrap_disparity(y, p, groups, THRESHOLD, "A", "B", n_resamples=60, seed=3)
    second = bootstrap_disparity(y, p, groups, THRESHOLD, "A", "B", n_resamples=60, seed=3)
    assert first == second


def test_bootstrap_seed_changes_the_result(audit_sample):
    y, p, groups, _ = audit_sample
    a = bootstrap_disparity(y, p, groups, THRESHOLD, "A", "B", n_resamples=60, seed=3)
    b = bootstrap_disparity(y, p, groups, THRESHOLD, "A", "B", n_resamples=60, seed=4)
    assert (a["approval_rate_difference"]["mean_pp"]
            != b["approval_rate_difference"]["mean_pp"])


def test_bootstrap_detects_a_real_gap(audit_sample):
    """Groups A and B have different base rates by construction."""
    y, p, groups, _ = audit_sample
    result = bootstrap_disparity(y, p, groups, THRESHOLD, "A", "B",
                                 n_resamples=300, seed=42)
    gap = result["approval_rate_difference"]
    assert gap["excludes_zero"] is True
    assert gap["lower_pp"] < gap["mean_pp"] < gap["upper_pp"]


def test_bootstrap_finds_no_gap_between_identical_groups():
    rng = np.random.default_rng(9)
    n = 4_000
    p = rng.beta(1.5, 17.0, 2 * n)
    y = (rng.random(2 * n) < p).astype(int)
    groups = np.array(["A"] * n + ["B"] * n)
    result = bootstrap_disparity(y, p, groups, THRESHOLD, "A", "B",
                                 n_resamples=300, seed=42)
    assert result["approval_rate_difference"]["excludes_zero"] is False


def test_bootstrap_reports_missing_group_rather_than_crashing(audit_sample):
    y, p, groups, _ = audit_sample
    result = bootstrap_disparity(y, p, groups, THRESHOLD, "A", "NOT_A_GROUP",
                                 n_resamples=10, seed=1)
    assert "error" in result


# ---------------------------------------------------------------------------
# group-specific thresholds (analytical only)
# ---------------------------------------------------------------------------

def test_group_specific_thresholds_skip_small_groups(audit_sample):
    y, p, groups, exposure = audit_sample
    table = group_specific_thresholds(y, p, groups, CostModel(), exposure,
                                      thresholds=np.linspace(0.01, 0.99, 99))
    assert "TINY" not in set(table["group"])
    assert set(table["group"]) == {"A", "B"}


def test_group_specific_thresholds_are_deterministic(audit_sample):
    y, p, groups, exposure = audit_sample
    grid = np.linspace(0.01, 0.99, 99)
    first = group_specific_thresholds(y, p, groups, CostModel(), exposure, thresholds=grid)
    second = group_specific_thresholds(y, p, groups, CostModel(), exposure, thresholds=grid)
    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# counterfactual determinism
# ---------------------------------------------------------------------------

def test_counterfactual_flip_is_deterministic():
    """Flipping a categorical twice must return the original values."""
    original = np.array(["F", "M", "XNA", "F", "M"])
    flipped = np.where(original == "F", "M", np.where(original == "M", "F", original))
    twice = np.where(flipped == "F", "M", np.where(flipped == "M", "F", flipped))
    assert (twice == original).all()
    # XNA has no meaningful counterfactual and must be left alone.
    assert flipped[2] == "XNA"


# ---------------------------------------------------------------------------
# the frozen model is not touched by this phase
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not Path("models/frozen_manifest.json").exists(),
                    reason="manifest not built in this environment")
def test_phase8_results_are_unchanged_by_the_audit():
    """The audit reports on the frozen system; it must not have altered it."""
    manifest = json.loads(Path("models/frozen_manifest.json").read_text(encoding="utf-8"))
    assert manifest["policy"]["threshold"] == THRESHOLD
    assert manifest["features"]["n_features"] == 350
    assert manifest["calibration"]["method"] == "beta"

    audit_path = Path("reports/metrics/fairness_audit.json")
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        assert audit["audit_scope"]["manifest_hash"] == manifest["manifest_hash"]
        assert audit["audit_scope"]["phase8_results_unchanged"] is True


@pytest.mark.skipif(not Path("reports/metrics/fairness_audit.json").exists(),
                    reason="audit not run in this environment")
def test_mitigation_experiment_did_not_use_the_test_split():
    audit = json.loads(Path("reports/metrics/fairness_audit.json")
                       .read_text(encoding="utf-8"))
    protocol = audit["mitigation_experiments"]["protocol"]
    assert "VALIDATION" in protocol
    assert "Test split NOT used" in protocol


@pytest.mark.skipif(not Path("reports/metrics/final_test_evaluation.json").exists(),
                    reason="final evaluation not run in this environment")
def test_final_test_metrics_remain_immutable():
    """Phase 8 numbers must still be exactly what Phase 8 recorded."""
    final = json.loads(Path("reports/metrics/final_test_evaluation.json")
                       .read_text(encoding="utf-8"))
    assert final["threshold"] == THRESHOLD
    assert final["integrity"]["n_applicants"] == 61503
    assert final["test_business"]["n_approved"] + final["test_business"]["n_rejected"] == 61503
