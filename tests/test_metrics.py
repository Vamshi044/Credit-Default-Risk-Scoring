"""Tests for discrimination and calibration metrics.

Each assertion pins a value that is known analytically - perfect separation
gives KS 1, a perfectly calibrated model gives slope 1 - rather than freezing
whatever the code happened to output.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluation.calibration_metrics import (
    brier_decomposition,
    calibration_slope_intercept,
    evaluate_calibration,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_bins,
)
from src.evaluation.classification_metrics import (
    comparison_table,
    confusion_at_threshold,
    evaluate_predictions,
    gini_coefficient,
    ks_statistic,
    lift_at_k,
    rates_at_threshold,
)


@pytest.fixture
def separable():
    """Perfectly separable: every positive scores above every negative."""
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0.01, 0.40, 50), np.linspace(0.60, 0.99, 50)])
    return y, p


@pytest.fixture
def imbalanced():
    rng = np.random.default_rng(3)
    n = 8000
    p_true = rng.beta(1.5, 17.0, n)          # ~8% mean, like the real target
    y = (rng.random(n) < p_true).astype(int)
    return y, p_true


# ---------------------------------------------------------------------------
# discrimination
# ---------------------------------------------------------------------------

def test_ks_is_one_under_perfect_separation(separable):
    y, p = separable
    assert ks_statistic(y, p) == pytest.approx(1.0)


def test_ks_is_near_zero_for_random_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20_000)
    p = rng.random(20_000)
    assert ks_statistic(y, p) < 0.05


def test_gini_is_twice_auc_minus_one(imbalanced):
    y, p = imbalanced
    assert gini_coefficient(y, p) == pytest.approx(2 * roc_auc_score(y, p) - 1)


def test_gini_is_one_under_perfect_separation(separable):
    y, p = separable
    assert gini_coefficient(y, p) == pytest.approx(1.0)


def test_lift_exceeds_one_for_an_informative_score(imbalanced):
    y, p = imbalanced
    assert lift_at_k(y, p, 0.10) > 2.0
    # Lift must decay as the selected fraction widens toward the whole book.
    assert lift_at_k(y, p, 0.05) >= lift_at_k(y, p, 0.20)
    assert lift_at_k(y, p, 1.0) == pytest.approx(1.0)


def test_lift_rejects_invalid_k(imbalanced):
    y, p = imbalanced
    with pytest.raises(ValueError):
        lift_at_k(y, p, 0.0)
    with pytest.raises(ValueError):
        lift_at_k(y, p, 1.5)


def test_single_class_input_returns_nan_not_a_crash():
    y = np.zeros(100, dtype=int)
    p = np.linspace(0.01, 0.99, 100)
    result = evaluate_predictions(y, p)
    assert np.isnan(result["roc_auc"])
    assert np.isnan(result["ks"])
    assert not np.isnan(result["brier"])


def test_input_validation():
    with pytest.raises(ValueError):
        evaluate_predictions([0, 1], [0.5])                 # length mismatch
    with pytest.raises(ValueError):
        evaluate_predictions([0, 2], [0.5, 0.5])            # non-binary target
    with pytest.raises(ValueError):
        evaluate_predictions([0, 1], [0.5, 1.7])            # probability out of range
    with pytest.raises(ValueError):
        evaluate_predictions([], [])                        # empty


# ---------------------------------------------------------------------------
# threshold-dependent rates, in lending terms
# ---------------------------------------------------------------------------

def test_confusion_counts_sum_to_n(imbalanced):
    y, p = imbalanced
    cm = confusion_at_threshold(y, p, 0.1)
    assert sum(cm.values()) == len(y)


def test_rates_use_the_lending_convention():
    """Positive prediction = predicted default = REJECT."""
    y = np.array([0, 0, 1, 1])
    p = np.array([0.10, 0.80, 0.20, 0.90])
    r = rates_at_threshold(y, p, 0.5)
    # Rejected: index 1 (good, false positive) and 3 (bad, true positive).
    assert r["fp"] == 1 and r["tp"] == 1
    # Approved: index 0 (good, true negative) and 2 (bad, false negative).
    assert r["tn"] == 1 and r["fn"] == 1
    assert r["approval_rate"] == pytest.approx(0.5)
    assert r["bad_rate_approved"] == pytest.approx(0.5)
    assert r["recall_defaults_caught"] == pytest.approx(0.5)


def test_approving_everyone_gives_population_bad_rate(imbalanced):
    y, p = imbalanced
    r = rates_at_threshold(y, p, 1.0 + 1e-9)
    assert r["approval_rate"] == pytest.approx(1.0)
    assert r["bad_rate_approved"] == pytest.approx(y.mean())


def test_comparison_table_renders_markdown(imbalanced):
    y, p = imbalanced
    table = comparison_table([evaluate_predictions(y, p, label="a"),
                              evaluate_predictions(y, p, label="b")])
    assert table.count("\n") == 4          # header, separator, two rows
    assert "| a |" in table and "| b |" in table


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

def test_perfectly_calibrated_model_has_slope_one():
    """When labels are drawn from the predicted probabilities, the model is
    calibrated by construction, so (slope, intercept) must be (1, 0).

    The tolerances are set from the estimator's measured sampling
    distribution rather than guessed. Repeating this construction over 25
    seeds gives, for the intercept, sd 0.118 at n=8,000 but sd 0.043 at
    n=100,000; the slope behaves likewise (sd 0.053 -> 0.020). At 8% prevalence
    only ~8% of rows carry information about the intercept, so a small sample
    produces deviations of 0.2+ from pure noise. This test therefore uses a
    large sample and tolerances of roughly 3 standard deviations - tight
    enough to catch a real bias, loose enough not to flake.
    """
    rng = np.random.default_rng(3)
    n = 100_000
    p = rng.beta(1.5, 17.0, n)
    y = (rng.random(n) < p).astype(int)

    slope, intercept = calibration_slope_intercept(y, p)
    assert slope == pytest.approx(1.0, abs=0.06)
    assert intercept == pytest.approx(0.0, abs=0.13)


def test_systematically_inflated_probabilities_are_detected(imbalanced):
    """Tripling every probability must be visible as a level shift."""
    y, p = imbalanced
    inflated = np.clip(p * 3.0, 1e-6, 1 - 1e-6)
    slope, intercept = calibration_slope_intercept(y, inflated)
    assert intercept < -0.5
    assert expected_calibration_error(y, inflated) > expected_calibration_error(y, p)
    metrics = evaluate_calibration(y, inflated)
    assert metrics["predicted_over_observed"] > 2.0


def test_ece_is_small_for_a_calibrated_model(imbalanced):
    y, p = imbalanced
    assert expected_calibration_error(y, p, n_bins=20) < 0.02


def test_mce_is_at_least_ece(imbalanced):
    y, p = imbalanced
    assert maximum_calibration_error(y, p) >= expected_calibration_error(y, p)


def test_reliability_bins_partition_the_sample(imbalanced):
    y, p = imbalanced
    bins = reliability_bins(y, p, n_bins=10)
    assert bins["counts"].sum() == len(y)
    assert len(bins["mean_predicted"]) == len(bins["counts"])


def test_reliability_bins_handle_constant_predictions():
    y = np.array([0, 1, 0, 0])
    p = np.full(4, 0.25)
    bins = reliability_bins(y, p, n_bins=10)
    assert bins["counts"].sum() == 4


def test_brier_decomposition_reconstructs_the_score(imbalanced):
    y, p = imbalanced
    from sklearn.metrics import brier_score_loss

    decomp = brier_decomposition(y, p, n_bins=50)
    # Murphy's identity holds up to the discretisation error of the binning.
    assert decomp["brier_reconstructed"] == pytest.approx(brier_score_loss(y, p), abs=5e-4)
    assert decomp["uncertainty"] == pytest.approx(y.mean() * (1 - y.mean()))


def test_uniform_binning_is_available(imbalanced):
    y, p = imbalanced
    assert expected_calibration_error(y, p, strategy="uniform") >= 0.0
    with pytest.raises(ValueError):
        reliability_bins(y, p, strategy="logarithmic")
