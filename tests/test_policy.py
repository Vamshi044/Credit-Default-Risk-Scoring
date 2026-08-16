"""Tests for decision policies, bootstrap uncertainty and bad-rate ceilings."""

from __future__ import annotations

import numpy as np
import pytest

from src.business.cost_model import CostModel, decide_breakeven, decide_global
from src.business.policy import (
    applicant_threshold_profile,
    approval_at_ceilings,
    bootstrap_policy,
    build_policies,
    policy_report,
    youden_threshold,
)
from src.utils.config import load_config


@pytest.fixture
def cm() -> CostModel:
    return CostModel(margin_rate=0.12, ead_fraction=0.75, recovery_rate=0.30,
                     origination_cost=1500.0, rejection_cost=200.0)


@pytest.fixture
def portfolio():
    rng = np.random.default_rng(11)
    n = 6_000
    p_true = rng.beta(1.5, 17.0, n)
    y = (rng.random(n) < p_true).astype(int)
    p = np.clip(p_true + rng.normal(0, 0.01, n), 1e-4, 0.999)
    exposure = rng.uniform(5e4, 1.5e6, n)
    return y, p, exposure


# ---------------------------------------------------------------------------
# economics configuration
# ---------------------------------------------------------------------------

def test_economics_file_supplies_every_required_assumption():
    """configs/economics.yaml must be merged and complete."""
    cfg = load_config()
    for key in ("margin_rate", "ead_fraction", "recovery_rate",
                "origination_cost", "rejection_cost", "exposure_column",
                "bad_rate_ceilings", "bootstrap", "sensitivity"):
        assert cfg.get(f"business.{key}") is not None, key
    model = CostModel.from_config(cfg)
    assert 0 < model.margin_rate < 1
    assert 0 <= model.lgd <= 1


def test_bootstrap_settings_are_reproducible_from_config():
    cfg = load_config()
    assert isinstance(cfg["business.bootstrap.seed"], int)
    assert cfg["business.bootstrap.n_resamples"] >= 100


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------

def test_youden_threshold_lies_in_range(portfolio):
    y, p, _ = portfolio
    t = youden_threshold(y, p)
    assert 0.0 <= t <= 1.0


def test_youden_is_far_below_half_at_low_prevalence(portfolio):
    """Youden ignores cost asymmetry but still adapts to prevalence."""
    y, p, _ = portfolio
    assert youden_threshold(y, p) < 0.5


def test_build_policies_returns_all_six(portfolio, cm):
    y, p, exposure = portfolio
    policies = build_policies(y, p, exposure, cm, 0.18)
    assert set(policies) == {
        "approve everyone", "reject everyone", "threshold 0.5",
        "Youden J", "global economic threshold", "applicant-specific break-even",
    }
    assert policies["approve everyone"].all()
    assert not policies["reject everyone"].any()


def test_policy_report_accounting_is_consistent(portfolio, cm):
    y, p, exposure = portfolio
    approved = decide_global(p, 0.18)
    report = policy_report(approved, y, p, exposure, cm, label="t=0.18")

    assert report["n_approved"] + report["n_rejected"] == report["n_applications"]
    assert report["approval_rate"] + report["rejection_rate"] == pytest.approx(1.0)
    assert report["realised_profit_per_1000"] == pytest.approx(
        1000 * report["realised_profit"] / report["n_applications"])
    assert report["n_approved_defaults"] + report["n_rejected_defaults"] == int(y.sum())


def test_expected_loss_avoided_is_zero_when_approving_everyone(portfolio, cm):
    y, p, exposure = portfolio
    report = policy_report(np.ones(len(y), dtype=bool), y, p, exposure, cm, label="all")
    assert report["expected_loss_avoided"] == pytest.approx(0.0, abs=1e-6)


def test_expected_loss_avoided_is_total_when_rejecting_everyone(portfolio, cm):
    y, p, exposure = portfolio
    report = policy_report(np.zeros(len(y), dtype=bool), y, p, exposure, cm, label="none")
    total = float(np.sum(p * cm.loss_if_default(exposure)))
    assert report["expected_loss_avoided"] == pytest.approx(total)
    assert report["expected_loss_taken"] == pytest.approx(0.0)


def test_stricter_threshold_avoids_more_expected_loss(portfolio, cm):
    y, p, exposure = portfolio
    loose = policy_report(decide_global(p, 0.30), y, p, exposure, cm, label="loose")
    strict = policy_report(decide_global(p, 0.10), y, p, exposure, cm, label="strict")
    assert strict["expected_loss_avoided"] > loose["expected_loss_avoided"]
    assert strict["approval_rate"] < loose["approval_rate"]


# ---------------------------------------------------------------------------
# applicant-specific thresholds
# ---------------------------------------------------------------------------

def test_threshold_profile_spread_shrinks_as_fixed_costs_shrink(portfolio):
    """The measured 7.3% spread on real data comes entirely from fixed costs.

    With them removed the applicant-specific threshold collapses to a constant,
    which is why the two policies performed identically.
    """
    _, _, exposure = portfolio
    with_costs = CostModel(origination_cost=1500.0, rejection_cost=200.0)
    without_costs = CostModel(origination_cost=0.0, rejection_cost=0.0)

    spread_with = applicant_threshold_profile(exposure, with_costs)["relative_spread"]
    spread_without = applicant_threshold_profile(exposure, without_costs)["relative_spread"]
    assert spread_without == pytest.approx(0.0, abs=1e-9)
    assert spread_with > spread_without


def test_large_fixed_costs_make_thresholds_genuinely_applicant_specific(portfolio):
    _, _, exposure = portfolio
    heavy = CostModel(origination_cost=40_000.0, rejection_cost=200.0)
    profile = applicant_threshold_profile(exposure, heavy)
    assert profile["relative_spread"] > 0.5


def test_threshold_profile_percentiles_are_ordered(portfolio, cm):
    _, _, exposure = portfolio
    profile = applicant_threshold_profile(exposure, cm)
    assert (profile["min"] <= profile["p05"] <= profile["p25"] <= profile["median"]
            <= profile["p75"] <= profile["p95"] <= profile["max"])


def test_breakeven_and_global_agree_when_thresholds_are_constant(portfolio):
    """With no fixed costs the applicant policy IS a global threshold."""
    _, p, exposure = portfolio
    free = CostModel(origination_cost=0.0, rejection_cost=0.0)
    constant = float(free.breakeven_probability(exposure[0]))
    assert (decide_breakeven(p, exposure, free) == decide_global(p, constant)).all()


# ---------------------------------------------------------------------------
# bad-rate ceilings
# ---------------------------------------------------------------------------

def test_ceilings_are_respected_and_monotone(portfolio, cm):
    y, p, exposure = portfolio
    rows = approval_at_ceilings(y, p, exposure, cm, [0.02, 0.04, 0.06],
                                thresholds=np.linspace(0.01, 0.99, 99))
    feasible = [r for r in rows if r["feasible"]]
    for row in feasible:
        assert row["bad_rate_approved"] <= row["max_bad_rate"] + 1e-9
    # A looser ceiling can never permit a lower approval rate.
    rates = [r["approval_rate"] for r in feasible]
    assert rates == sorted(rates)


def test_impossible_ceiling_is_reported_not_silently_dropped(portfolio, cm):
    y, p, exposure = portfolio
    rows = approval_at_ceilings(y, p, exposure, cm, [0.0],
                                thresholds=np.linspace(0.01, 0.99, 99))
    assert rows[0]["feasible"] is False
    assert "tightest_achievable_bad_rate" in rows[0]


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------

def test_bootstrap_is_reproducible(portfolio, cm):
    y, p, exposure = portfolio

    def policy(pb, _eb, _yb):
        return decide_global(pb, 0.18)

    first = bootstrap_policy(policy, y, p, exposure, cm, n_resamples=50, seed=7)
    second = bootstrap_policy(policy, y, p, exposure, cm, n_resamples=50, seed=7)
    assert first["realised_profit_per_1000"] == second["realised_profit_per_1000"]

    different = bootstrap_policy(policy, y, p, exposure, cm, n_resamples=50, seed=8)
    assert (different["realised_profit_per_1000"]["mean"]
            != first["realised_profit_per_1000"]["mean"])


def test_bootstrap_interval_brackets_the_point_estimate(portfolio, cm):
    y, p, exposure = portfolio

    def policy(pb, _eb, _yb):
        return decide_global(pb, 0.18)

    point = policy_report(decide_global(p, 0.18), y, p, exposure, cm,
                          label="point")["realised_profit_per_1000"]
    boot = bootstrap_policy(policy, y, p, exposure, cm, n_resamples=300, seed=42)
    ci = boot["realised_profit_per_1000"]
    assert ci["lower"] <= point <= ci["upper"]
    assert ci["lower"] < ci["upper"]


def test_bootstrap_reports_all_requested_metrics(portfolio, cm):
    y, p, exposure = portfolio

    def policy(pb, _eb, _yb):
        return decide_global(pb, 0.18)

    boot = bootstrap_policy(policy, y, p, exposure, cm, n_resamples=40, seed=1)
    for metric in ("realised_profit_per_1000", "approval_rate",
                   "bad_rate_approved", "expected_loss_taken"):
        assert set(boot[metric]) == {"mean", "std", "lower", "upper"}


def test_approve_everyone_bootstrap_has_no_approval_rate_variance(portfolio, cm):
    y, p, exposure = portfolio

    def policy(pb, _eb, _yb):
        return np.ones(len(pb), dtype=bool)

    boot = bootstrap_policy(policy, y, p, exposure, cm, n_resamples=40, seed=1)
    assert boot["approval_rate"]["std"] == pytest.approx(0.0, abs=1e-12)
