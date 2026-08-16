"""Tests for the economic model and threshold selection.

These assert against hand-derived values rather than snapshots. If the
break-even formula is wrong, the entire decision engine is wrong in a way no
metric would reveal, so it is checked arithmetically and then checked again
by brute force.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.business.cost_model import CostModel, decide_breakeven, decide_global
from src.business.profit_curve import (
    approval_at_bad_rate_ceiling,
    profit_curve,
    sensitivity_analysis,
)
from src.business.threshold_optimizer import (
    apply_threshold,
    compare_policies,
    optimise_threshold,
)


@pytest.fixture
def cm() -> CostModel:
    return CostModel(
        margin_rate=0.12,
        ead_fraction=0.75,
        recovery_rate=0.30,
        origination_cost=1500.0,
        rejection_cost=200.0,
    )


# ---------------------------------------------------------------------------
# cost model arithmetic
# ---------------------------------------------------------------------------

def test_lgd_is_complement_of_recovery(cm):
    assert cm.lgd == pytest.approx(0.70)


def test_profit_if_repaid_hand_computed(cm):
    # 100_000 * 0.12 - 1_500 = 10_500
    assert cm.profit_if_repaid(100_000.0) == pytest.approx(10_500.0)


def test_loss_if_default_hand_computed(cm):
    # 100_000 * 0.75 * 0.70 + 1_500 = 54_000
    assert cm.loss_if_default(100_000.0) == pytest.approx(54_000.0)


def test_breakeven_probability_hand_computed(cm):
    # numerator   = 100_000*0.12 - 1_500 + 200 = 10_700
    # denominator = 100_000*0.12 + 100_000*0.75*0.70 = 64_500
    assert cm.breakeven_probability(100_000.0) == pytest.approx(10_700 / 64_500, rel=1e-9)


def test_breakeven_is_the_indifference_point(cm):
    """At p*, approving and rejecting must have equal expected value."""
    exposure = 250_000.0
    p_star = float(cm.breakeven_probability(exposure))
    ev_approve = float(cm.expected_profit_of_approving(p_star, exposure))
    ev_reject = -float(cm.cost_of_rejection(exposure))
    assert ev_approve == pytest.approx(ev_reject, abs=1e-6)


def test_breakeven_separates_profitable_from_unprofitable(cm):
    exposure = 250_000.0
    p_star = float(cm.breakeven_probability(exposure))
    ev_reject = -cm.rejection_cost
    assert float(cm.expected_profit_of_approving(p_star - 0.01, exposure)) > ev_reject
    assert float(cm.expected_profit_of_approving(p_star + 0.01, exposure)) < ev_reject


def test_breakeven_varies_with_exposure(cm):
    """The optimal cutoff is loan-size dependent whenever fixed costs are
    non-zero. This is the justification for comparing two policies at all."""
    small = float(cm.breakeven_probability(20_000.0))
    large = float(cm.breakeven_probability(1_000_000.0))
    assert small != pytest.approx(large, rel=1e-3)
    # Fixed costs weigh more heavily on small loans, so they need a stricter cutoff.
    assert small < large


def test_breakeven_collapses_to_constant_without_fixed_costs():
    free = CostModel(margin_rate=0.12, ead_fraction=0.75, recovery_rate=0.30,
                     origination_cost=0.0, rejection_cost=0.0)
    values = free.breakeven_probability(np.array([1e3, 1e5, 1e7]))
    assert np.allclose(values, values[0])
    # 0.12 / (0.12 + 0.525)
    assert values[0] == pytest.approx(0.12 / (0.12 + 0.75 * 0.70))


def test_breakeven_clipped_to_unit_interval():
    ruinous = CostModel(margin_rate=0.001, ead_fraction=1.0, recovery_rate=0.0,
                        origination_cost=50_000.0, rejection_cost=0.0)
    assert float(ruinous.breakeven_probability(1_000.0)) == 0.0


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        CostModel(recovery_rate=1.5)
    with pytest.raises(ValueError):
        CostModel(ead_fraction=-0.1)
    with pytest.raises(ValueError):
        CostModel(margin_rate=-0.01)
    with pytest.raises(ValueError):
        CostModel(origination_cost=-1.0)


# ---------------------------------------------------------------------------
# realised outcomes
# ---------------------------------------------------------------------------

def test_realised_outcome_covers_all_four_cases(cm):
    exposure = np.array([100_000.0] * 4)
    approved = np.array([True, True, False, False])
    y_true = np.array([0, 1, 0, 1])
    out = cm.realised_outcome(approved, y_true, exposure)
    assert out[0] == pytest.approx(10_500.0)    # approved, repaid
    assert out[1] == pytest.approx(-54_000.0)   # approved, defaulted
    assert out[2] == pytest.approx(-200.0)      # rejected, would have repaid
    assert out[3] == pytest.approx(-200.0)      # rejected, would have defaulted


def test_reject_everyone_costs_only_underwriting(cm):
    n = 50
    summary = cm.portfolio_summary(
        np.zeros(n, dtype=bool), np.random.default_rng(0).integers(0, 2, n), np.full(n, 1e5)
    )
    assert summary["approval_rate"] == 0.0
    assert summary["total_profit"] == pytest.approx(-n * cm.rejection_cost)
    assert np.isnan(summary["bad_rate_approved"])


def test_approve_everyone_bad_rate_equals_population_rate(cm):
    y = np.array([0, 0, 0, 1, 0, 1, 0, 0, 0, 0])
    summary = cm.portfolio_summary(np.ones(len(y), dtype=bool), y, np.full(len(y), 1e5))
    assert summary["approval_rate"] == 1.0
    assert summary["bad_rate_approved"] == pytest.approx(y.mean())
    assert summary["expected_loss_avoided"] == 0.0


def test_portfolio_profit_equals_sum_of_outcomes(cm):
    rng = np.random.default_rng(7)
    n = 500
    y = (rng.random(n) < 0.08).astype(int)
    exposure = rng.uniform(5e4, 1e6, n)
    approved = rng.random(n) < 0.7
    summary = cm.portfolio_summary(approved, y, exposure)
    assert summary["total_profit"] == pytest.approx(
        cm.realised_outcome(approved, y, exposure).sum(), rel=1e-9
    )


# ---------------------------------------------------------------------------
# decision policies
# ---------------------------------------------------------------------------

def test_decide_global_boundary_is_strict():
    """p exactly at the threshold is rejected, matching `p < t` in the docs."""
    assert decide_global([0.099, 0.100, 0.101], 0.100).tolist() == [True, False, False]


def test_decide_breakeven_matches_manual_comparison(cm):
    p = np.array([0.05, 0.20, 0.50])
    exposure = np.array([100_000.0, 100_000.0, 100_000.0])
    expected = p < float(cm.breakeven_probability(100_000.0))
    assert decide_breakeven(p, exposure, cm).tolist() == expected.tolist()


def test_breakeven_policy_maximises_expected_profit(cm):
    """The per-applicant rule dominates every global threshold *in expectation*.

    Brute-forced over a fine grid, so this checks the theory rather than
    restating it.
    """
    rng = np.random.default_rng(11)
    n = 4000
    exposure = rng.uniform(2e4, 1.5e6, n)
    p = rng.beta(1.2, 12.0, n)

    breakeven_ev = cm.expected_portfolio_profit(decide_breakeven(p, exposure, cm), p, exposure)
    best_global_ev = max(
        cm.expected_portfolio_profit(decide_global(p, t), p, exposure)
        for t in np.linspace(0.001, 0.999, 400)
    )
    assert breakeven_ev >= best_global_ev


def test_breakeven_optimality_is_expectational_not_per_sample(cm):
    """Realised profit on one draw of the labels need not favour the optimal
    policy, even though expected profit always does.

    This is not a defect in the policy; it is sampling noise, amplified here
    by a heavy-tailed exposure distribution where a handful of very large
    loans dominate the total. It is the reason the report presents realised
    test-set profit alongside a statement of its variability rather than as a
    precise figure.
    """
    rng = np.random.default_rng(11)
    n = 4000
    exposure = rng.uniform(2e4, 1.5e6, n)
    p = rng.beta(1.2, 12.0, n)
    y = (rng.random(n) < p).astype(int)

    breakeven_realised = cm.portfolio_summary(
        decide_breakeven(p, exposure, cm), y, exposure
    )["total_profit"]
    best_global_realised = max(
        cm.portfolio_summary(decide_global(p, t), y, exposure)["total_profit"]
        for t in np.linspace(0.001, 0.999, 400)
    )
    # The gap exists but is small relative to the portfolio: a few percent.
    assert best_global_realised >= breakeven_realised
    assert abs(best_global_realised - breakeven_realised) / abs(best_global_realised) < 0.05


def test_expected_profit_of_approving_matches_manual_expectation(cm):
    p, exposure = 0.10, 100_000.0
    manual = 0.9 * 10_500.0 - 0.1 * 54_000.0
    assert float(cm.expected_profit_of_approving(p, exposure)) == pytest.approx(manual)


def test_expected_portfolio_profit_sums_the_two_branches(cm):
    p = np.array([0.02, 0.90])
    exposure = np.array([100_000.0, 100_000.0])
    approved = np.array([True, False])
    expected = float(cm.expected_profit_of_approving(0.02, 100_000.0)) - cm.rejection_cost
    assert cm.expected_portfolio_profit(approved, p, exposure) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# profit curve
# ---------------------------------------------------------------------------

@pytest.fixture
def sample():
    """Synthetic portfolio where the score genuinely predicts default."""
    rng = np.random.default_rng(42)
    n = 5000
    p = rng.beta(1.5, 15.0, n)
    y = (rng.random(n) < p).astype(int)
    # A noisy but informative score.
    score = np.clip(p + rng.normal(0, 0.02, n), 1e-4, 0.999)
    exposure = rng.uniform(5e4, 1.2e6, n)
    return y, score, exposure


def test_profit_curve_shape_and_monotonicity(cm, sample):
    y, score, exposure = sample
    thresholds = np.linspace(0.01, 0.99, 60)
    curve = profit_curve(y, score, exposure, cm, thresholds=thresholds)

    assert len(curve) == len(thresholds)
    # Raising the cutoff can only approve more people.
    assert curve["approval_rate"].is_monotonic_increasing
    assert curve["approval_rate"].iloc[0] < curve["approval_rate"].iloc[-1]
    # And can only let more defaulters in.
    assert curve["n_approved_defaults"].is_monotonic_increasing


def test_profit_curve_has_an_interior_optimum(cm, sample):
    """Profit should peak strictly inside the range, not at an endpoint.

    If the optimum sat at a boundary, the threshold decision would be
    degenerate ("approve nobody" or "approve everybody") and the whole
    exercise would be pointless.
    """
    y, score, exposure = sample
    curve = profit_curve(y, score, exposure, cm)
    best_idx = int(curve["total_profit"].idxmax())
    assert 0 < best_idx < len(curve) - 1


def test_profit_curve_rejects_mismatched_lengths(cm):
    with pytest.raises(ValueError):
        profit_curve([0, 1], [0.1, 0.2, 0.3], [1e5, 1e5], cm)


def test_naive_half_threshold_is_not_optimal(cm, sample):
    """The project's central claim, asserted as a test.

    At 8% prevalence with asymmetric costs, 0.5 approves nearly everyone.
    """
    y, score, exposure = sample
    curve = profit_curve(y, score, exposure, cm)
    best = curve.loc[curve["total_profit"].idxmax()]
    at_half = cm.portfolio_summary(apply_threshold(score, 0.5), y, exposure)
    assert best["total_profit"] > at_half["total_profit"]


# ---------------------------------------------------------------------------
# threshold optimiser
# ---------------------------------------------------------------------------

def test_optimiser_finds_the_curve_maximum(cm, sample):
    y, score, exposure = sample
    decision, curve = optimise_threshold(y, score, exposure, cm, objective="max_profit")
    assert decision.total_profit == pytest.approx(curve["total_profit"].max())
    assert decision.fitted_on == "validation"
    assert decision.cost_model["lgd"] == pytest.approx(0.70)


def test_bad_rate_constraint_is_respected(cm, sample):
    y, score, exposure = sample
    ceiling = 0.03
    decision, _ = optimise_threshold(
        y, score, exposure, cm,
        objective="max_approval_at_bad_rate", max_bad_rate=ceiling,
    )
    assert decision.constraint is not None
    assert decision.bad_rate_approved <= ceiling + 1e-9


def test_infeasible_constraint_falls_back_with_a_warning(cm, sample):
    y, score, exposure = sample
    decision, _ = optimise_threshold(
        y, score, exposure, cm,
        objective="max_approval_at_bad_rate", max_bad_rate=1e-9,
    )
    assert "infeasible" in decision.objective
    assert decision.constraint is None


def test_bad_rate_ceiling_returns_none_when_unreachable(cm, sample):
    y, score, exposure = sample
    curve = profit_curve(y, score, exposure, cm)
    assert approval_at_bad_rate_ceiling(curve, 0.0) is None


def test_missing_max_bad_rate_raises(cm, sample):
    y, score, exposure = sample
    with pytest.raises(ValueError):
        optimise_threshold(y, score, exposure, cm, objective="max_approval_at_bad_rate")


def test_unknown_objective_raises(cm, sample):
    y, score, exposure = sample
    with pytest.raises(ValueError):
        optimise_threshold(y, score, exposure, cm, objective="maximise_vibes")


# ---------------------------------------------------------------------------
# policy comparison and sensitivity
# ---------------------------------------------------------------------------

def test_compare_policies_includes_the_bounds(cm, sample):
    y, score, exposure = sample
    table = compare_policies(y, score, exposure, cm, chosen_threshold=0.1)
    assert len(table) == 5
    approve_all = table.loc[table["policy"] == "approve everyone"].iloc[0]
    reject_all = table.loc[table["policy"] == "reject everyone"].iloc[0]
    assert approve_all["approval_rate"] == 1.0
    assert reject_all["approval_rate"] == 0.0
    assert reject_all["total_profit"] == pytest.approx(-len(y) * cm.rejection_cost)


def test_sensitivity_moves_the_threshold_with_recovery_rate(cm, sample):
    """A higher recovery rate makes defaults cheaper, so the lender can afford
    to approve riskier applicants. The optimal threshold must not decrease."""
    y, score, exposure = sample
    table = sensitivity_analysis(
        y, score, exposure, cm,
        parameter="recovery_rate", values=[0.0, 0.3, 0.6],
        thresholds=np.linspace(0.01, 0.99, 99),
    )
    assert len(table) == 3
    assert table["optimal_threshold"].is_monotonic_increasing
    assert table["total_profit"].is_monotonic_increasing
