"""Decision policies, baselines and bootstrap uncertainty.

A "policy" here is any rule mapping calibrated probabilities (and, optionally,
exposures) to APPROVE/REJECT. Four are compared:

1. **threshold 0.5** - the default a classifier hands you. At 8% prevalence it
   approves nearly everyone, which is the point of including it.
2. **Youden J** - the statistically optimal cutoff, maximising ``tpr - fpr``.
   Purely statistical: it weights a missed default and a turned-away good
   customer equally, which the economics say is wrong by roughly 5:1.
3. **global economic threshold** - one cutoff, chosen to maximise expected
   profit on validation.
4. **applicant-specific break-even** - each applicant compared against their
   own ``p*(E_i)``.

Expected versus realised profit
-------------------------------
Both are reported for every policy, and they answer different questions.

*Expected* profit uses the model's calibrated probabilities:
``sum over approved of E[profit | p_i, E_i]``. It is what the policy is
optimised for, and it is smooth.

*Realised* profit uses the observed labels. It is what actually happened on
this particular sample, and it is noisy - a handful of large defaulted loans
move it a long way. The break-even policy provably maximises the first and
need not maximise the second on any finite sample, which is why the bootstrap
below reports an interval rather than a point.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.business.cost_model import CostModel, decide_breakeven, decide_global
from src.utils.logging import get_logger

logger = get_logger(__name__)


def youden_threshold(y_true, p) -> float:
    """Cutoff maximising ``tpr - fpr``.

    Included as a foil. It implicitly prices a false positive and a false
    negative identically; under these assumptions a defaulted loan costs about
    five times what a turned-away good customer does.
    """
    fpr, tpr, thresholds = roc_curve(np.asarray(y_true), np.asarray(p))
    return float(thresholds[int(np.argmax(tpr - fpr))])


def build_policies(
    y_true, p, exposure, cost_model: CostModel, global_threshold: float
) -> dict[str, np.ndarray]:
    """Boolean approve-masks for every policy under comparison."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    return {
        "approve everyone": np.ones(n, dtype=bool),
        "reject everyone": np.zeros(n, dtype=bool),
        "threshold 0.5": decide_global(p, 0.5),
        "Youden J": decide_global(p, youden_threshold(y_true, p)),
        "global economic threshold": decide_global(p, global_threshold),
        "applicant-specific break-even": decide_breakeven(p, exposure, cost_model),
    }


def policy_report(
    approved, y_true, p, exposure, cost_model: CostModel, *, label: str
) -> dict[str, Any]:
    """Full business summary of one policy, expected and realised."""
    approved = np.asarray(approved).astype(bool)
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    n = len(y_true)

    summary = cost_model.portfolio_summary(approved, y_true, exposure)
    expected_total = cost_model.expected_portfolio_profit(approved, p, exposure)

    # Expected loss avoided, against the explicit "approve everyone" baseline:
    # the expected loss this policy declines to take on.
    rejected = ~approved
    expected_loss_all = float(np.sum(p * cost_model.loss_if_default(exposure)))
    expected_loss_taken = float(np.sum(p[approved] * cost_model.loss_if_default(exposure[approved])))
    expected_loss_avoided = expected_loss_all - expected_loss_taken

    return {
        "policy": label,
        "n_applications": n,
        "approval_rate": summary["approval_rate"],
        "rejection_rate": 1.0 - summary["approval_rate"],
        "n_approved": summary["n_approved"],
        "n_rejected": summary["n_rejected"],
        "bad_rate_approved": summary["bad_rate_approved"],
        "n_approved_defaults": summary["n_approved_defaults"],
        "realised_profit": summary["total_profit"],
        "realised_profit_per_application": summary["profit_per_application"],
        "realised_profit_per_1000": summary["profit_per_1000_applications"],
        "expected_profit": expected_total,
        "expected_profit_per_application": expected_total / n,
        "expected_profit_per_1000": 1000.0 * expected_total / n,
        "expected_loss_taken": expected_loss_taken,
        "expected_loss_avoided": expected_loss_avoided,
        "expected_loss_avoided_per_1000": 1000.0 * expected_loss_avoided / n,
        "realised_loss_avoided": summary["expected_loss_avoided"],
        "gross_revenue": summary["gross_revenue"],
        "gross_loss": summary["gross_loss"],
        "total_exposure_approved": summary["total_exposure_approved"],
        "revenue_forgone_on_rejected_goods": summary["revenue_forgone_on_rejected_goods"],
        "n_rejected_defaults": int((rejected & (y_true == 1)).sum()),
    }


def bootstrap_policy(
    approve_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    y_true,
    p,
    exposure,
    cost_model: CostModel,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Percentile bootstrap over the validation sample.

    Resamples applicants with replacement and re-applies the *same* policy
    each time. The threshold is held fixed - it was chosen once, on the full
    validation sample - so this measures sampling variability in the outcome,
    not variability in the decision rule.

    Realised profit is heavy-tailed here because exposure is: a handful of
    large defaulted loans dominate. That is exactly why an interval is more
    honest than a point estimate.
    """
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    n = len(y_true)

    rng = np.random.default_rng(seed)
    records: list[dict[str, float]] = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        yb, pb, eb = y_true[idx], p[idx], exposure[idx]
        approved = approve_fn(pb, eb, yb)
        summary = cost_model.portfolio_summary(approved, yb, eb)
        records.append({
            "realised_profit_per_1000": summary["profit_per_1000_applications"],
            "approval_rate": summary["approval_rate"],
            "bad_rate_approved": summary["bad_rate_approved"],
            "expected_profit_per_1000":
                1000.0 * cost_model.expected_portfolio_profit(approved, pb, eb) / n,
            "expected_loss_taken":
                float(np.sum(pb[approved] * cost_model.loss_if_default(eb[approved]))),
        })

    frame = pd.DataFrame(records)
    alpha = (1.0 - confidence) / 2.0
    out: dict[str, Any] = {"n_resamples": n_resamples, "seed": seed, "confidence": confidence}
    for column in frame.columns:
        values = frame[column].to_numpy()
        out[column] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values, ddof=1)),
            "lower": float(np.nanpercentile(values, 100 * alpha)),
            "upper": float(np.nanpercentile(values, 100 * (1 - alpha))),
        }
    return out


def approval_at_ceilings(
    y_true, p, exposure, cost_model: CostModel, ceilings: list[float],
    *, thresholds: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Highest approval rate achievable under each bad-rate ceiling.

    The constrained form of the question, and often the form a real risk
    appetite statement takes: not "maximise profit" but "grow the book as far
    as possible without the default rate in the approved portfolio exceeding
    X". Several ceilings are reported because the choice is a policy decision,
    not something a model derives.
    """
    from src.business.profit_curve import profit_curve

    curve = profit_curve(y_true, p, exposure, cost_model, thresholds=thresholds)
    rows = []
    for ceiling in ceilings:
        feasible = curve[curve["bad_rate_approved"].notna()
                         & (curve["bad_rate_approved"] <= ceiling)]
        if feasible.empty:
            rows.append({
                "max_bad_rate": ceiling, "feasible": False,
                "tightest_achievable_bad_rate": float(curve["bad_rate_approved"].min(skipna=True)),
            })
            continue
        best = feasible.loc[feasible["approval_rate"].idxmax()]
        rows.append({
            "max_bad_rate": ceiling,
            "feasible": True,
            "threshold": float(best["threshold"]),
            "approval_rate": float(best["approval_rate"]),
            "bad_rate_approved": float(best["bad_rate_approved"]),
            "realised_profit_per_1000": float(best["profit_per_1000_applications"]),
            "n_approved": int(best["n_approved"]),
        })
    return rows


def applicant_threshold_profile(exposure, cost_model: CostModel) -> dict[str, Any]:
    """Describe the distribution of applicant-specific break-even cutoffs.

    If this distribution is tight, a single global threshold loses almost
    nothing and is worth keeping for its auditability. If it is wide, the
    global policy is leaving money on the table.
    """
    p_star = cost_model.breakeven_probability(exposure)
    return {
        "mean": float(np.mean(p_star)),
        "std": float(np.std(p_star)),
        "min": float(np.min(p_star)),
        "p05": float(np.percentile(p_star, 5)),
        "p25": float(np.percentile(p_star, 25)),
        "median": float(np.median(p_star)),
        "p75": float(np.percentile(p_star, 75)),
        "p95": float(np.percentile(p_star, 95)),
        "max": float(np.max(p_star)),
        "spread_p95_minus_p05": float(np.percentile(p_star, 95) - np.percentile(p_star, 5)),
        "relative_spread": float(
            (np.percentile(p_star, 95) - np.percentile(p_star, 5)) / np.median(p_star)
        ),
    }
