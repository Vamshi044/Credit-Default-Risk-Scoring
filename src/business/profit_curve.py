"""Sweep the decision threshold and describe the business consequences.

The output of :func:`profit_curve` is the table a credit committee would
actually read: for every candidate cutoff, how many applications are approved,
what fraction of the approved book goes bad, what it earns, and what it loses.

Everything here is computed against *observed labels*, so these are realised
outcomes on a held-out sample rather than model-implied expectations. That
distinction matters: an expected-profit curve computed from the model's own
probabilities is circular - a miscalibrated model will happily predict its own
profitability. The realised curve cannot lie in that way.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.business.cost_model import CostModel, decide_breakeven, decide_global
from src.evaluation.classification_metrics import rates_at_threshold


def threshold_grid(start: float = 0.005, stop: float = 0.995, num: int = 199) -> np.ndarray:
    return np.linspace(start, stop, num)


def profit_curve(
    y_true,
    y_prob,
    exposure,
    cost_model: CostModel,
    *,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Realised business outcomes across a grid of global thresholds.

    Returns one row per threshold with approval rate, bad rate in the approved
    book, revenue, loss, total profit, and the classification rates.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    exposure = np.asarray(exposure, dtype=float)

    if not (len(y_true) == len(y_prob) == len(exposure)):
        raise ValueError("y_true, y_prob and exposure must have equal length")
    if thresholds is None:
        thresholds = threshold_grid()

    rows: list[dict[str, Any]] = []
    for t in thresholds:
        approved = decide_global(y_prob, t)
        summary = cost_model.portfolio_summary(approved, y_true, exposure)
        rates = rates_at_threshold(y_true, y_prob, t)
        rows.append({
            "threshold": float(t),
            **{k: v for k, v in summary.items() if k != "bad_rate_population"},
            "recall_defaults_caught": rates["recall_defaults_caught"],
            "false_positive_rate": rates["false_positive_rate"],
            "precision_rejected": rates["precision_rejected"],
        })

    return pd.DataFrame(rows)


def breakeven_policy_summary(
    y_true, y_prob, exposure, cost_model: CostModel
) -> dict[str, Any]:
    """Evaluate the per-applicant break-even policy on the same sample.

    Reported alongside the best global threshold so the gap between the two
    policies is a measured number rather than a claim.
    """
    approved = decide_breakeven(y_prob, exposure, cost_model)
    summary = cost_model.portfolio_summary(approved, np.asarray(y_true), exposure)
    p_star = cost_model.breakeven_probability(exposure)
    summary["policy"] = "per-applicant breakeven"
    summary["effective_threshold_mean"] = float(np.mean(p_star))
    summary["effective_threshold_p10"] = float(np.percentile(p_star, 10))
    summary["effective_threshold_p90"] = float(np.percentile(p_star, 90))
    return summary


def approval_at_bad_rate_ceiling(
    curve: pd.DataFrame, max_bad_rate: float
) -> dict[str, Any] | None:
    """Highest approval rate achievable while keeping the book's bad rate
    below a ceiling.

    This is the constrained form of the question, and it is often the form a
    real risk appetite statement takes: not "maximise profit" but "grow the
    book as far as you can without the default rate exceeding X".

    Returns ``None`` if no threshold satisfies the constraint.
    """
    feasible = curve[
        curve["bad_rate_approved"].notna() & (curve["bad_rate_approved"] <= max_bad_rate)
    ]
    if feasible.empty:
        return None
    best = feasible.loc[feasible["approval_rate"].idxmax()]
    return {
        "max_bad_rate": float(max_bad_rate),
        "threshold": float(best["threshold"]),
        "approval_rate": float(best["approval_rate"]),
        "bad_rate_approved": float(best["bad_rate_approved"]),
        "total_profit": float(best["total_profit"]),
        "profit_per_1000_applications": float(best["profit_per_1000_applications"]),
    }


def sensitivity_analysis(
    y_true,
    y_prob,
    exposure,
    base_cost_model: CostModel,
    *,
    parameter: str,
    values: list[float],
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Re-optimise the threshold across a range of one economic assumption.

    The point is not to find a better threshold but to find out whether the
    conclusion survives the assumption being wrong. If the optimal cutoff
    moves from 0.10 to 0.45 as the recovery rate ranges over plausible values,
    then the headline threshold is an artefact of a guessed parameter and the
    report must say so.
    """
    rows = []
    for value in values:
        cm = base_cost_model.with_overrides(**{parameter: value})
        curve = profit_curve(y_true, y_prob, exposure, cm, thresholds=thresholds)
        best = curve.loc[curve["total_profit"].idxmax()]
        rows.append({
            "parameter": parameter,
            "value": float(value),
            "optimal_threshold": float(best["threshold"]),
            "approval_rate": float(best["approval_rate"]),
            "bad_rate_approved": float(best["bad_rate_approved"]),
            "total_profit": float(best["total_profit"]),
            "profit_per_1000_applications": float(best["profit_per_1000_applications"]),
        })
    return pd.DataFrame(rows)
