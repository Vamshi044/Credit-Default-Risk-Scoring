"""Select the operating threshold.

Leakage note
------------
The threshold is a *fitted parameter*. Choosing it on the test set and then
reporting test profit is the same error as tuning hyperparameters on test:
the reported profit is then an optimistic estimate of a policy that was
selected to look good on exactly that sample.

So the threshold is optimised on the **validation** split and evaluated once
on the **test** split. :func:`optimise_threshold` deliberately takes only one
set of arrays; the caller is responsible for passing validation data, and
``scripts/optimize_threshold.py`` enforces that ordering.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.business.cost_model import CostModel
from src.business.profit_curve import (
    approval_at_bad_rate_ceiling,
    profit_curve,
    threshold_grid,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ThresholdDecision:
    """The chosen operating point and the evidence behind it."""

    threshold: float
    objective: str
    approval_rate: float
    bad_rate_approved: float
    total_profit: float
    profit_per_1000_applications: float
    recall_defaults_caught: float
    n_applications: int
    fitted_on: str
    cost_model: dict[str, float]
    constraint: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def optimise_threshold(
    y_true,
    y_prob,
    exposure,
    cost_model: CostModel,
    *,
    objective: str = "max_profit",
    max_bad_rate: float | None = None,
    thresholds: np.ndarray | None = None,
    fitted_on: str = "validation",
) -> tuple[ThresholdDecision, pd.DataFrame]:
    """Pick a global threshold under one of two objectives.

    ``objective="max_profit"``
        Unconstrained profit maximisation.

    ``objective="max_approval_at_bad_rate"``
        Maximise approvals subject to the approved book's default rate staying
        at or below ``max_bad_rate``. Falls back to profit maximisation, with a
        warning, if the constraint is infeasible.
    """
    if thresholds is None:
        thresholds = threshold_grid()

    curve = profit_curve(y_true, y_prob, exposure, cost_model, thresholds=thresholds)

    constraint: dict[str, Any] | None = None
    if objective == "max_profit":
        best = curve.loc[curve["total_profit"].idxmax()]
    elif objective == "max_approval_at_bad_rate":
        if max_bad_rate is None:
            raise ValueError("max_bad_rate is required for objective 'max_approval_at_bad_rate'")
        constraint = approval_at_bad_rate_ceiling(curve, max_bad_rate)
        if constraint is None:
            logger.warning(
                "no threshold achieves a bad rate <= %.3f; falling back to max_profit. "
                "The tightest achievable bad rate is %.4f.",
                max_bad_rate,
                float(curve["bad_rate_approved"].min(skipna=True)),
            )
            best = curve.loc[curve["total_profit"].idxmax()]
            objective = "max_profit (constraint infeasible)"
        else:
            best = curve.loc[(curve["threshold"] - constraint["threshold"]).abs().idxmin()]
    else:
        raise ValueError(f"unknown objective {objective!r}")

    decision = ThresholdDecision(
        threshold=float(best["threshold"]),
        objective=objective,
        approval_rate=float(best["approval_rate"]),
        bad_rate_approved=float(best["bad_rate_approved"]),
        total_profit=float(best["total_profit"]),
        profit_per_1000_applications=float(best["profit_per_1000_applications"]),
        recall_defaults_caught=float(best["recall_defaults_caught"]),
        n_applications=int(best["n_applications"]),
        fitted_on=fitted_on,
        cost_model=cost_model.to_dict(),
        constraint=constraint,
    )

    logger.info(
        "optimal threshold %.4f on %s: approval %.1f%%, bad rate in book %.2f%%, "
        "profit %.0f MU (%.0f MU per 1000 applications)",
        decision.threshold,
        fitted_on,
        100 * decision.approval_rate,
        100 * decision.bad_rate_approved,
        decision.total_profit,
        decision.profit_per_1000_applications,
    )
    return decision, curve


def apply_threshold(y_prob, threshold: float) -> np.ndarray:
    """Map probabilities to decisions. True means APPROVE."""
    return np.asarray(y_prob, dtype=float) < float(threshold)


def compare_policies(
    y_true,
    y_prob,
    exposure,
    cost_model: CostModel,
    chosen_threshold: float,
) -> pd.DataFrame:
    """Benchmark the chosen policy against the obvious alternatives.

    A threshold is only defensible relative to what it beats, so the report
    always includes:

    * approve everyone - the growth-at-all-costs bound
    * reject everyone  - the do-nothing bound, which is not zero because
      declining still costs underwriting effort
    * threshold 0.5    - the naive default this project argues against
    * per-applicant break-even - the theoretically optimal policy
    """
    from src.business.cost_model import decide_breakeven

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    n = len(y_true)

    policies: dict[str, np.ndarray] = {
        "approve everyone": np.ones(n, dtype=bool),
        "reject everyone": np.zeros(n, dtype=bool),
        "threshold = 0.5 (naive)": apply_threshold(y_prob, 0.5),
        f"threshold = {chosen_threshold:.4f} (chosen)": apply_threshold(y_prob, chosen_threshold),
        "per-applicant breakeven": decide_breakeven(y_prob, exposure, cost_model),
    }

    rows = []
    for name, approved in policies.items():
        summary = cost_model.portfolio_summary(approved, y_true, exposure)
        rows.append({
            "policy": name,
            "approval_rate": summary["approval_rate"],
            "bad_rate_approved": summary["bad_rate_approved"],
            "total_profit": summary["total_profit"],
            "profit_per_1000_applications": summary["profit_per_1000_applications"],
            "expected_loss_avoided": summary["expected_loss_avoided"],
        })
    return pd.DataFrame(rows)
