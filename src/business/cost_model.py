"""The economic model that turns a probability into a lending decision.

The whole project exists to serve this module. A probability of default is
not a decision; it becomes one only against an explicit statement of what
each outcome is worth.

Outcomes
--------
For one application with principal ``E``:

===============  ==================================================
Decision, truth  Cash outcome
===============  ==================================================
APPROVE, repays  ``+E * margin_rate - origination_cost``
APPROVE, defaults ``-E * ead_fraction * LGD - origination_cost``
REJECT, either   ``-rejection_cost``
===============  ==================================================

where ``LGD = 1 - recovery_rate`` is loss given default.

Rejecting is not free: underwriting an application that is then declined
consumes real effort. Modelling that cost matters, because without it the
optimiser sees rejection as costless and drifts toward approving nobody at
extreme parameter settings.

The break-even probability
--------------------------
Approving is worth more than rejecting exactly when

    (1-p)(E*m - c_o) - p(E*d*L + c_o)  >  -c_r

Solving for ``p`` gives a closed form:

    p* = (E*m - c_o + c_r) / (E*m + E*d*L)

This is worth staring at, because it says something the "sweep the threshold
and pick the best" approach hides: **the optimal cutoff depends on the loan
size.** A large loan earns more margin but risks more principal, and the two
do not cancel unless the fixed costs are zero. A single global threshold is
therefore only optimal when every loan is the same size, which is not the
case in this dataset.

Both policies are implemented and compared:

* :func:`decide_global` - one threshold for everyone. Simple, auditable,
  explainable to a regulator, and what almost every portfolio project stops
  at.
* :func:`decide_breakeven` - per-applicant threshold from the formula above.
  Higher expected profit, but the cutoff now varies by applicant, which is
  harder to defend in an adverse-action context.

The report quantifies the gap and takes a position rather than assuming the
sophisticated option wins.

Every parameter here is an ASSUMPTION about a business we do not have access
to. Home Credit does not publish its margin, its collections recovery rate,
or its cost to originate. The numbers in ``configs/config.yaml`` are plausible
consumer-lending values, not measured facts, and the sensitivity analysis in
``src/business/profit_curve.py`` re-runs the optimisation across ranges of
each one so that conclusions can be stated as "robust across these ranges" or
"sensitive to this assumption".

Amounts are in the dataset's native monetary units (MU). Home Credit does not
disclose the currency, so this project does not pretend to know it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CostModel:
    """Economic assumptions for the lending decision.

    Parameters
    ----------
    margin_rate:
        Net interest margin earned over the life of a fully repaid loan, as a
        fraction of principal. Already net of funding cost.
    ead_fraction:
        Exposure at default as a fraction of original principal. Defaults
        rarely occur at disbursement; some principal has been repaid by then.
    recovery_rate:
        Fraction of the exposure at default eventually recovered through
        collections. ``LGD = 1 - recovery_rate``.
    origination_cost:
        Fixed cost in MU to originate and service one approved loan.
    rejection_cost:
        Fixed cost in MU of underwriting an application that is declined.
    """

    margin_rate: float = 0.12
    ead_fraction: float = 0.75
    recovery_rate: float = 0.30
    origination_cost: float = 1500.0
    rejection_cost: float = 200.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.recovery_rate <= 1.0:
            raise ValueError("recovery_rate must be in [0, 1]")
        if not 0.0 <= self.ead_fraction <= 1.0:
            raise ValueError("ead_fraction must be in [0, 1]")
        if self.margin_rate < 0:
            raise ValueError("margin_rate must be non-negative")
        if self.origination_cost < 0 or self.rejection_cost < 0:
            raise ValueError("costs must be non-negative")

    # -- derived quantities -------------------------------------------------

    @property
    def lgd(self) -> float:
        """Loss given default."""
        return 1.0 - self.recovery_rate

    def profit_if_repaid(self, exposure) -> np.ndarray:
        """Cash outcome of approving a loan that is then repaid."""
        return np.asarray(exposure, dtype=float) * self.margin_rate - self.origination_cost

    def loss_if_default(self, exposure) -> np.ndarray:
        """Magnitude of the loss from approving a loan that then defaults.

        Returned as a positive number; callers subtract it.
        """
        exposure = np.asarray(exposure, dtype=float)
        return exposure * self.ead_fraction * self.lgd + self.origination_cost

    def cost_of_rejection(self, exposure) -> np.ndarray:
        """Cost of declining, as a positive number. Independent of size."""
        return np.full_like(np.asarray(exposure, dtype=float), self.rejection_cost)

    # -- decision rules -----------------------------------------------------

    def breakeven_probability(self, exposure) -> np.ndarray:
        """Per-applicant probability at which approving and rejecting tie.

        Clipped to [0, 1]. A value of 0 means the loan is never worth making
        (fixed costs exceed the margin); a value of 1 means it is always worth
        making under these assumptions.
        """
        exposure = np.asarray(exposure, dtype=float)
        gain = exposure * self.margin_rate
        numerator = gain - self.origination_cost + self.rejection_cost
        denominator = gain + exposure * self.ead_fraction * self.lgd
        with np.errstate(divide="ignore", invalid="ignore"):
            p_star = np.where(denominator > 0, numerator / denominator, 0.0)
        return np.clip(np.nan_to_num(p_star, nan=0.0), 0.0, 1.0)

    def expected_profit_of_approving(self, p_default, exposure) -> np.ndarray:
        """Expected cash outcome of approving, given a default probability."""
        p = np.asarray(p_default, dtype=float)
        return (1.0 - p) * self.profit_if_repaid(exposure) - p * self.loss_if_default(exposure)

    def expected_portfolio_profit(self, approved, p_default, exposure) -> float:
        """Expected total profit of a policy, under the given probabilities.

        This is the quantity :func:`decide_breakeven` provably maximises: it
        approves exactly those applicants whose individual expected profit
        exceeds the cost of declining them, so no other assignment of
        decisions can score higher.

        It is *not* the same as :meth:`portfolio_summary`'s ``total_profit``,
        which is the realised outcome against observed labels. On a finite
        sample the realised profit of the optimal policy can be beaten by
        another policy purely by chance - the labels are one draw from the
        distribution, not the distribution. The gap narrows as the sample
        grows and as exposure variance falls.
        """
        approved = np.asarray(approved).astype(bool)
        ev_approve = self.expected_profit_of_approving(p_default, exposure)
        ev_reject = -self.cost_of_rejection(exposure)
        return float(np.sum(np.where(approved, ev_approve, ev_reject)))

    # -- realised outcomes on labelled data ---------------------------------

    def realised_outcome(self, approved, y_true, exposure) -> np.ndarray:
        """Per-application cash outcome given the decisions and the truth.

        This is *realised* profit computed against observed labels, not an
        expectation. It is the number reported on the held-out test set.
        """
        approved = np.asarray(approved).astype(bool)
        y_true = np.asarray(y_true).astype(int)
        exposure = np.asarray(exposure, dtype=float)

        outcome = np.where(
            approved,
            np.where(y_true == 1, -self.loss_if_default(exposure), self.profit_if_repaid(exposure)),
            -self.cost_of_rejection(exposure),
        )
        return outcome.astype(float)

    def portfolio_summary(self, approved, y_true, exposure) -> dict[str, Any]:
        """Aggregate the realised outcome into a credit-committee summary."""
        approved = np.asarray(approved).astype(bool)
        y_true = np.asarray(y_true).astype(int)
        exposure = np.asarray(exposure, dtype=float)

        outcome = self.realised_outcome(approved, y_true, exposure)
        n = len(y_true)
        n_approved = int(approved.sum())
        n_rejected = n - n_approved

        approved_bad = approved & (y_true == 1)
        approved_good = approved & (y_true == 0)
        rejected_bad = (~approved) & (y_true == 1)

        losses = self.loss_if_default(exposure[approved_bad]).sum() if approved_bad.any() else 0.0
        revenue = self.profit_if_repaid(exposure[approved_good]).sum() if approved_good.any() else 0.0
        # Counterfactual: what those rejected defaulters would have cost us.
        loss_avoided = (
            self.loss_if_default(exposure[rejected_bad]).sum() if rejected_bad.any() else 0.0
        )
        # Counterfactual: margin forgone on creditworthy applicants we declined.
        rejected_good = (~approved) & (y_true == 0)
        revenue_forgone = (
            self.profit_if_repaid(exposure[rejected_good]).sum() if rejected_good.any() else 0.0
        )

        def _rate(num: float, den: float) -> float:
            return float(num / den) if den > 0 else float("nan")

        return {
            "n_applications": n,
            "n_approved": n_approved,
            "n_rejected": n_rejected,
            "approval_rate": _rate(n_approved, n),
            "n_approved_defaults": int(approved_bad.sum()),
            "bad_rate_approved": _rate(int(approved_bad.sum()), n_approved),
            "bad_rate_population": float(y_true.mean()),
            "total_exposure_approved": float(exposure[approved].sum()),
            "gross_revenue": float(revenue),
            "gross_loss": float(losses),
            "rejection_costs": float(n_rejected * self.rejection_cost),
            "total_profit": float(outcome.sum()),
            "profit_per_application": _rate(float(outcome.sum()), n),
            "profit_per_1000_applications": _rate(float(outcome.sum()), n) * 1000.0,
            "expected_loss_avoided": float(loss_avoided),
            "revenue_forgone_on_rejected_goods": float(revenue_forgone),
        }

    # -- convenience --------------------------------------------------------

    def with_overrides(self, **kwargs) -> CostModel:
        """Return a copy with some parameters changed (for sensitivity runs)."""
        return replace(self, **kwargs)

    def to_dict(self) -> dict[str, float]:
        return {
            "margin_rate": self.margin_rate,
            "ead_fraction": self.ead_fraction,
            "recovery_rate": self.recovery_rate,
            "lgd": self.lgd,
            "origination_cost": self.origination_cost,
            "rejection_cost": self.rejection_cost,
        }

    @classmethod
    def from_config(cls, cfg) -> CostModel:
        return cls(
            margin_rate=float(cfg["business.margin_rate"]),
            ead_fraction=float(cfg["business.ead_fraction"]),
            recovery_rate=float(cfg["business.recovery_rate"]),
            origination_cost=float(cfg["business.origination_cost"]),
            rejection_cost=float(cfg["business.rejection_cost"]),
        )


# ---------------------------------------------------------------------------
# decision policies
# ---------------------------------------------------------------------------

def decide_global(p_default, threshold: float) -> np.ndarray:
    """Approve when the predicted default probability is below a fixed cutoff.

    Returns a boolean array where True means APPROVE.
    """
    return np.asarray(p_default, dtype=float) < float(threshold)


def decide_breakeven(p_default, exposure, cost_model: CostModel) -> np.ndarray:
    """Approve when expected profit from approving beats rejecting.

    Equivalent to comparing each applicant's probability against their own
    break-even cutoff, so the effective threshold varies with loan size.
    """
    p = np.asarray(p_default, dtype=float)
    return p < cost_model.breakeven_probability(exposure)
