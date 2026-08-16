"""Group fairness metrics for the frozen lending policy.

Several fairness definitions are computed, not one. They conflict
mathematically, and choosing the flattering one is the standard way these
audits mislead.

The definitions
---------------
* **Demographic parity** - equal approval rates. Ignores that groups may
  genuinely differ in default rate, so enforcing it can mean approving
  applicants the model believes are riskier.
* **Equal opportunity** - equal true-positive rates: of the applicants who
  actually default, the same share is caught in each group.
* **Equalised odds** - equal TPR *and* FPR.
* **Predictive parity** - equal precision, and equal bad rate within the
  approved book.
* **Calibration by group** - a predicted 8% means 8% in every group.

**Calibration and equalised odds cannot both hold** when base rates differ
between groups, except in degenerate cases. This is a theorem (Kleinberg et
al., Chouldechova), not a limitation of this implementation. So the audit
reports where the model sits on each axis and leaves the choice of which to
prioritise to a human, because it is a policy question rather than a technical
one.

Convention
----------
"Positive" means *predicted default*, which maps to REJECT. So a true positive
is a defaulter correctly declined, and a false positive is a creditworthy
applicant wrongly declined.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.evaluation.calibration_metrics import (
    calibration_slope_intercept,
    expected_calibration_error,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Groups smaller than this are reported but flagged: every rate estimated from
# them is dominated by sampling noise.
MIN_RELIABLE_GROUP = 500


def group_metrics(
    y_true, p, groups, threshold: float, *, exposure=None, cost_model=None
) -> pd.DataFrame:
    """Per-group performance, calibration and decision outcomes."""
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    groups = pd.Series(groups).astype("object").fillna("<missing>").to_numpy()
    approve = p < threshold

    rows = []
    for value in sorted(pd.unique(groups), key=str):
        mask = groups == value
        n = int(mask.sum())
        yg, pg, ag = y_true[mask], p[mask], approve[mask]

        defaults = int(yg.sum())
        n_approved = int(ag.sum())
        two_classes = 0 < defaults < n

        tp = int(((~ag) & (yg == 1)).sum())    # defaulter correctly rejected
        fp = int(((~ag) & (yg == 0)).sum())    # good applicant wrongly rejected
        fn = int((ag & (yg == 1)).sum())       # defaulter wrongly approved
        tn = int((ag & (yg == 0)).sum())

        def _rate(num: int, den: int) -> float:
            return float(num / den) if den > 0 else float("nan")

        slope, intercept = calibration_slope_intercept(yg, pg) if two_classes else (np.nan, np.nan)

        row: dict[str, Any] = {
            "group": str(value),
            "n": n,
            "share_of_population": n / len(groups),
            "n_defaults": defaults,
            "observed_default_rate": _rate(defaults, n),
            "n_approved": n_approved,
            "n_rejected": n - n_approved,
            "approval_rate": _rate(n_approved, n),
            "rejection_rate": _rate(n - n_approved, n),
            "mean_predicted_pd": float(pg.mean()),
            "median_predicted_pd": float(np.median(pg)),
            # --- discrimination ------------------------------------------
            "roc_auc": float(roc_auc_score(yg, pg)) if two_classes else float("nan"),
            "pr_auc": float(average_precision_score(yg, pg)) if two_classes else float("nan"),
            # --- calibration ---------------------------------------------
            "brier": float(brier_score_loss(yg, pg)) if n else float("nan"),
            "ece": expected_calibration_error(yg, pg, n_bins=10) if two_classes else float("nan"),
            "calibration_slope": slope,
            "calibration_intercept": intercept,
            "predicted_over_observed": float(pg.mean() / yg.mean()) if defaults else float("nan"),
            # --- error rates (positive = predicted default = REJECT) -----
            "tpr_defaults_caught": _rate(tp, tp + fn),
            "fnr_defaults_approved": _rate(fn, tp + fn),
            "fpr_good_rejected": _rate(fp, fp + tn),
            "tnr_good_approved": _rate(tn, fp + tn),
            "ppv_precision_of_rejection": _rate(tp, tp + fp),
            "bad_rate_approved": _rate(fn, n_approved),
            "reliable": n >= MIN_RELIABLE_GROUP,
        }

        if exposure is not None and cost_model is not None:
            eg = np.asarray(exposure, dtype=float)[mask]
            summary = cost_model.portfolio_summary(ag, yg, eg)
            row["realised_profit_per_applicant"] = summary["profit_per_application"]
            row["expected_profit_per_applicant"] = (
                cost_model.expected_portfolio_profit(ag, pg, eg) / n if n else float("nan")
            )
            row["mean_exposure"] = float(eg.mean())

        rows.append(row)

    return pd.DataFrame(rows)


def disparity_summary(metrics: pd.DataFrame, reference: str | None = None) -> dict[str, Any]:
    """Gaps between groups, as both differences and ratios.

    Percentage-point differences are reported alongside ratios because a ratio
    of 1.5 means something very different at a 2% base than at a 40% base.
    """
    reliable = metrics[metrics["reliable"]]
    if len(reliable) < 2:
        return {"comparable_groups": int(len(reliable)),
                "note": "fewer than two groups large enough to compare"}

    if reference is None:
        reference = reliable.loc[reliable["n"].idxmax(), "group"]
    ref = reliable[reliable["group"] == reference].iloc[0]

    out: dict[str, Any] = {"reference_group": reference,
                           "comparable_groups": sorted(reliable["group"].tolist())}
    for metric in ("approval_rate", "tpr_defaults_caught", "fpr_good_rejected",
                   "bad_rate_approved", "ppv_precision_of_rejection",
                   "observed_default_rate", "mean_predicted_pd", "brier", "ece"):
        values = reliable[metric].dropna()
        if values.empty:
            continue
        out[metric] = {
            "max_minus_min_pp": float(100 * (values.max() - values.min())),
            "max_over_min_ratio": float(values.max() / values.min())
            if values.min() > 0 else float("nan"),
            "by_group": {g: float(v) for g, v in
                         zip(reliable["group"], reliable[metric], strict=True)},
            "vs_reference_pp": {
                g: float(100 * (v - ref[metric]))
                for g, v in zip(reliable["group"], reliable[metric], strict=True)
            },
        }

    # The four-fifths rule is a US employment-selection convention, not a
    # lending standard. Reported as a familiar yardstick, explicitly labelled.
    approvals = reliable["approval_rate"]
    out["four_fifths_ratio"] = float(approvals.min() / approvals.max())
    out["four_fifths_note"] = (
        "US EEOC employment-selection convention, included as a familiar "
        "reference point only. It is not a lending compliance standard."
    )
    return out


def bootstrap_disparity(
    y_true, p, groups, threshold: float, group_a: str, group_b: str,
    *, n_resamples: int = 1000, seed: int = 42, confidence: float = 0.95,
) -> dict[str, Any]:
    """Confidence intervals on the gap between two groups.

    Resamples within each group independently, preserving group sizes, so the
    interval reflects uncertainty in each group's rate rather than in the group
    proportions.
    """
    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    groups = pd.Series(groups).astype("object").fillna("<missing>").to_numpy()
    approve = p < threshold

    idx_a = np.flatnonzero(groups == group_a)
    idx_b = np.flatnonzero(groups == group_b)
    if len(idx_a) == 0 or len(idx_b) == 0:
        return {"error": f"group not found: {group_a} or {group_b}"}

    rng = np.random.default_rng(seed)
    records = []
    for _ in range(n_resamples):
        sa = rng.choice(idx_a, len(idx_a), replace=True)
        sb = rng.choice(idx_b, len(idx_b), replace=True)

        def rates(sample):
            y, a = y_true[sample], approve[sample]
            positives, negatives = y == 1, y == 0
            return {
                "approval_rate": float(a.mean()),
                "tpr": float((~a)[positives].mean()) if positives.any() else np.nan,
                "fpr": float((~a)[negatives].mean()) if negatives.any() else np.nan,
                "bad_rate_approved": float(y[a].mean()) if a.any() else np.nan,
                "mean_pd": float(p[sample].mean()),
            }

        ra, rb = rates(sa), rates(sb)
        records.append({k: ra[k] - rb[k] for k in ra})

    frame = pd.DataFrame(records)
    alpha = (1 - confidence) / 2
    out = {"group_a": group_a, "group_b": group_b, "n_resamples": n_resamples,
           "seed": seed, "confidence": confidence,
           "n_a": int(len(idx_a)), "n_b": int(len(idx_b))}
    for column in frame.columns:
        values = frame[column].to_numpy()
        lower = float(np.nanpercentile(values, 100 * alpha))
        upper = float(np.nanpercentile(values, 100 * (1 - alpha)))
        out[f"{column}_difference"] = {
            "mean_pp": float(100 * np.nanmean(values)),
            "lower_pp": 100 * lower,
            "upper_pp": 100 * upper,
            # An interval excluding zero means the gap is unlikely to be noise.
            "excludes_zero": bool(lower > 0 or upper < 0),
        }
    return out


def group_specific_thresholds(
    y_true, p, groups, cost_model, exposure, *, thresholds: np.ndarray
) -> pd.DataFrame:
    """Profit-maximising threshold computed separately per group.

    **Analytical only.** Deploying different cutoffs by protected group is
    disparate treatment in most lending regimes regardless of intent. This
    exists to quantify the gap between economic optimisation and group parity,
    not as a proposal.
    """
    from src.business.profit_curve import profit_curve

    y_true = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    groups = pd.Series(groups).astype("object").fillna("<missing>").to_numpy()

    rows = []
    for value in sorted(pd.unique(groups), key=str):
        mask = groups == value
        if mask.sum() < MIN_RELIABLE_GROUP:
            continue
        curve = profit_curve(y_true[mask], p[mask], exposure[mask], cost_model,
                             thresholds=thresholds)
        best = curve.loc[curve["total_profit"].idxmax()]
        rows.append({
            "group": str(value),
            "n": int(mask.sum()),
            "group_optimal_threshold": float(best["threshold"]),
            "approval_rate_at_group_optimum": float(best["approval_rate"]),
            "bad_rate_at_group_optimum": float(best["bad_rate_approved"]),
            "profit_per_1000_at_group_optimum": float(best["profit_per_1000_applications"]),
        })
    return pd.DataFrame(rows)
