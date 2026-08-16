"""Population Stability Index - distribution drift monitoring.

PSI compares the distribution of a variable in a reference population (the
training sample) against a new one (this month's applicants):

    PSI = sum over bins of  (actual% - expected%) * ln(actual% / expected%)

Conventional bank thresholds, which this project adopts and states rather
than derives:

    PSI < 0.10   no significant shift
    0.10 - 0.25  moderate shift, investigate
    PSI > 0.25   major shift, action required

What PSI is not
---------------
**PSI is a drift indicator, not evidence of model degradation.** The two are
routinely conflated and the distinction is the whole point of the metric.

* A large PSI with stable performance is common and often benign: the lender
  opened a branch in a new city, so the income distribution moved, but the
  relationship between income and default did not.
* A near-zero PSI does *not* certify the model is fine. Concept drift - the
  relationship between features and the target changing while the marginal
  distributions stay put - is invisible to PSI. A recession changes what a
  given debt-to-income ratio means without changing how many applicants have
  it.

So PSI is a cheap early-warning trigger for a human to look, and never an
automatic retraining signal on its own. Score PSI in particular is worth
watching because it aggregates every feature shift into the one distribution
the decision threshold is applied to.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Empty bins make the log term infinite. Substituting a small floor is the
# standard fix; the value is arbitrary but must be reported, since PSI for
# sparse bins is sensitive to it.
_EPSILON = 1e-6


def _bin_edges(
    reference: np.ndarray, n_bins: int, binning: str
) -> np.ndarray:
    if binning == "quantile":
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    elif binning == "uniform":
        edges = np.linspace(np.min(reference), np.max(reference), n_bins + 1)
    else:
        raise ValueError(f"unknown binning {binning!r}")

    if len(edges) < 2:  # constant reference variable
        edges = np.array([reference[0] - 1.0, reference[0] + 1.0])
    # Open the outer edges so values outside the reference range are captured
    # rather than dropped - new extreme values are precisely what we want to
    # detect, not silently discard.
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi_numeric(
    reference,
    current,
    *,
    n_bins: int = 10,
    binning: str = "quantile",
    return_detail: bool = False,
) -> float | tuple[float, pd.DataFrame]:
    """PSI for a continuous variable.

    Missing values are treated as their own bin rather than dropped: a jump in
    missingness is itself a drift signal, and in this dataset missingness in
    the bureau tables is informative.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)

    ref_nan, cur_nan = np.isnan(ref), np.isnan(cur)
    ref_valid, cur_valid = ref[~ref_nan], cur[~cur_nan]

    if len(ref_valid) == 0 or len(cur_valid) == 0:
        return (float("nan"), pd.DataFrame()) if return_detail else float("nan")

    edges = _bin_edges(ref_valid, n_bins, binning)
    ref_counts, _ = np.histogram(ref_valid, bins=edges)
    cur_counts, _ = np.histogram(cur_valid, bins=edges)

    # Append the missing-value bin.
    ref_counts = np.append(ref_counts, ref_nan.sum())
    cur_counts = np.append(cur_counts, cur_nan.sum())

    ref_pct = np.maximum(ref_counts / len(ref), _EPSILON)
    cur_pct = np.maximum(cur_counts / len(cur), _EPSILON)

    contributions = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    psi = float(np.sum(contributions))

    if not return_detail:
        return psi

    labels = [f"[{edges[i]:.4g}, {edges[i+1]:.4g})" for i in range(len(edges) - 1)]
    labels.append("<missing>")
    detail = pd.DataFrame({
        "bin": labels,
        "reference_pct": ref_pct,
        "current_pct": cur_pct,
        "contribution": contributions,
    })
    return psi, detail


def psi_categorical(
    reference, current, *, return_detail: bool = False
) -> float | tuple[float, pd.DataFrame]:
    """PSI for a categorical variable, over the union of observed levels.

    A level present in the new population but absent from the reference is a
    strong signal (a new product code, a new employment type) and contributes
    a large amount through the epsilon floor.
    """
    ref = pd.Series(reference).astype("object").fillna("<missing>")
    cur = pd.Series(current).astype("object").fillna("<missing>")

    levels = sorted(set(ref.unique()) | set(cur.unique()), key=str)
    ref_pct = np.array([max((ref == lv).mean(), _EPSILON) for lv in levels])
    cur_pct = np.array([max((cur == lv).mean(), _EPSILON) for lv in levels])

    contributions = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    psi = float(np.sum(contributions))

    if not return_detail:
        return psi
    detail = pd.DataFrame({
        "bin": [str(lv) for lv in levels],
        "reference_pct": ref_pct,
        "current_pct": cur_pct,
        "contribution": contributions,
    })
    return psi, detail


def classify_psi(psi: float, *, warning: float = 0.10, critical: float = 0.25) -> str:
    if np.isnan(psi):
        return "unknown"
    if psi >= critical:
        return "critical"
    if psi >= warning:
        return "warning"
    return "stable"


def feature_psi_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    n_bins: int = 10,
    binning: str = "quantile",
    warning: float = 0.10,
    critical: float = 0.25,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """PSI for every shared column, sorted worst first."""
    shared = columns if columns is not None else [
        c for c in reference.columns if c in current.columns
    ]
    if columns is not None:
        missing = [c for c in columns if c not in reference.columns or c not in current.columns]
        if missing:
            raise KeyError(f"columns absent from one of the frames: {missing}")

    rows = []
    for col in shared:
        ref_col, cur_col = reference[col], current[col]
        is_numeric = pd.api.types.is_numeric_dtype(ref_col) and pd.api.types.is_numeric_dtype(cur_col)
        try:
            psi = (
                psi_numeric(ref_col, cur_col, n_bins=n_bins, binning=binning)
                if is_numeric
                else psi_categorical(ref_col, cur_col)
            )
        except (ValueError, TypeError) as exc:
            logger.warning("PSI failed for %s: %s", col, exc)
            psi = float("nan")

        rows.append({
            "feature": col,
            "kind": "numeric" if is_numeric else "categorical",
            "psi": psi,
            "status": classify_psi(psi, warning=warning, critical=critical),
            "reference_missing_pct": float(ref_col.isna().mean()),
            "current_missing_pct": float(cur_col.isna().mean()),
        })

    return pd.DataFrame(rows).sort_values("psi", ascending=False, na_position="last").reset_index(drop=True)


def score_psi(
    reference_scores,
    current_scores,
    *,
    n_bins: int = 10,
    warning: float = 0.10,
    critical: float = 0.25,
) -> dict[str, Any]:
    """PSI of the model's own output distribution.

    The single most informative drift number, because a stable score
    distribution means the approval rate at a fixed threshold is stable, which
    is what the business actually experiences.
    """
    psi, detail = psi_numeric(
        reference_scores, current_scores, n_bins=n_bins, binning="quantile", return_detail=True
    )
    ref = np.asarray(reference_scores, dtype=float)
    cur = np.asarray(current_scores, dtype=float)
    return {
        "score_psi": psi,
        "status": classify_psi(psi, warning=warning, critical=critical),
        "reference_mean": float(np.nanmean(ref)),
        "current_mean": float(np.nanmean(cur)),
        "reference_p50": float(np.nanpercentile(ref, 50)),
        "current_p50": float(np.nanpercentile(cur, 50)),
        "reference_p95": float(np.nanpercentile(ref, 95)),
        "current_p95": float(np.nanpercentile(cur, 95)),
        "detail": detail.to_dict(orient="records"),
    }
