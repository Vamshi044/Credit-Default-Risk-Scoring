"""Calibration quality: is a predicted 0.08 really an 8% chance of default?

Discrimination and calibration are independent properties. A model that
outputs ``p/10`` for every applicant has *identical* ROC-AUC to one that
outputs ``p`` - the ranking is unchanged - but the first one is useless for a
lending decision, because the entire cost model is denominated in expected
loss and expected loss is ``probability x exposure x LGD``. Get the
probability wrong by a factor of ten and the threshold you derive is wrong by
a factor of ten.

Gradient-boosted trees trained with a weighted or resampled objective are
systematically miscalibrated, which is exactly the setup here. So calibration
is measured, not assumed.

Metrics
-------
* **Brier score** - mean squared error of the probability. Lower is better.
  Decomposes into reliability (calibration error) + resolution - uncertainty.
* **ECE / MCE** - expected and maximum calibration error over bins. ECE is the
  average |predicted - observed| gap weighted by bin population; MCE is the
  worst bin. A model can have good ECE and terrible MCE if it is badly wrong
  only in a sparsely populated high-risk bin, which is the bin that matters
  most in lending.
* **Calibration slope and intercept** - regress the observed outcome on the
  log-odds of the prediction. Perfect calibration gives slope 1, intercept 0.
  Slope < 1 means predictions are too extreme (overfitted); intercept != 0
  means a systematic level shift, typically from class weighting.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-15


def _as_arrays(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).ravel().astype(int)
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have the same length")
    return y_true, y_prob


def reliability_bins(
    y_true,
    y_prob,
    *,
    n_bins: int = 20,
    strategy: str = "quantile",
) -> dict[str, np.ndarray]:
    """Bin predictions and compare mean prediction to observed frequency.

    ``strategy="quantile"`` is the default because at 8% prevalence a uniform
    binning puts almost every applicant in the first two bins and leaves the
    high-risk bins empty, which makes the reliability diagram unreadable
    exactly where the decision boundary sits.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)

    if strategy == "quantile":
        quantiles = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(y_prob, quantiles))
        if len(edges) < 2:  # degenerate: all predictions identical
            edges = np.array([y_prob.min() - EPS, y_prob.max() + EPS])
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")

    # right=True with the left edge nudged down so the minimum lands in bin 0
    idx = np.digitize(y_prob, edges[1:-1], right=False)

    n_actual = len(edges) - 1
    mean_pred = np.full(n_actual, np.nan)
    frac_pos = np.full(n_actual, np.nan)
    counts = np.zeros(n_actual, dtype=int)

    for b in range(n_actual):
        mask = idx == b
        counts[b] = int(mask.sum())
        if counts[b] > 0:
            mean_pred[b] = y_prob[mask].mean()
            frac_pos[b] = y_true[mask].mean()

    return {
        "bin_edges": edges,
        "mean_predicted": mean_pred,
        "fraction_positive": frac_pos,
        "counts": counts,
    }


def expected_calibration_error(
    y_true, y_prob, *, n_bins: int = 20, strategy: str = "quantile"
) -> float:
    """Population-weighted mean absolute gap between prediction and outcome."""
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    counts = bins["counts"]
    valid = counts > 0
    if not valid.any():
        return float("nan")
    gaps = np.abs(bins["mean_predicted"][valid] - bins["fraction_positive"][valid])
    return float(np.average(gaps, weights=counts[valid]))


def maximum_calibration_error(
    y_true, y_prob, *, n_bins: int = 20, strategy: str = "quantile", min_count: int = 30
) -> float:
    """Worst per-bin gap, ignoring bins too small to estimate a rate from."""
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    valid = bins["counts"] >= min_count
    if not valid.any():
        return float("nan")
    return float(np.max(np.abs(bins["mean_predicted"][valid] - bins["fraction_positive"][valid])))


def calibration_slope_intercept(y_true, y_prob) -> tuple[float, float]:
    """Cox calibration slope and intercept.

    Fits ``logit(P(y=1)) = intercept + slope * logit(p_hat)``. A well
    calibrated model gives ``(slope, intercept) = (1, 0)``.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")

    p = np.clip(y_prob, EPS, 1 - EPS)
    logit = np.log(p / (1 - p)).reshape(-1, 1)

    # Effectively unregularised: we want the unbiased slope, not a shrunk one.
    # scikit-learn 1.8 deprecated `penalty=None` in favour of a huge C.
    lr = LogisticRegression(C=1e12, solver="lbfgs", max_iter=1000)
    lr.fit(logit, y_true)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def brier_decomposition(
    y_true, y_prob, *, n_bins: int = 20, strategy: str = "quantile"
) -> dict[str, float]:
    """Murphy decomposition: Brier = reliability - resolution + uncertainty.

    * reliability - how far bin predictions sit from bin outcomes (lower better)
    * resolution  - how far bin outcomes sit from the base rate (higher better)
    * uncertainty - the irreducible variance of the outcome itself

    Reporting all three separates "the model is badly calibrated" from "the
    problem is intrinsically hard", which a single Brier score conflates.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    counts, n = bins["counts"], len(y_true)
    base_rate = y_true.mean()
    valid = counts > 0

    weights = counts[valid] / n
    reliability = float(
        np.sum(weights * (bins["mean_predicted"][valid] - bins["fraction_positive"][valid]) ** 2)
    )
    resolution = float(np.sum(weights * (bins["fraction_positive"][valid] - base_rate) ** 2))
    uncertainty = float(base_rate * (1 - base_rate))

    return {
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "brier_reconstructed": reliability - resolution + uncertainty,
    }


def evaluate_calibration(
    y_true,
    y_prob,
    *,
    n_bins: int = 20,
    strategy: str = "quantile",
    label: str = "model",
) -> dict:
    """Full calibration metric block."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    slope, intercept = calibration_slope_intercept(y_true, y_prob)
    clipped = np.clip(y_prob, EPS, 1 - EPS)

    return {
        "label": label,
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, clipped)) if len(np.unique(y_true)) > 1 else float("nan"),
        "ece": expected_calibration_error(y_true, y_prob, n_bins=n_bins, strategy=strategy),
        "mce": maximum_calibration_error(y_true, y_prob, n_bins=n_bins, strategy=strategy),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "mean_predicted": float(y_prob.mean()),
        "observed_rate": float(y_true.mean()),
        # A model can be locally well calibrated yet systematically over- or
        # under-predict in aggregate; this ratio catches that at a glance.
        "predicted_over_observed": float(y_prob.mean() / y_true.mean())
        if y_true.mean() > 0
        else float("nan"),
        "decomposition": brier_decomposition(y_true, y_prob, n_bins=n_bins, strategy=strategy),
    }
