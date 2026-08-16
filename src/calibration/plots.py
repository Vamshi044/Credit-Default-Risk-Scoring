"""Calibration figures.

Reliability curves are drawn with **quantile** bins rather than uniform ones.
At 8% prevalence a uniform binning puts almost every applicant in the first two
bins and leaves the high-risk bins nearly empty, so the diagram is unreadable
exactly where the lending decision is made.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluation.calibration_metrics import reliability_bins  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

DPI = 130
COLOURS = {"raw": "#8C8C8C", "sigmoid": "#4C78A8", "isotonic": "#E45756", "beta": "#54A24B"}


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("figure -> %s", path.name)


def reliability_comparison(y_true, predictions: dict[str, np.ndarray], out: Path,
                           *, n_bins: int = 20) -> None:
    """All methods on one reliability diagram, plus a zoom on the risky region."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    for name, p in predictions.items():
        bins = reliability_bins(y_true, p, n_bins=n_bins, strategy="quantile")
        valid = bins["counts"] > 0
        colour = COLOURS.get(name, "#B279A2")
        for ax in axes:
            ax.plot(bins["mean_predicted"][valid], bins["fraction_positive"][valid],
                    "o-", ms=4, lw=1.5, color=colour, label=name)

    for ax in axes:
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        ax.set_xlabel("mean predicted probability")
        ax.set_ylabel("observed default rate")
        ax.legend(fontsize=8)

    axes[0].set_title("Reliability (quantile bins, full range)")

    # The zoom is where the lending threshold will sit.
    upper = max(float(np.percentile(list(predictions.values())[0], 99.5)), 0.05)
    axes[1].set_xlim(0, upper)
    axes[1].set_ylim(0, upper)
    axes[1].set_title(f"Zoom on the decision region (0 to {upper:.2f})")
    _save(fig, out)


def per_method_reliability(y_true, predictions: dict[str, np.ndarray], out: Path,
                           *, n_bins: int = 20) -> None:
    """One panel per method, with bin populations shown underneath.

    The population bars are the guard against reading too much into a bin that
    contains 30 applicants.
    """
    n = len(predictions)
    fig, axes = plt.subplots(2, n, figsize=(4.4 * n, 7.2), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1]})

    for i, (name, p) in enumerate(predictions.items()):
        bins = reliability_bins(y_true, p, n_bins=n_bins, strategy="quantile")
        valid = bins["counts"] > 0
        colour = COLOURS.get(name, "#B279A2")

        ax = axes[0][i]
        ax.plot(bins["mean_predicted"][valid], bins["fraction_positive"][valid],
                "o-", ms=4, lw=1.5, color=colour)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        upper = float(np.nanmax(bins["mean_predicted"][valid])) * 1.05
        ax.set_xlim(0, upper)
        ax.set_ylim(0, upper)
        ax.set_title(name)
        ax.set_xlabel("predicted")
        ax.set_ylabel("observed")

        ax2 = axes[1][i]
        ax2.bar(bins["mean_predicted"][valid], bins["counts"][valid],
                width=upper / (n_bins * 1.6), color=colour, alpha=0.7)
        ax2.set_xlim(0, upper)
        ax2.set_xlabel("predicted")
        ax2.set_ylabel("applicants in bin")
        ax2.set_yscale("log")
    _save(fig, out)


def probability_distributions(y_true, predictions: dict[str, np.ndarray], out: Path) -> None:
    """How each mapping reshapes the probability distribution."""
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.2), squeeze=False)
    base_rate = float(np.mean(y_true))

    for ax, (name, p) in zip(axes[0], predictions.items(), strict=False):
        colour = COLOURS.get(name, "#B279A2")
        ax.hist(p, bins=80, color=colour, alpha=0.8)
        ax.axvline(base_rate, ls="--", c="k", lw=1, label=f"base rate {base_rate:.4f}")
        ax.axvline(float(p.mean()), ls=":", c="purple", lw=1.4,
                   label=f"mean {p.mean():.4f}")
        ax.set_yscale("log")
        ax.set_title(f"{name}\nmax={p.max():.3f}  distinct={len(np.unique(p)):,}", fontsize=9)
        ax.set_xlabel("calibrated P(default)")
        ax.legend(fontsize=7)
    _save(fig, out)


def tail_comparison(tails: dict[str, list[dict]], out: Path) -> None:
    """Predicted versus observed default rate in the riskiest slices."""
    fractions = [row["fraction"] for row in next(iter(tails.values()))]
    x = np.arange(len(fractions))
    width = 0.8 / (len(tails) + 1)

    fig, ax = plt.subplots(figsize=(9.5, 5))
    observed = [row["observed_rate"] for row in next(iter(tails.values()))]
    ax.bar(x - 0.4 + width / 2, observed, width, label="observed", color="black", alpha=0.75)

    for i, (name, rows) in enumerate(tails.items(), start=1):
        ax.bar(x - 0.4 + width * (i + 0.5), [r["mean_predicted"] for r in rows], width,
               label=f"{name} predicted", color=COLOURS.get(name, "#B279A2"), alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([f"top {int(f * 100)}%" for f in fractions])
    ax.set_ylabel("default rate")
    ax.set_title("High-risk tail: predicted vs observed (validation)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out)


def isotonic_mapping(raw, calibrated: dict[str, np.ndarray], out: Path) -> None:
    """The fitted mappings themselves, raw probability in against calibrated out.

    Step behaviour in the isotonic curve is visible here directly - a staircase
    with many tiny treads in the tail is the overfitting signature.
    """
    order = np.argsort(raw)
    raw_sorted = raw[order]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, p in calibrated.items():
        if name == "raw":
            continue
        colour = COLOURS.get(name, "#B279A2")
        for ax in axes:
            ax.plot(raw_sorted, p[order], lw=1.4, color=colour, label=name)

    for ax in axes:
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="identity")
        ax.set_xlabel("raw LightGBM probability")
        ax.set_ylabel("calibrated probability")
        ax.legend(fontsize=8)

    axes[0].set_title("Calibration mappings, full range")
    upper = float(np.percentile(raw, 99.5))
    axes[1].set_xlim(0, upper)
    axes[1].set_ylim(0, upper)
    axes[1].set_title(f"Zoom (0 to {upper:.3f})")
    _save(fig, out)
