"""Figures for the decision policy."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

DPI = 130
BLUE, RED, GREEN, GREY = "#4C78A8", "#E45756", "#54A24B", "#8C8C8C"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("figure -> %s", path.name)


def profit_curves(curve, chosen_threshold: float, out: Path) -> None:
    """Profit, approval rate and approved bad rate against the cutoff."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    t = curve["threshold"]

    axes[0].plot(t, curve["profit_per_1000_applications"], color=BLUE, lw=1.8)
    axes[0].axvline(chosen_threshold, ls="--", c="k", lw=1.2,
                    label=f"selected {chosen_threshold:.4f}")
    axes[0].axhline(0, c=GREY, lw=0.8)
    best = curve.loc[curve["total_profit"].idxmax()]
    axes[0].plot(best["threshold"], best["profit_per_1000_applications"], "o",
                 color=RED, ms=8, label="realised maximum")
    axes[0].set_xlabel("threshold: approve if P(default) < t")
    axes[0].set_ylabel("realised profit per 1,000 applications (MU)")
    axes[0].set_title("Profit vs threshold")
    axes[0].legend(fontsize=8)

    axes[1].plot(t, 100 * curve["approval_rate"], color=GREEN, lw=1.8)
    axes[1].axvline(chosen_threshold, ls="--", c="k", lw=1.2)
    axes[1].set_xlabel("threshold")
    axes[1].set_ylabel("approval rate %")
    axes[1].set_title("Approval rate vs threshold")

    axes[2].plot(t, 100 * curve["bad_rate_approved"], color=RED, lw=1.8)
    axes[2].axvline(chosen_threshold, ls="--", c="k", lw=1.2)
    axes[2].set_xlabel("threshold")
    axes[2].set_ylabel("default rate in approved book %")
    axes[2].set_title("Approved bad rate vs threshold")
    _save(fig, out)


def policy_comparison(reports: list[dict], out: Path) -> None:
    """Profit, approval rate and approved bad rate for every policy."""
    labels = [r["policy"] for r in reports]
    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))

    for ax, key, title, colour in (
        (axes[0], "realised_profit_per_1000", "Realised profit / 1,000 apps (MU)", BLUE),
        (axes[1], "approval_rate", "Approval rate", GREEN),
        (axes[2], "bad_rate_approved", "Bad rate in approved book", RED),
    ):
        values = [r[key] if r[key] == r[key] else 0.0 for r in reports]
        ax.barh(y, values, color=colour, alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.axvline(0, c="k", lw=0.8)
    _save(fig, out)


def sensitivity_heatmap(matrix, x_values, y_values, x_label, y_label, title, out: Path,
                        *, fmt: str = "{:.3f}") -> None:
    """Optimal threshold across a grid of two economic assumptions."""
    fig, ax = plt.subplots(figsize=(8.5, 6))
    im = ax.imshow(matrix, cmap="viridis", aspect="auto", origin="lower")

    ax.set_xticks(range(len(x_values)))
    ax.set_xticklabels([f"{v:g}" for v in x_values])
    ax.set_yticks(range(len(y_values)))
    ax.set_yticklabels([f"{v:g}" for v in y_values])
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)

    for i in range(len(y_values)):
        for j in range(len(x_values)):
            value = matrix[i][j]
            ax.text(j, i, fmt.format(value), ha="center", va="center",
                    color="white" if value < np.nanmax(matrix) * 0.6 else "black",
                    fontsize=8)
    fig.colorbar(im, ax=ax)
    _save(fig, out)


def threshold_distribution(p_star, global_threshold: float, out: Path) -> None:
    """Applicant-specific cutoffs against the single global one."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(p_star, bins=80, color=BLUE, alpha=0.85)
    ax.axvline(global_threshold, ls="--", c=RED, lw=1.8,
               label=f"global threshold {global_threshold:.4f}")
    ax.axvline(float(np.median(p_star)), ls=":", c="k", lw=1.5,
               label=f"median applicant p* {np.median(p_star):.4f}")
    ax.set_xlabel("applicant-specific break-even probability p*(E)")
    ax.set_ylabel("applicants")
    ax.set_title("Break-even cutoff varies with loan size")
    ax.legend(fontsize=8)
    _save(fig, out)


def decision_flow(p_values, thresholds, decisions, out: Path, *, sample: int = 4000) -> None:
    """Calibrated probability against the applicant's own economic cutoff.

    Everything below the diagonal is approved. Making the boundary a line
    rather than a point is the whole difference between the two policies.
    """
    rng = np.random.default_rng(0)
    n = len(p_values)
    idx = rng.choice(n, size=min(sample, n), replace=False)

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    approved = decisions[idx]
    ax.scatter(p_values[idx][approved], thresholds[idx][approved], s=6, alpha=0.35,
               color=GREEN, label="APPROVE")
    ax.scatter(p_values[idx][~approved], thresholds[idx][~approved], s=6, alpha=0.35,
               color=RED, label="REJECT")

    upper = float(np.percentile(np.concatenate([p_values, thresholds]), 99.5))
    ax.plot([0, upper], [0, upper], "k--", lw=1.4, label="p = p*(E)  break-even")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("calibrated P(default)")
    ax.set_ylabel("applicant break-even threshold p*(E)")
    ax.set_title("Decision boundary: approve when P(default) < p*(exposure)")
    ax.legend(fontsize=9)
    _save(fig, out)
