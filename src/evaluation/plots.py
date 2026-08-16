"""Comparison figures for the model benchmark.

At 8% prevalence the ROC curve flatters every model - the false-positive rate
is diluted by a large negative class - so the precision-recall curve is drawn
alongside it with the prevalence baseline marked, and the score-distribution
panel is included because it is what reveals whether a model's probabilities
are usable before any calibration is attempted.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)

DPI = 130
COLOURS = ["#4C78A8", "#E45756", "#54A24B", "#B279A2", "#EECA3B", "#8C8C8C"]


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("figure -> %s", path.name)


def roc_and_pr_curves(results: dict[str, tuple[np.ndarray, np.ndarray]], out: Path) -> None:
    """ROC and PR curves for every model on one pair of axes.

    ``results`` maps a label to ``(y_true, y_prob)``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for i, (label, (y_true, y_prob)) in enumerate(results.items()):
        colour = COLOURS[i % len(COLOURS)]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        axes[0].plot(fpr, tpr, color=colour, lw=1.6,
                     label=f"{label} (AUC {roc_auc_score(y_true, y_prob):.4f})")

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        axes[1].plot(recall, precision, color=colour, lw=1.6,
                     label=f"{label} (AP {average_precision_score(y_true, y_prob):.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="random")
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].set_title("ROC")
    axes[0].legend(fontsize=8, loc="lower right")

    prevalence = float(np.mean(next(iter(results.values()))[0]))
    axes[1].axhline(prevalence, ls="--", c="k", lw=1,
                    label=f"prevalence {prevalence:.4f}")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-Recall (the honest view at 8% prevalence)")
    axes[1].legend(fontsize=8, loc="upper right")
    _save(fig, out)


def score_distributions(results: dict[str, tuple[np.ndarray, np.ndarray]], out: Path) -> None:
    """Predicted-probability distributions, split by outcome.

    What to look for: probabilities piled against 0 and 1 (over-confidence),
    a distribution collapsed into a narrow band (under-confidence, common with
    heavy regularisation), and whether the mean prediction sits near the true
    base rate. Class weighting in particular inflates the whole distribution,
    which shows up here long before a reliability curve is drawn.
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False)

    for ax, (label, (y_true, y_prob)) in zip(axes[0], results.items(), strict=False):
        for outcome, colour, name in ((0, COLOURS[0], "repaid"), (1, COLOURS[1], "default")):
            ax.hist(y_prob[y_true == outcome], bins=60, density=True,
                    alpha=0.55, color=colour, label=name)
        ax.axvline(float(np.mean(y_true)), ls="--", c="k", lw=1, label="base rate")
        ax.axvline(float(np.mean(y_prob)), ls=":", c="purple", lw=1.4, label="mean prediction")
        ax.set_title(f"{label}\nmean={np.mean(y_prob):.4f}  max={np.max(y_prob):.3f}", fontsize=9)
        ax.set_xlabel("predicted probability of default")
        ax.legend(fontsize=7)
    _save(fig, out)


def confusion_matrices(
    results: dict[str, tuple[np.ndarray, np.ndarray]], threshold: float, out: Path
) -> None:
    """Confusion matrices at a shared development threshold.

    This threshold is a reporting convention for Phase 5 only. The lending
    threshold is chosen later, on validation, against the cost model.
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 3.8), squeeze=False)

    for ax, (label, (y_true, y_prob)) in zip(axes[0], results.items(), strict=False):
        cm = confusion_matrix(y_true, (y_prob >= threshold).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
        ax.set_xticks([0, 1], ["approve", "reject"])
        ax.set_yticks([0, 1], ["repaid", "default"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(f"{label} @ {threshold:.3f}", fontsize=9)
    _save(fig, out)


def seed_stability(table, out: Path) -> None:
    """Per-seed ROC-AUC and PR-AUC, so spread is visible rather than asserted."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    labels = table["model"].unique().tolist()
    for i, metric in enumerate(("roc_auc", "pr_auc")):
        for j, label in enumerate(labels):
            values = table.loc[table["model"] == label, metric].to_numpy()
            axes[i].scatter([j] * len(values), values, s=45,
                            color=COLOURS[j % len(COLOURS)], zorder=3)
            axes[i].hlines(values.mean(), j - 0.22, j + 0.22,
                           color=COLOURS[j % len(COLOURS)], lw=2)
        axes[i].set_xticks(range(len(labels)))
        axes[i].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        axes[i].set_ylabel(metric)
        axes[i].set_title(f"{metric} across seeds (bar = mean)")
        axes[i].grid(axis="y", alpha=0.3)
    _save(fig, out)
