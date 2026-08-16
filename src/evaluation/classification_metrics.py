"""Discrimination and ranking metrics, in the dialect banks actually use.

Why these and not accuracy
--------------------------
The positive class is ~8% of the population. A model that predicts "no
default" for everyone scores 92% accuracy and is worthless. Accuracy is not
reported anywhere in this project.

* **ROC-AUC** - probability that a randomly chosen defaulter is ranked riskier
  than a randomly chosen non-defaulter. Insensitive to class balance, which is
  both its strength and its weakness: it is optimistic about how useful the
  model is when positives are rare.
* **PR-AUC (average precision)** - the honest counterpart. Its baseline is the
  positive rate itself, so a PR-AUC of 0.20 at 8% prevalence is a 2.5x lift,
  and the number tells you directly what fraction of flagged applicants are
  genuinely bad.
* **KS statistic** - the maximum vertical gap between the cumulative bad and
  good distributions. Credit risk teams quote it constantly; it answers "at
  the best possible cutoff, how cleanly are the two populations separated".
* **Gini** - ``2 * AUC - 1``. Same information as ROC-AUC, different
  convention. Reported because scorecard documentation is written in it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    roc_curve,
)

EPS = 1e-15


def _as_arrays(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs y_prob {y_prob.shape}")
    if y_true.size == 0:
        raise ValueError("empty input")
    unique = set(np.unique(y_true).tolist())
    if not unique.issubset({0, 1}):
        raise ValueError(f"y_true must be binary 0/1, found {sorted(unique)}")
    if np.nanmin(y_prob) < 0.0 or np.nanmax(y_prob) > 1.0:
        raise ValueError("y_prob must lie in [0, 1]")
    return y_true.astype(int), y_prob


def ks_statistic(y_true, y_prob) -> float:
    """Kolmogorov-Smirnov separation between defaulters and non-defaulters.

    Computed from the ROC curve, where ``tpr - fpr`` is exactly the difference
    between the cumulative distributions of the two classes.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def ks_threshold(y_true, y_prob) -> float:
    """The score cutoff at which the KS statistic is attained."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def gini_coefficient(y_true, y_prob) -> float:
    """``2 * AUC - 1``. Ranges from 0 (random) to 1 (perfect ranking)."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(2.0 * roc_auc_score(y_true, y_prob) - 1.0)


def lift_at_k(y_true, y_prob, k: float = 0.10) -> float:
    """Lift in the riskiest ``k`` fraction of the population.

    "If we reject the worst 10% of applicants, how many times the base rate of
    defaults do we catch?" This is how a portfolio manager thinks about a
    cutoff before any economics are introduced.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1]")
    n = max(1, int(round(k * len(y_true))))
    order = np.argsort(-y_prob, kind="mergesort")  # stable: ties keep input order
    top_rate = y_true[order[:n]].mean()
    base_rate = y_true.mean()
    return float(top_rate / base_rate) if base_rate > 0 else float("nan")


def confusion_at_threshold(y_true, y_prob, threshold: float) -> dict[str, int]:
    """Confusion counts using the lending convention.

    A "positive" prediction means *predicted default*, which in the decision
    engine maps to REJECT. So a false positive is a creditworthy applicant we
    turned away, and a false negative is a defaulter we approved.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def rates_at_threshold(y_true, y_prob, threshold: float) -> dict[str, float]:
    """Operational rates at a cutoff, named the way a lender names them."""
    cm = confusion_at_threshold(y_true, y_prob, threshold)
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    n = tn + fp + fn + tp
    approved = tn + fn          # predicted good -> approved
    rejected = tp + fp          # predicted bad  -> rejected

    def _safe(num: float, den: float) -> float:
        return float(num / den) if den > 0 else float("nan")

    return {
        "threshold": float(threshold),
        **{k: float(v) for k, v in cm.items()},
        "approval_rate": _safe(approved, n),
        "rejection_rate": _safe(rejected, n),
        # Bad rate inside the approved book - the number a credit committee
        # asks for first. Defaulters we approved, over everyone we approved.
        "bad_rate_approved": _safe(fn, approved),
        # Of those we rejected, how many would actually have defaulted.
        "precision_rejected": _safe(tp, rejected),
        "recall_defaults_caught": _safe(tp, tp + fn),
        "specificity": _safe(tn, tn + fp),
        "false_positive_rate": _safe(fp, fp + tn),
        "false_negative_rate": _safe(fn, fn + tp),
        "f1": _safe(2 * tp, 2 * tp + fp + fn),
    }


def evaluate_predictions(
    y_true,
    y_prob,
    *,
    threshold: float = 0.5,
    label: str = "model",
) -> dict[str, Any]:
    """Full metric block for one set of predictions."""
    y_true, y_prob = _as_arrays(y_true, y_prob)
    single_class = len(np.unique(y_true)) < 2

    clipped = np.clip(y_prob, EPS, 1 - EPS)
    return {
        "label": label,
        "n_samples": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "positive_rate": float(y_true.mean()),
        "roc_auc": float("nan") if single_class else float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float("nan") if single_class else float(average_precision_score(y_true, y_prob)),
        "ks": ks_statistic(y_true, y_prob),
        "ks_threshold": ks_threshold(y_true, y_prob),
        "gini": gini_coefficient(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float("nan") if single_class else float(log_loss(y_true, clipped)),
        "lift_at_5pct": lift_at_k(y_true, y_prob, 0.05),
        "lift_at_10pct": lift_at_k(y_true, y_prob, 0.10),
        "lift_at_20pct": lift_at_k(y_true, y_prob, 0.20),
        "at_threshold": rates_at_threshold(y_true, y_prob, threshold),
    }


def comparison_table(results: list[dict[str, Any]]) -> str:
    """Render metric blocks as a markdown table for the report."""
    header = (
        "| Model | ROC-AUC | PR-AUC | KS | Gini | Brier | Log Loss | Lift@10% |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    rows = "".join(
        "| {label} | {roc_auc:.4f} | {pr_auc:.4f} | {ks:.4f} | {gini:.4f} | "
        "{brier:.5f} | {log_loss:.5f} | {lift_at_10pct:.2f} |\n".format(**r)
        for r in results
    )
    return header + rows
