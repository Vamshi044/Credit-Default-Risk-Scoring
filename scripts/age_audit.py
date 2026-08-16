"""Phase 10 step 2 - age fairness audit of the FROZEN Phase 8 system.

Reporting only. The frozen model is not refitted or modified, and the Phase 8
test results are unchanged. Evaluated on the Phase 8 test split for
consistency with the Phase 9 gender audit.

Age bands
---------
``<25, 25-34, 35-44, 45-54, 55-64, 65+``

Chosen before looking at any outcome, on two grounds: they are conventional
life-stage bands used in consumer-credit reporting, and they are wide enough
that every band clears the 500-applicant reliability floor. They were not
adjusted after seeing the results - a note that matters, because age bands are
easy to gerrymander into whatever conclusion is wanted.

Usage
-----
    python scripts/age_audit.py
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.business.cost_model import CostModel  # noqa: E402
from src.fairness.fairness_audit import (  # noqa: E402
    bootstrap_disparity,
    disparity_summary,
    group_metrics,
)
from src.models.dataset import as_category, load_matrix, split_mask  # noqa: E402
from src.models.model_registry import load_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("age_audit")

AGE_BINS = [0, 25, 35, 45, 55, 65, 200]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
DIRECT_AGE_FEATURES = ["DAYS_BIRTH", "APP_AGE_YEARS"]
SHAP_SAMPLE = 5000
COUNTERFACTUAL_SAMPLE = 10000
AGE_SHIFT_YEARS = 10


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    target = cfg["data.target"]
    figures = Path(cfg["paths.figures"]) / "fairness"
    figures.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    manifest = json.loads((Path(cfg["paths.models"]) / "frozen_manifest.json")
                          .read_text(encoding="utf-8"))
    threshold = float(manifest["policy"]["threshold"])
    feature_columns = manifest["features"]["columns"]
    cost_model = CostModel.from_config(cfg)

    pipeline = load_model(Path(cfg["paths.models"]) / "calibrated_model.joblib",
                          expected_columns=feature_columns)["model"]

    frame = load_matrix(cfg)
    test_mask = split_mask(frame, "test")
    X_test = as_category(frame.loc[test_mask], feature_columns).reset_index(drop=True)
    y_test = frame.loc[test_mask, target].to_numpy()
    exposure = frame.loc[test_mask, cfg["business.exposure_column"]].to_numpy(dtype="float64")
    age_years = (-frame.loc[test_mask, "DAYS_BIRTH"] / 365.25).to_numpy()
    del frame
    gc.collect()

    p_test = pipeline.predict_proba(X_test)
    bands = pd.cut(age_years, bins=AGE_BINS, labels=AGE_LABELS).astype("object")

    logger.info("age: min %.1f, median %.1f, max %.1f", age_years.min(),
                np.median(age_years), age_years.max())

    # ------------------------------------------------------------- metrics
    metrics = group_metrics(y_test, p_test, bands, threshold,
                            exposure=exposure, cost_model=cost_model)
    logger.info("\n%s", metrics[[
        "group", "n", "n_defaults", "observed_default_rate", "approval_rate",
        "mean_predicted_pd", "median_predicted_pd", "bad_rate_approved",
        "tpr_defaults_caught", "fpr_good_rejected", "ppv_precision_of_rejection",
        "brier", "ece", "calibration_slope", "calibration_intercept", "reliable",
    ]].round(5).to_string(index=False))

    disparity = disparity_summary(metrics)
    reliable = [g for g in AGE_LABELS if g in set(metrics.loc[metrics["reliable"], "group"])]
    boot = bootstrap_disparity(y_test, p_test, bands, threshold,
                               reliable[0], reliable[-1],
                               n_resamples=1000, seed=seed) if len(reliable) >= 2 else {}

    # ---------------------------------------------------------------- SHAP
    rng = np.random.default_rng(seed)
    sample_idx = np.sort(rng.choice(len(X_test), min(SHAP_SAMPLE, len(X_test)), replace=False))
    X_sample = X_test.iloc[sample_idx]
    bands_sample = bands[sample_idx]

    with timed(logger, "SHAP for the age analysis"):
        explainer = shap.TreeExplainer(pipeline.model)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    ranking = np.argsort(-mean_abs)
    age_shap = {}
    for feature in DIRECT_AGE_FEATURES:
        if feature not in feature_columns:
            continue
        j = feature_columns.index(feature)
        age_shap[feature] = {
            "rank": int(np.where(ranking == j)[0][0]) + 1,
            "mean_abs_shap": float(mean_abs[j]),
            "directly_used": bool(mean_abs[j] > 0),
            "by_band": {
                str(b): {
                    "n": int((bands_sample == b).sum()),
                    "mean_signed_shap": float(shap_values[bands_sample == b, j].mean()),
                    "median_signed_shap": float(np.median(shap_values[bands_sample == b, j])),
                }
                for b in AGE_LABELS if (bands_sample == b).sum() >= 30
            },
        }
        signed = [v["mean_signed_shap"] for v in age_shap[feature]["by_band"].values()]
        # Monotone means risk attribution falls steadily with age, which is what
        # the observed default rates would suggest.
        age_shap[feature]["monotonic_decreasing"] = bool(
            all(signed[i] >= signed[i + 1] for i in range(len(signed) - 1)))
        age_shap[feature]["monotonic_increasing"] = bool(
            all(signed[i] <= signed[i + 1] for i in range(len(signed) - 1)))

    # Interaction proxy: which features' attributions vary most across bands.
    interactions = []
    for j, feature in enumerate(feature_columns):
        per_band = [shap_values[bands_sample == b, j].mean()
                    for b in AGE_LABELS if (bands_sample == b).sum() >= 100]
        if len(per_band) >= 3:
            interactions.append({"feature": feature,
                                 "shap_range_across_age_bands": float(max(per_band) - min(per_band))})
    interaction_frame = (pd.DataFrame(interactions)
                         .sort_values("shap_range_across_age_bands", ascending=False)
                         .head(15).reset_index(drop=True))

    # ------------------------------------------------------ counterfactual
    cf_idx = np.sort(rng.choice(len(X_test), min(COUNTERFACTUAL_SAMPLE, len(X_test)),
                                replace=False))
    X_cf = X_test.iloc[cf_idx].copy()
    p_original = p_test[cf_idx]

    # DAYS_BIRTH and APP_AGE_YEARS are the same quantity in different units, so
    # both are shifted together. Derived ratios such as APP_EMPLOYED_TO_AGE are
    # deliberately left fixed: this isolates the DIRECT age channel, at the cost
    # of an internally inconsistent applicant. Stated rather than hidden.
    for feature in DIRECT_AGE_FEATURES:
        if feature == "DAYS_BIRTH":
            X_cf[feature] = X_cf[feature] - AGE_SHIFT_YEARS * 365.25
        elif feature == "APP_AGE_YEARS":
            X_cf[feature] = X_cf[feature] + AGE_SHIFT_YEARS

    p_counterfactual = pipeline.predict_proba(X_cf)
    delta = p_counterfactual - p_original
    before = p_original < threshold
    after = p_counterfactual < threshold

    counterfactual = {
        "perturbation": f"age increased by {AGE_SHIFT_YEARS} years "
                        f"(DAYS_BIRTH and APP_AGE_YEARS shifted together)",
        "derived_features_held_fixed": ["APP_EMPLOYED_TO_AGE"],
        "n_evaluated": int(len(delta)),
        "mean_abs_delta_pd": float(np.abs(delta).mean()),
        "median_abs_delta_pd": float(np.median(np.abs(delta))),
        "median_delta_pd": float(np.median(delta)),
        "p95_abs_delta_pd": float(np.percentile(np.abs(delta), 95)),
        "max_abs_delta_pd": float(np.abs(delta).max()),
        "pct_decision_changed": float((before != after).mean()),
        "n_decision_changed": int((before != after).sum()),
        "caveat": ("Model sensitivity to an input, not causal evidence. The "
                   "counterfactual applicant is ten years older with an otherwise "
                   "identical financial profile, which no real person is."),
    }
    logger.info("age counterfactual (+%d years): mean |dPD| %.5f, %.3f%% of decisions change",
                AGE_SHIFT_YEARS, counterfactual["mean_abs_delta_pd"],
                100 * counterfactual["pct_decision_changed"])

    # -------------------------------------------------------------- figures
    ok = metrics[metrics["reliable"]].set_index("group").reindex(reliable).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    x = np.arange(len(ok))
    for ax, column, title in (
        (axes[0], "approval_rate", "Approval rate by age band"),
        (axes[1], "observed_default_rate", "Observed default rate by age band"),
        (axes[2], "tpr_defaults_caught", "TPR (defaults caught) by age band"),
    ):
        ax.bar(x, 100 * ok[column], color="#4C78A8")
        ax.set_xticks(x)
        ax.set_xticklabels(ok["group"], rotation=20)
        ax.set_ylabel("%")
        ax.set_title(title, fontsize=10)
        for i, v in enumerate(100 * ok[column]):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "07_age_bands.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(delta, bins=80, color="#54A24B")
    ax.axvline(0, c="k", lw=1)
    ax.set_xlabel(f"ΔPD after adding {AGE_SHIFT_YEARS} years")
    ax.set_title(f"Age counterfactual sensitivity (n={len(delta):,})")
    fig.tight_layout()
    fig.savefig(figures / "08_age_counterfactual.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("figures written")

    metrics.to_csv(Path(cfg["paths.reports"]) / "fairness_by_age.csv", index=False)
    write_json({
        "audit_scope": {
            "model": "FROZEN Phase 8 system - reporting only, not refitted",
            "manifest_hash": manifest["manifest_hash"],
            "evaluated_on": "Phase 8 test split",
            "phase8_results_unchanged": True,
        },
        "age_bands": {"bins": AGE_BINS, "labels": AGE_LABELS,
                      "rationale": "conventional life-stage bands, fixed before "
                                   "any outcome was inspected, all above the "
                                   "500-applicant reliability floor"},
        "age_distribution": {
            "min": float(age_years.min()), "p25": float(np.percentile(age_years, 25)),
            "median": float(np.median(age_years)),
            "p75": float(np.percentile(age_years, 75)), "max": float(age_years.max()),
            "mean": float(age_years.mean()),
        },
        "group_metrics": metrics.to_dict("records"),
        "disparity": disparity,
        "bootstrap_disparity": boot,
        "shap": age_shap,
        "age_interactions_top15": interaction_frame.to_dict("records"),
        "counterfactual": counterfactual,
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }, Path(cfg["paths.metrics"]) / "age_audit.json")

    logger.info("age audit complete in %.1fs", time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
