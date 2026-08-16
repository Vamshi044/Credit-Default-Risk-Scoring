"""Phase 9 - fairness audit of the frozen policy, plus a development-only
mitigation experiment.

Two clearly separated parts:

1. **AUDIT** of the frozen Phase 8 system, on the test split. This is
   *reporting* on an immutable model, not selection: nothing is fitted, and no
   Phase 8 number changes.
2. **MITIGATION EXPERIMENT**, on train/valid only. A candidate model without
   CODE_GENDER is fitted and compared on validation. It is NOT evaluated on
   test, because test is spent - a model selected using it would need a fresh
   untouched holdout.

Usage
-----
    python scripts/fairness_audit.py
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

from src.business.cost_model import CostModel, decide_global  # noqa: E402
from src.calibration.calibrator import build_calibrator  # noqa: E402
from src.evaluation.calibration_metrics import evaluate_calibration, reliability_bins  # noqa: E402
from src.evaluation.classification_metrics import evaluate_predictions  # noqa: E402
from src.fairness.fairness_audit import (  # noqa: E402
    bootstrap_disparity,
    disparity_summary,
    group_metrics,
    group_specific_thresholds,
)
from src.models.dataset import as_category, load_matrix, split_mask  # noqa: E402
from src.models.gbdt import LIGHTGBM_GRID, train_lightgbm  # noqa: E402
from src.models.model_registry import load_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("fairness_audit")

PRIMARY = "CODE_GENDER"
SHAP_SAMPLE = 5000
COUNTERFACTUAL_SAMPLE = 10000
COLOURS = {"F": "#E45756", "M": "#4C78A8", "XNA": "#54A24B", "<missing>": "#8C8C8C"}


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("figure -> %s", path.name)


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    target = cfg["data.target"]
    n_jobs = int(cfg["models.lightgbm.n_jobs"])
    figures = Path(cfg["paths.figures"]) / "fairness"
    figures.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    manifest = json.loads((Path(cfg["paths.models"]) / "frozen_manifest.json")
                          .read_text(encoding="utf-8"))
    threshold = float(manifest["policy"]["threshold"])
    feature_columns = manifest["features"]["columns"]
    cost_model = CostModel.from_config(cfg)

    payload = load_model(Path(cfg["paths.models"]) / "calibrated_model.joblib",
                         expected_columns=feature_columns)
    pipeline = payload["model"]

    frame = load_matrix(cfg)
    test_mask = split_mask(frame, "test")
    train_mask = split_mask(frame, "train")
    calib_mask = split_mask(frame, "calib")
    valid_mask = split_mask(frame, "valid")

    X_test = as_category(frame.loc[test_mask], feature_columns).reset_index(drop=True)
    y_test = frame.loc[test_mask, target].to_numpy()
    exposure_test = frame.loc[test_mask, cfg["business.exposure_column"]].to_numpy(dtype="float64")
    gender_test = frame.loc[test_mask, PRIMARY].astype("object").fillna("<missing>").to_numpy()

    p_test = pipeline.predict_proba(X_test)
    logger.info("auditing frozen policy on %s test applicants", f"{len(y_test):,}")

    # ================================================================= AUDIT
    metrics = group_metrics(y_test, p_test, gender_test, threshold,
                            exposure=exposure_test, cost_model=cost_model)
    logger.info("\n%s", metrics[[
        "group", "n", "observed_default_rate", "approval_rate", "mean_predicted_pd",
        "roc_auc", "brier", "ece", "calibration_slope", "tpr_defaults_caught",
        "fpr_good_rejected", "bad_rate_approved", "reliable",
    ]].round(5).to_string(index=False))

    disparity = disparity_summary(metrics)
    reliable_groups = list(metrics.loc[metrics["reliable"], "group"])
    boot = (bootstrap_disparity(y_test, p_test, gender_test, threshold,
                                reliable_groups[0], reliable_groups[1],
                                n_resamples=1000, seed=seed)
            if len(reliable_groups) >= 2 else {})

    # Secondary protected proxies, same treatment.
    secondary = {}
    age_years = (-frame.loc[test_mask, "DAYS_BIRTH"] / 365.25).to_numpy()
    age_band = pd.cut(age_years, bins=[0, 30, 40, 50, 60, 200],
                      labels=["<30", "30-39", "40-49", "50-59", "60+"])
    for name, values in (("AGE_BAND", age_band.astype("object")),
                         ("NAME_FAMILY_STATUS",
                          frame.loc[test_mask, "NAME_FAMILY_STATUS"].to_numpy()),
                         ("NAME_INCOME_TYPE",
                          frame.loc[test_mask, "NAME_INCOME_TYPE"].to_numpy())):
        table = group_metrics(y_test, p_test, values, threshold,
                              exposure=exposure_test, cost_model=cost_model)
        secondary[name] = {"metrics": table.to_dict("records"),
                           "disparity": disparity_summary(table)}

    group_thresholds = group_specific_thresholds(
        y_test, p_test, gender_test, cost_model, exposure_test,
        thresholds=np.linspace(0.005, 0.995, 199))

    # ------------------------------------------------------- SHAP by group
    rng = np.random.default_rng(seed)
    sample_idx = np.sort(rng.choice(len(X_test), min(SHAP_SAMPLE, len(X_test)), replace=False))
    X_sample = X_test.iloc[sample_idx]
    gender_sample = gender_test[sample_idx]

    with timed(logger, "SHAP for the fairness analysis"):
        explainer = shap.TreeExplainer(pipeline.model)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

    gender_col = feature_columns.index(PRIMARY)
    gender_shap = shap_values[:, gender_col]
    shap_by_group = {}
    for value in sorted(pd.unique(gender_sample), key=str):
        mask = gender_sample == value
        if mask.sum() < 30:
            continue
        shap_by_group[str(value)] = {
            "n": int(mask.sum()),
            "mean_abs_shap": float(np.abs(gender_shap[mask]).mean()),
            "mean_signed_shap": float(gender_shap[mask].mean()),
            "median_signed_shap": float(np.median(gender_shap[mask])),
            "p05": float(np.percentile(gender_shap[mask], 5)),
            "p95": float(np.percentile(gender_shap[mask], 95)),
        }

    # Does the model weight other features differently by group?
    per_group_importance = {}
    for value in sorted(pd.unique(gender_sample), key=str):
        mask = gender_sample == value
        if mask.sum() < 200:
            continue
        importance = np.abs(shap_values[mask]).mean(axis=0)
        top = np.argsort(-importance)[:10]
        per_group_importance[str(value)] = [
            {"feature": feature_columns[j], "mean_abs_shap": float(importance[j])} for j in top
        ]

    # ------------------------------------------------- proxy / association
    numeric_test = X_test.select_dtypes(include=[np.number])
    is_female = (gender_test == "F").astype(float)
    associations = []
    for column in numeric_test.columns:
        values = numeric_test[column].to_numpy(dtype="float64")
        ok = ~np.isnan(values)
        if ok.sum() < 1000 or np.std(values[ok]) == 0:
            continue
        r = float(np.corrcoef(values[ok], is_female[ok])[0, 1])
        if np.isfinite(r):
            associations.append({"feature": column, "correlation_with_female": r,
                                 "abs_correlation": abs(r)})
    association_frame = (pd.DataFrame(associations)
                         .sort_values("abs_correlation", ascending=False)
                         .head(25).reset_index(drop=True))
    logger.info("strongest associations with gender:\n%s",
                association_frame.head(10).round(4).to_string(index=False))

    # --------------------------------------------- counterfactual sensitivity
    cf_idx = np.sort(rng.choice(len(X_test), min(COUNTERFACTUAL_SAMPLE, len(X_test)),
                                replace=False))
    X_cf = X_test.iloc[cf_idx].copy()
    original_gender = gender_test[cf_idx]
    p_original = p_test[cf_idx]

    # Flip F <-> M, leave XNA untouched: there is no meaningful counterfactual
    # for an unknown value.
    flipped = np.where(original_gender == "F", "M",
                       np.where(original_gender == "M", "F", original_gender))
    X_cf[PRIMARY] = pd.Categorical(flipped, categories=X_test[PRIMARY].cat.categories)
    p_counterfactual = pipeline.predict_proba(X_cf)

    flippable = np.isin(original_gender, ["F", "M"])
    delta = p_counterfactual[flippable] - p_original[flippable]
    decision_before = p_original[flippable] < threshold
    decision_after = p_counterfactual[flippable] < threshold

    counterfactual = {
        "n_evaluated": int(flippable.sum()),
        "mean_abs_delta_pd": float(np.abs(delta).mean()),
        "median_delta_pd": float(np.median(delta)),
        "p95_abs_delta_pd": float(np.percentile(np.abs(delta), 95)),
        "max_abs_delta_pd": float(np.abs(delta).max()),
        "pct_decision_changed": float((decision_before != decision_after).mean()),
        "pct_crossed_threshold": float((decision_before != decision_after).mean()),
        "n_decision_changed": int((decision_before != decision_after).sum()),
        "mean_delta_f_to_m": float(delta[original_gender[flippable] == "F"].mean()),
        "mean_delta_m_to_f": float(delta[original_gender[flippable] == "M"].mean()),
        "caveat": ("Changing one model input while holding every other feature "
                   "fixed measures the model's sensitivity to that input. It is "
                   "NOT evidence of a real-world causal effect."),
    }
    logger.info("counterfactual: mean |dPD| %.5f, %.3f%% of decisions change",
                counterfactual["mean_abs_delta_pd"],
                100 * counterfactual["pct_decision_changed"])

    # ============================================ MITIGATION (dev data only)
    logger.info("=" * 70)
    logger.info("MITIGATION EXPERIMENT - validation only, test NOT used")

    no_gender_columns = [c for c in feature_columns if c != PRIMARY]
    X_all = as_category(frame, feature_columns)
    y_train = frame.loc[train_mask, target].to_numpy()
    y_calib = frame.loc[calib_mask, target].to_numpy()
    y_valid = frame.loc[valid_mask, target].to_numpy()
    exposure_valid = frame.loc[valid_mask,
                               cfg["business.exposure_column"]].to_numpy(dtype="float64")
    gender_valid = frame.loc[valid_mask, PRIMARY].astype("object").fillna("<missing>").to_numpy()
    params = next(p for p in LIGHTGBM_GRID if p["name"] == "lgb_regularised")

    experiments = {}
    for label, columns in (("A_with_gender", feature_columns),
                           ("B_without_gender", no_gender_columns)):
        with timed(logger, f"fitting {label} ({len(columns)} features)"):
            model, _ = train_lightgbm(
                X_all.loc[train_mask, columns], y_train,
                X_all.loc[calib_mask, columns], y_calib,
                params, seed=seed, n_jobs=n_jobs)
        raw_calib = model.predict_proba(X_all.loc[calib_mask, columns])[:, 1]
        raw_valid = model.predict_proba(X_all.loc[valid_mask, columns])[:, 1]
        calibrator = build_calibrator("beta").fit(raw_calib, y_calib)
        p_valid = calibrator.transform(raw_valid)

        performance = evaluate_predictions(y_valid, p_valid, threshold=threshold)
        calibration = evaluate_calibration(y_valid, p_valid)
        approve = decide_global(p_valid, threshold)
        summary = cost_model.portfolio_summary(approve, y_valid, exposure_valid)
        group_table = group_metrics(y_valid, p_valid, gender_valid, threshold)
        group_disparity = disparity_summary(group_table)

        experiments[label] = {
            "n_features": len(columns),
            "roc_auc": performance["roc_auc"], "pr_auc": performance["pr_auc"],
            "ks": performance["ks"], "brier": calibration["brier"],
            "ece": calibration["ece"],
            "calibration_slope": calibration["calibration_slope"],
            "approval_rate": summary["approval_rate"],
            "bad_rate_approved": summary["bad_rate_approved"],
            "realised_profit_per_1000": summary["profit_per_1000_applications"],
            "group_metrics": group_table.to_dict("records"),
            "approval_disparity_pp": group_disparity.get("approval_rate", {}).get("max_minus_min_pp"),
            "tpr_disparity_pp": group_disparity.get("tpr_defaults_caught", {}).get("max_minus_min_pp"),
            "fpr_disparity_pp": group_disparity.get("fpr_good_rejected", {}).get("max_minus_min_pp"),
            "bad_rate_disparity_pp": group_disparity.get("bad_rate_approved", {}).get("max_minus_min_pp"),
        }
        logger.info("%-18s AUC=%.5f PR=%.5f Brier=%.6f approval-gap=%.2fpp TPR-gap=%.2fpp",
                    label, experiments[label]["roc_auc"], experiments[label]["pr_auc"],
                    experiments[label]["brier"],
                    experiments[label]["approval_disparity_pp"] or float("nan"),
                    experiments[label]["tpr_disparity_pp"] or float("nan"))
        del model
        gc.collect()

    del X_all, frame
    gc.collect()

    # --------------------------------------------------------------- figures
    reliable = metrics[metrics["reliable"]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    x = np.arange(len(reliable))
    colours = [COLOURS.get(g, "#B279A2") for g in reliable["group"]]
    for ax, column, title in (
        (axes[0], "approval_rate", "Approval rate by group"),
        (axes[1], "observed_default_rate", "Observed default rate by group"),
        (axes[2], "bad_rate_approved", "Bad rate in approved book"),
    ):
        ax.bar(x, 100 * reliable[column], color=colours)
        ax.set_xticks(x)
        ax.set_xticklabels(reliable["group"])
        ax.set_ylabel("%")
        ax.set_title(title, fontsize=10)
        for i, v in enumerate(100 * reliable[column]):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    save(fig, figures / "01_rates_by_group.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    for value in reliable["group"]:
        mask = gender_test == value
        ax.hist(p_test[mask], bins=80, density=True, alpha=0.5,
                label=f"{value} (mean {p_test[mask].mean():.4f})",
                color=COLOURS.get(value, "#B279A2"))
    ax.axvline(threshold, ls="--", c="k", lw=1.4, label=f"threshold {threshold}")
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("calibrated P(default)")
    ax.set_title("Predicted PD distribution by group")
    ax.legend(fontsize=8)
    save(fig, figures / "02_pd_distribution_by_group.png")

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for value in reliable["group"]:
        mask = gender_test == value
        bins = reliability_bins(y_test[mask], p_test[mask], n_bins=12, strategy="quantile")
        ok = bins["counts"] > 0
        ax.plot(bins["mean_predicted"][ok], bins["fraction_positive"][ok], "o-",
                color=COLOURS.get(value, "#B279A2"), label=value, ms=4)
    ax.plot([0, 0.5], [0, 0.5], "k--", lw=1, label="perfect")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(0, 0.45)
    ax.set_xlabel("mean predicted PD")
    ax.set_ylabel("observed default rate")
    ax.set_title("Calibration by group (test)")
    ax.legend(fontsize=9)
    save(fig, figures / "03_calibration_by_group.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    width = 0.35
    ax.bar(x - width / 2, 100 * reliable["tpr_defaults_caught"], width,
           label="TPR (defaults caught)", color="#4C78A8")
    ax.bar(x + width / 2, 100 * reliable["fpr_good_rejected"], width,
           label="FPR (good applicants rejected)", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels(reliable["group"])
    ax.set_ylabel("%")
    ax.set_title("Equalised-odds view: TPR and FPR by group")
    ax.legend(fontsize=9)
    save(fig, figures / "04_tpr_fpr_by_group.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for value, stats in shap_by_group.items():
        mask = gender_sample == value
        ax.hist(gender_shap[mask], bins=60, alpha=0.6, label=f"{value} (mean {stats['mean_signed_shap']:+.4f})",
                color=COLOURS.get(value, "#B279A2"))
    ax.axvline(0, c="k", lw=1)
    ax.set_xlabel("SHAP contribution of CODE_GENDER (log-odds)")
    ax.set_title("How CODE_GENDER moves the prediction, by group")
    ax.legend(fontsize=8)
    save(fig, figures / "05_gender_shap_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].hist(delta, bins=80, color="#4C78A8")
    axes[0].axvline(0, c="k", lw=1)
    axes[0].set_xlabel("ΔPD after flipping CODE_GENDER")
    axes[0].set_title(f"Counterfactual ΔPD (n={len(delta):,})")
    axes[1].scatter(p_original[flippable], delta, s=3, alpha=0.15, color="#E45756")
    axes[1].axhline(0, c="k", lw=1)
    axes[1].axvline(threshold, ls="--", c="k", lw=1)
    axes[1].set_xlim(0, 0.6)
    axes[1].set_xlabel("original PD")
    axes[1].set_ylabel("ΔPD")
    axes[1].set_title("Sensitivity is largest near the decision boundary")
    save(fig, figures / "06_counterfactual_delta.png")

    # --------------------------------------------------------------- outputs
    metrics.to_csv(Path(cfg["paths.reports"]) / "fairness_by_gender.csv", index=False)
    association_frame.to_csv(Path(cfg["paths.reports"]) / "gender_associations.csv", index=False)

    write_json({
        "audit_scope": {
            "model": "FROZEN Phase 8 system - not refitted, not modified",
            "manifest_hash": manifest["manifest_hash"],
            "threshold": threshold,
            "evaluated_on": "test split (audit/reporting only)",
            "phase8_results_unchanged": True,
        },
        "primary_attribute": PRIMARY,
        "group_metrics": metrics.to_dict("records"),
        "disparity": disparity,
        "bootstrap_disparity": boot,
        "secondary_attributes": secondary,
        "group_specific_thresholds": group_thresholds.to_dict("records"),
        "shap_by_group": shap_by_group,
        "per_group_top_features": per_group_importance,
        "associations_with_gender": association_frame.to_dict("records"),
        "counterfactual": counterfactual,
        "mitigation_experiments": {
            "protocol": "fitted on train, calibrated on calib, evaluated on VALIDATION. "
                        "Test split NOT used - it was spent in Phase 8.",
            **experiments,
        },
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }, Path(cfg["paths.metrics"]) / "fairness_audit.json")

    logger.info("audit complete in %.1fs", time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
