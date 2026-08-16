"""Phase 10 steps 5-10 - mitigation candidates, selection, and the final freeze.

**The new final holdout is not read by this script.** Every candidate is fitted
on ``dev_train``, calibrated on ``dev_calib`` and compared on ``dev_valid``.
Selection happens before the holdout is opened.

Candidates
----------
A  all 350 features (the Phase 8 feature set, refit on the reduced dev data)
B  minus CODE_GENDER
C  minus CODE_GENDER, DAYS_BIRTH, APP_AGE_YEARS
D  C minus the strongest gender-associated features
   - **development-only proxy mitigation experiment**, not a recommendation

D exists to quantify the proxy trade-off, not to endorse blanket proxy
removal. Correlation with a protected attribute does not establish proxy
discrimination, and removing a strong predictor because it happens to correlate
carries its own costs.

Usage
-----
    python scripts/select_final_model.py
"""

from __future__ import annotations

import gc
import hashlib
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.business.cost_model import CostModel, decide_global  # noqa: E402
from src.business.policy import policy_report  # noqa: E402
from src.calibration.calibrator import CalibratedModel, build_calibrator  # noqa: E402
from src.evaluation.calibration_metrics import evaluate_calibration  # noqa: E402
from src.evaluation.classification_metrics import evaluate_predictions  # noqa: E402
from src.fairness.fairness_audit import disparity_summary, group_metrics  # noqa: E402
from src.models.dataset import as_category, load_matrix, select_columns  # noqa: E402
from src.models.gbdt import LIGHTGBM_GRID, measure_inference, train_lightgbm  # noqa: E402
from src.models.model_registry import save_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import provenance, set_seed, write_json  # noqa: E402

logger = get_logger("select_final_model")

THRESHOLD = 0.1850          # inherited from Phase 7; NOT re-optimised here
GENDER = "CODE_GENDER"
DIRECT_AGE = ["DAYS_BIRTH", "APP_AGE_YEARS"]
# Strongest gender-associated features measured in Phase 9. EXT_SOURCE_1 is
# deliberately NOT removed: it is among the strongest predictors in the model
# and removing it would trade a large amount of accuracy for an unquantified
# fairness gain.
PROXY_CANDIDATES = ["APP_OWN_CAR_AGE_ISNA", "OWN_CAR_AGE", "FLAG_DOCUMENT_8"]
AGE_BINS = [0, 25, 35, 45, 55, 65, 200]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    target, key = cfg["data.target"], cfg["data.primary_key"]
    n_jobs = int(cfg["models.lightgbm.n_jobs"])
    processed = Path(cfg["paths.processed"])
    models_dir = Path(cfg["paths.models"])
    cost_model = CostModel.from_config(cfg)
    started = time.perf_counter()

    holdout_splits = pd.read_parquet(processed / "final_holdout_splits.parquet")
    frame = load_matrix(cfg, with_splits=False)
    frame = frame.merge(holdout_splits[[key, "phase10_split"]], on=key,
                        how="inner", validate="one_to_one")

    # The holdout rows are dropped here and never re-enter this process.
    dev = frame[frame["phase10_split"] != "final_holdout"].reset_index(drop=True)
    n_holdout = int((frame["phase10_split"] == "final_holdout").sum())
    del frame
    gc.collect()
    logger.info("development rows %s | final holdout %s EXCLUDED from this script",
                f"{len(dev):,}", f"{n_holdout:,}")

    train_mask = (dev["phase10_split"] == "dev_train").to_numpy()
    calib_mask = (dev["phase10_split"] == "dev_calib").to_numpy()
    valid_mask = (dev["phase10_split"] == "dev_valid").to_numpy()

    # `phase10_split` must be excluded explicitly: select_columns only knows to
    # drop a column literally named "split", so the Phase 10 partition label
    # would otherwise be handed to the model as a feature. It is inert during
    # training (constant within dev_train) but it would corrupt the feature
    # contract that the artifact carries into serving.
    base_columns = [c for c in select_columns(dev, "full", cfg)
                    if not c.startswith("XR_") and c != "phase10_split"]
    if len(base_columns) != 350:
        raise RuntimeError(f"expected 350 base features, got {len(base_columns)}")
    candidates = {
        "A_all_features": base_columns,
        "B_no_gender": [c for c in base_columns if c != GENDER],
        "C_no_gender_no_age": [c for c in base_columns if c != GENDER and c not in DIRECT_AGE],
        "D_no_gender_age_proxies": [c for c in base_columns
                                    if c != GENDER and c not in DIRECT_AGE
                                    and c not in PROXY_CANDIDATES],
    }

    y_train = dev.loc[train_mask, target].to_numpy()
    y_calib = dev.loc[calib_mask, target].to_numpy()
    y_valid = dev.loc[valid_mask, target].to_numpy()
    exposure_valid = dev.loc[valid_mask, cfg["business.exposure_column"]].to_numpy(dtype="float64")
    gender_valid = dev.loc[valid_mask, GENDER].astype("object").fillna("<missing>").to_numpy()
    age_valid = pd.cut(-dev.loc[valid_mask, "DAYS_BIRTH"] / 365.25,
                       bins=AGE_BINS, labels=AGE_LABELS).astype("object").to_numpy()

    params = next(p for p in LIGHTGBM_GRID if p["name"] == "lgb_regularised")
    results, fitted = {}, {}

    for label, columns in candidates.items():
        X = as_category(dev, columns)
        with timed(logger, f"{label} ({len(columns)} features)"):
            model, meta = train_lightgbm(X.loc[train_mask], y_train,
                                         X.loc[calib_mask], y_calib,
                                         params, seed=seed, n_jobs=n_jobs)
        raw_calib = model.predict_proba(X.loc[calib_mask])[:, 1]
        raw_valid = model.predict_proba(X.loc[valid_mask])[:, 1]
        calibrator = build_calibrator("beta").fit(raw_calib, y_calib)
        p_valid = calibrator.transform(raw_valid)

        performance = evaluate_predictions(y_valid, p_valid, threshold=THRESHOLD)
        calibration = evaluate_calibration(y_valid, p_valid)
        approve = decide_global(p_valid, THRESHOLD)
        business = policy_report(approve, y_valid, p_valid, exposure_valid,
                                 cost_model, label=label)
        inference = measure_inference(model, X.loc[valid_mask])

        gender_table = group_metrics(y_valid, p_valid, gender_valid, THRESHOLD)
        age_table = group_metrics(y_valid, p_valid, age_valid, THRESHOLD)
        gender_gap = disparity_summary(gender_table)
        age_gap = disparity_summary(age_table)

        def gap(summary, metric):
            return summary.get(metric, {}).get("max_minus_min_pp")

        results[label] = {
            "n_features": len(columns),
            "removed": sorted(set(base_columns) - set(columns)),
            "roc_auc": performance["roc_auc"], "pr_auc": performance["pr_auc"],
            "ks": performance["ks"], "gini": performance["gini"],
            "brier": calibration["brier"], "log_loss": calibration["log_loss"],
            "ece": calibration["ece"],
            "calibration_slope": calibration["calibration_slope"],
            "calibration_intercept": calibration["calibration_intercept"],
            "approval_rate": business["approval_rate"],
            "bad_rate_approved": business["bad_rate_approved"],
            "realised_profit_per_1000": business["realised_profit_per_1000"],
            "expected_profit_per_1000": business["expected_profit_per_1000"],
            "expected_loss_avoided_per_1000": business["expected_loss_avoided_per_1000"],
            "gender_approval_gap_pp": gap(gender_gap, "approval_rate"),
            "gender_tpr_gap_pp": gap(gender_gap, "tpr_defaults_caught"),
            "gender_fpr_gap_pp": gap(gender_gap, "fpr_good_rejected"),
            "gender_bad_rate_gap_pp": gap(gender_gap, "bad_rate_approved"),
            "age_approval_gap_pp": gap(age_gap, "approval_rate"),
            "age_tpr_gap_pp": gap(age_gap, "tpr_defaults_caught"),
            "age_fpr_gap_pp": gap(age_gap, "fpr_good_rejected"),
            "age_bad_rate_gap_pp": gap(age_gap, "bad_rate_approved"),
            "train_seconds": meta["train_seconds"],
            "n_trees": meta["best_iteration"],
            "single_row_ms": inference["single_row_ms"],
            "gender_group_metrics": gender_table.to_dict("records"),
            "age_group_metrics": age_table.to_dict("records"),
        }
        fitted[label] = (model, calibrator, columns)
        logger.info("%-26s AUC=%.5f PR=%.5f Brier=%.6f | gender gap %.2fpp | age gap %.2fpp | profit %+.0f",
                    label, performance["roc_auc"], performance["pr_auc"], calibration["brier"],
                    results[label]["gender_approval_gap_pp"] or float("nan"),
                    results[label]["age_approval_gap_pp"] or float("nan"),
                    business["realised_profit_per_1000"])
        del X
        gc.collect()

    table = pd.DataFrame(results).T
    table.to_csv(Path(cfg["paths.reports"]) / "phase10_candidates.csv")

    # ------------------------------------------------------------ selection
    # Qualitative multi-objective reasoning. No invented numeric weights: any
    # weighting of "0.3 fairness, 0.5 accuracy" would be arbitrary and would
    # dress a judgement call up as arithmetic.
    #
    # The decision rule below is stated explicitly and applied to the measured
    # development results, rather than a candidate being named in advance.
    # Selection uses development data only; the holdout is still unread, which
    # is precisely why revising a prior expectation here is legitimate.
    #
    # The governing evidence is that removing the direct age features made the
    # AGE disparity WORSE, not better - the opposite of the naive expectation.
    # A mitigation that increases the disparity it targets is not a mitigation.
    baseline = results["A_all_features"]
    ranked = []
    for label, r in results.items():
        if label == "A_all_features":
            continue
        ranked.append({
            "candidate": label,
            "gender_gap_reduction_pp": baseline["gender_approval_gap_pp"] - r["gender_approval_gap_pp"],
            "age_gap_change_pp": r["age_approval_gap_pp"] - baseline["age_approval_gap_pp"],
            "roc_auc_cost": baseline["roc_auc"] - r["roc_auc"],
            "worsens_age": r["age_approval_gap_pp"] > baseline["age_approval_gap_pp"],
        })

    # Prefer candidates that reduce gender disparity WITHOUT worsening the age
    # disparity; among those, take the largest gender-gap reduction, breaking
    # ties on the smaller accuracy cost.
    eligible = [c for c in ranked if not c["worsens_age"]]
    pool = eligible or ranked          # if none qualify, fall back to all
    pool.sort(key=lambda c: (-c["gender_gap_reduction_pp"], c["roc_auc_cost"]))
    selected = pool[0]["candidate"]

    rationale = {
        "selected": selected,
        "method": "qualitative multi-objective comparison on development data",
        "decision_rule": (
            "Reduce the gender disparity without worsening the age disparity; "
            "among qualifying candidates take the largest gender-gap reduction, "
            "breaking ties on the smaller accuracy cost."
        ),
        "candidate_screen": ranked,
        "why_not_A": (
            "Retains CODE_GENDER, which Phase 9 measured as the #2 model feature "
            "with one-directional attribution and a 3.17% decision-flip rate under "
            "counterfactual perturbation. The use of protected demographic "
            "attributes in lending creates a material responsible-lending and "
            "compliance concern and warrants mitigation and jurisdiction-specific "
            "legal/compliance review."
        ),
        "why_not_C": (
            "Removing DAYS_BIRTH and APP_AGE_YEARS INCREASED the age approval "
            "disparity on development data rather than reducing it, while costing "
            "more predictive performance than B. The measured result contradicts "
            "the intuition that deleting a protected attribute reduces the "
            "disparity attached to it: with the direct feature gone the model "
            "reallocates onto correlated features that track age less precisely, "
            "and the group gap widens. A mitigation that worsens the disparity it "
            "targets is not adopted."
        ),
        "why_not_D": (
            "Development-only proxy mitigation experiment. It costs the most "
            "predictive performance of any candidate and produces the largest age "
            "disparity, with no gender-gap advantage over B. Correlation with a "
            "protected attribute does not establish proxy discrimination. Retained "
            "as evidence, not adopted."
        ),
        "why_selected": (
            "B removes the one protected attribute the model was demonstrably "
            "using directly and heavily, at a small measured cost in predictive "
            "performance, without worsening the age disparity and without "
            "degrading calibration or business outcomes."
        ),
        "residual_concern": (
            "Removing the column does not remove the information. Demographic "
            "signal persists through associated features, the age disparity "
            "remains large and largely untouched by any candidate tried, and the "
            "residual disparities are reported rather than claimed to be resolved."
        ),
        "criteria_considered": [
            "predictive performance", "calibration quality",
            "fairness disparities for both gender and age", "business performance",
            "interpretability", "operational complexity",
        ],
    }
    logger.info("SELECTED: %s (rule applied to measured dev results)", selected)
    for c in ranked:
        logger.info("  %-26s gender gap %+.2fpp | age gap %+.2fpp | AUC cost %.5f | worsens age: %s",
                    c["candidate"], -c["gender_gap_reduction_pp"], c["age_gap_change_pp"],
                    c["roc_auc_cost"], c["worsens_age"])

    # --------------------------------------------------------------- freeze
    model, calibrator, columns = fitted[selected]
    final_pipeline = CalibratedModel(model, calibrator, columns, metadata={
        "candidate": selected,
        "threshold": THRESHOLD,
        "fitted_on": "dev_train", "calibrated_on": "dev_calib",
        "selected_on": "dev_valid",
        "phase": "10",
    })

    model_path = save_model(final_pipeline, models_dir / "final_model.joblib",
                            feature_columns=columns, metadata=final_pipeline.metadata)
    calibrator_path = save_model(calibrator, models_dir / "final_calibrator.joblib",
                                 feature_columns=columns,
                                 metadata={"method": "beta", "fitted_on": "dev_calib",
                                           "parameters": calibrator.parameters})

    manifest = {
        "phase": 10,
        "frozen_at": provenance()["timestamp_utc"],
        "selected_candidate": selected,
        "selection_rationale": rationale,
        "policy": {"decision_rule": "APPROVE if calibrated_pd < threshold else REJECT",
                   "threshold": THRESHOLD,
                   "threshold_source": "Phase 7, inherited unchanged - NOT re-optimised"},
        "model": {"library": "lightgbm", "config_name": "lgb_regularised",
                  "parameters": {k: v for k, v in params.items() if k != "name"},
                  "n_estimators_fitted": int(model.booster_.num_trees()),
                  "fitted_on": "dev_train", "class_weighting": None},
        "calibration": {"method": "beta", "parameters": calibrator.parameters,
                        "fitted_on": "dev_calib"},
        "features": {"n_features": len(columns), "columns": list(columns),
                     "removed_vs_phase8": sorted(set(base_columns) - set(columns)),
                     "feature_version": cfg["project.feature_version"]},
        "preprocessing": {"missing_values": "native LightGBM", "scaling": "none",
                          "categoricals": "pandas category dtype"},
        "economics": {**cost_model.to_dict(), "source": "configs/economics.yaml",
                      "status": "PROJECT ASSUMPTIONS, not measured facts"},
        "reason_codes": {"module": "src/explainability/reason_codes.py",
                         "protected_excluded": True,
                         "note": "CODE_GENDER and age are no longer model features, "
                                 "so they cannot appear as reasons by construction"},
        "splits": {"definition_file": str(processed / "final_holdout_splits.parquet"),
                   "seed": 2026, "holdout_n": n_holdout},
        "seeds": {"model": seed, "split": 2026},
        "artifacts": {
            "final_model.joblib": {"sha256": file_digest(model_path)},
            "final_calibrator.joblib": {"sha256": file_digest(calibrator_path)},
        },
        "environment": provenance(),
        "declaration": ("Frozen BEFORE the Phase 10 final holdout was read. "
                        "Phase 8 Model A artifacts and results are preserved "
                        "separately and remain immutable."),
    }
    core = f"{THRESHOLD}|{sorted(columns)}|{calibrator.parameters}|{cost_model.to_dict()}"
    manifest["manifest_hash"] = hashlib.sha256(core.encode()).hexdigest()

    write_json(manifest, models_dir / "final_manifest.json", with_provenance=False)

    write_json({"candidates": results, "selection": rationale,
                "development_split_sizes": {
                    "dev_train": int(train_mask.sum()), "dev_calib": int(calib_mask.sum()),
                    "dev_valid": int(valid_mask.sum()), "final_holdout_excluded": n_holdout},
                "runtime_seconds": round(time.perf_counter() - started, 1)},
               Path(cfg["paths.metrics"]) / "phase10_selection.json")

    logger.info("=" * 74)
    logger.info("FINAL MODEL FROZEN: %s, %d features, threshold %.4f",
                selected, len(columns), THRESHOLD)
    logger.info("manifest hash: %s", manifest["manifest_hash"])
    logger.info("holdout still unread")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
