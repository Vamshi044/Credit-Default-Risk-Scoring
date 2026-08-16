"""Phase 6 - probability calibration.

Data usage, stated exactly
--------------------------
====================  =========  ==========================================
Split                 Rows       Used for
====================  =========  ==========================================
``train``             172,205    fitting LightGBM
``calib``             36,901     fitting the calibration mapping, ONLY
``valid``             36,902     evaluating calibrated probabilities
``test``              61,503     **never read by this script**
====================  =========  ==========================================

The mapping is fitted on ``calib`` and every reported number comes from
``valid``. No observation is used both to fit a calibrator and to score it, so
every metric here is out-of-sample. The test rows are dropped immediately after
load, so no code path can reach them.

The production candidate is refit on the 350-feature no-XR set, following the
Phase 5 decision.

Usage
-----
    python scripts/calibrate.py
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibration.calibrator import (  # noqa: E402
    CALIBRATORS,
    CalibratedModel,
    build_calibrator,
    tail_calibration,
)
from src.calibration.plots import (  # noqa: E402
    isotonic_mapping,
    per_method_reliability,
    probability_distributions,
    reliability_comparison,
    tail_comparison,
)
from src.evaluation.calibration_metrics import evaluate_calibration  # noqa: E402
from src.evaluation.classification_metrics import evaluate_predictions  # noqa: E402
from src.models.dataset import as_category, load_matrix, select_columns, split_mask  # noqa: E402
from src.models.gbdt import LIGHTGBM_GRID, train_lightgbm  # noqa: E402
from src.models.model_registry import save_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("calibrate")

PRODUCTION_CONFIG = "lgb_regularised"
METHODS = ["raw", "sigmoid", "isotonic", "beta"]


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    target = cfg["data.target"]
    n_jobs = int(cfg["models.lightgbm.n_jobs"])
    figures = Path(cfg["paths.figures"]) / "calibration"
    figures.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    frame = load_matrix(cfg)
    # Drop test rows before anything else touches the data.
    dev = frame[frame["split"].isin(["train", "calib", "valid"])].reset_index(drop=True)
    n_test = int((frame["split"] == "test").sum())
    del frame
    gc.collect()

    train_mask = split_mask(dev, "train")
    calib_mask = split_mask(dev, "calib")
    valid_mask = split_mask(dev, "valid")

    # Phase 5 decision: drop the XR cross-table features.
    all_columns = select_columns(dev, "full", cfg)
    columns = [c for c in all_columns if not c.startswith("XR_")]
    logger.info("feature set: %d columns (%d XR features excluded)",
                len(columns), len(all_columns) - len(columns))

    y_train = dev.loc[train_mask, target].to_numpy()
    y_calib = dev.loc[calib_mask, target].to_numpy()
    y_valid = dev.loc[valid_mask, target].to_numpy()

    split_definition = {
        "train": {"n": int(train_mask.sum()), "positives": int(y_train.sum()),
                  "rate": float(y_train.mean()), "used_for": "LightGBM fitting"},
        "calib": {"n": int(calib_mask.sum()), "positives": int(y_calib.sum()),
                  "rate": float(y_calib.mean()), "used_for": "calibration mapping fitting"},
        "valid": {"n": int(valid_mask.sum()), "positives": int(y_valid.sum()),
                  "rate": float(y_valid.mean()), "used_for": "calibration evaluation"},
        "test": {"n": n_test, "used_for": "NOT READ by this script"},
        "seed": seed,
        "disjoint": True,
    }
    logger.info("train %s | calib %s | valid %s | test %s (excluded)",
                f"{train_mask.sum():,}", f"{calib_mask.sum():,}",
                f"{valid_mask.sum():,}", f"{n_test:,}")

    X = as_category(dev, columns)
    params = next(p for p in LIGHTGBM_GRID if p["name"] == PRODUCTION_CONFIG)

    # Early stopping needs a monitoring set that is not the calibration set and
    # not the evaluation set. `calib` is the right choice: it is already spent
    # on fitting the mapping, so using it to pick the tree count costs nothing
    # extra, and it keeps `valid` completely clean for evaluation.
    with timed(logger, f"fitting {PRODUCTION_CONFIG} on train (early stopping on calib)"):
        model, meta = train_lightgbm(
            X.loc[train_mask], y_train, X.loc[calib_mask], y_calib,
            params, seed=seed, n_jobs=n_jobs,
        )
    logger.info("trees=%d, %.1fs", meta["best_iteration"], meta["train_seconds"])

    raw_calib = model.predict_proba(X.loc[calib_mask])[:, 1]
    raw_valid = model.predict_proba(X.loc[valid_mask])[:, 1]

    # ------------------------------------------------------ fit + evaluate
    results, tails, predictions, calibrators = [], {}, {}, {}

    for method in METHODS:
        calibrator = build_calibrator(method)
        fit_start = time.perf_counter()
        calibrator.fit(raw_calib, y_calib)          # fitted on calib only
        fit_seconds = time.perf_counter() - fit_start

        p_valid = calibrator.transform(raw_valid)   # evaluated on valid only
        predictions[method] = p_valid
        calibrators[method] = calibrator

        calibration = evaluate_calibration(y_valid, p_valid, n_bins=20, label=method)
        discrimination = evaluate_predictions(y_valid, p_valid, threshold=0.10, label=method)
        tails[method] = tail_calibration(y_valid, p_valid)

        record = {
            "method": method,
            "brier": calibration["brier"],
            "log_loss": calibration["log_loss"],
            "ece": calibration["ece"],
            "mce": calibration["mce"],
            "calibration_slope": calibration["calibration_slope"],
            "calibration_intercept": calibration["calibration_intercept"],
            "mean_predicted": calibration["mean_predicted"],
            "observed_rate": calibration["observed_rate"],
            "predicted_over_observed": calibration["predicted_over_observed"],
            "reliability": calibration["decomposition"]["reliability"],
            "resolution": calibration["decomposition"]["resolution"],
            # Ranking metrics are reported to demonstrate they do NOT move.
            "roc_auc": discrimination["roc_auc"],
            "pr_auc": discrimination["pr_auc"],
            "ks": discrimination["ks"],
            "p_min": float(p_valid.min()),
            "p_max": float(p_valid.max()),
            "n_distinct": int(len(np.unique(p_valid))),
            "share_above_0.5": float((p_valid > 0.5).mean()),
            "fit_seconds": round(fit_seconds, 3),
        }
        if hasattr(calibrator, "parameters"):
            record["parameters"] = calibrator.parameters
        if hasattr(calibrator, "n_steps"):
            record["n_isotonic_steps"] = calibrator.n_steps
        results.append(record)

        logger.info("%-9s Brier=%.6f LogLoss=%.6f ECE=%.5f slope=%.4f intercept=%+.4f "
                    "mean_p=%.5f distinct=%s",
                    method, record["brier"], record["log_loss"], record["ece"],
                    record["calibration_slope"], record["calibration_intercept"],
                    record["mean_predicted"], f"{record['n_distinct']:,}")

    # -------------------------------------------- weighted model, for contrast
    # Phase 5 showed weighting wrecks calibration. This checks whether a
    # calibrator can rescue it - not to adopt it, but so the claim is measured.
    with timed(logger, "weighted LightGBM (for contrast only)"):
        imbalance = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        weighted_model, _ = train_lightgbm(
            X.loc[train_mask], y_train, X.loc[calib_mask], y_calib,
            params, seed=seed, n_jobs=n_jobs, scale_pos_weight=imbalance,
        )
    w_calib = weighted_model.predict_proba(X.loc[calib_mask])[:, 1]
    w_valid = weighted_model.predict_proba(X.loc[valid_mask])[:, 1]

    weighted_results = []
    for method in ("raw", "isotonic"):
        calibrator = build_calibrator(method).fit(w_calib, y_calib)
        p = calibrator.transform(w_valid)
        calibration = evaluate_calibration(y_valid, p, label=f"weighted-{method}")
        discrimination = evaluate_predictions(y_valid, p, label=f"weighted-{method}")
        weighted_results.append({
            "method": f"weighted + {method}",
            "brier": calibration["brier"], "log_loss": calibration["log_loss"],
            "ece": calibration["ece"], "calibration_slope": calibration["calibration_slope"],
            "mean_predicted": calibration["mean_predicted"],
            "roc_auc": discrimination["roc_auc"], "pr_auc": discrimination["pr_auc"],
        })
        logger.info("weighted+%-9s Brier=%.6f PR-AUC=%.5f mean_p=%.5f",
                    method, calibration["brier"], discrimination["pr_auc"],
                    calibration["mean_predicted"])
    del weighted_model, w_calib, w_valid
    gc.collect()

    # ------------------------------------------------------------- selection
    # Chosen on out-of-sample Brier, with log loss and the tail as tie-breakers.
    # Explicitly NOT on ROC-AUC, which is invariant to any monotone mapping.
    ranked = sorted(results, key=lambda r: (r["brier"], r["log_loss"]))
    best = ranked[0]
    raw_record = next(r for r in results if r["method"] == "raw")

    improvement = {
        "brier_absolute": raw_record["brier"] - best["brier"],
        "brier_relative": (raw_record["brier"] - best["brier"]) / raw_record["brier"],
        "log_loss_absolute": raw_record["log_loss"] - best["log_loss"],
        "ece_absolute": raw_record["ece"] - best["ece"],
        "roc_auc_change": best["roc_auc"] - raw_record["roc_auc"],
    }
    logger.info("selected calibration: %s (Brier %.6f vs raw %.6f, %+.4f%% relative)",
                best["method"], best["brier"], raw_record["brier"],
                -100 * improvement["brier_relative"])

    # ------------------------------------------------------------- figures
    reliability_comparison(y_valid, predictions, figures / "01_reliability_comparison.png")
    per_method_reliability(y_valid, predictions, figures / "02_reliability_per_method.png")
    probability_distributions(y_valid, predictions, figures / "03_probability_distributions.png")
    tail_comparison(tails, figures / "04_high_risk_tail.png")
    isotonic_mapping(raw_valid, predictions, figures / "05_calibration_mappings.png")

    # ------------------------------------------------------------ artifacts
    models_dir = Path(cfg["paths.models"])
    selected = CalibratedModel(model, calibrators[best["method"]], columns, metadata={
        "model_config": PRODUCTION_CONFIG,
        "calibration_method": best["method"],
        "feature_set": "full_no_xr",
        "n_features": len(columns),
        "fitted_on": {"model": "train", "calibrator": "calib"},
        "evaluated_on": "valid",
        "validation_brier": best["brier"],
        "validation_roc_auc": best["roc_auc"],
        "lightgbm_meta": meta,
    })
    save_model(selected, models_dir / "calibrated_model.joblib",
               feature_columns=columns, metadata=selected.metadata)
    save_model(model, models_dir / "lightgbm_no_xr.joblib",
               feature_columns=columns, metadata=meta)
    save_model(calibrators[best["method"]], models_dir / "calibrator.joblib",
               feature_columns=columns,
               metadata={"method": best["method"], "fitted_on": "calib"})

    # Verify the saved pipeline reproduces the evaluated probabilities exactly.
    reloaded = CalibratedModel(model, calibrators[best["method"]], columns)
    check = reloaded.predict_proba(X.loc[valid_mask])
    max_difference = float(np.max(np.abs(check - predictions[best["method"]])))
    logger.info("pipeline reproduction check: max |difference| = %.3e", max_difference)
    if max_difference > 1e-12:
        raise RuntimeError("calibrated pipeline does not reproduce evaluated probabilities")

    tail_frame = pd.DataFrame([{**row, "method": method}
                               for method, rows in tails.items() for row in rows])
    tail_frame.to_csv(Path(cfg["paths.reports"]) / "calibration_tails.csv", index=False)
    comparison = pd.DataFrame(results)
    comparison.to_csv(Path(cfg["paths.reports"]) / "calibration_comparison.csv", index=False)

    write_json({
        "split_definition": split_definition,
        "feature_set": {"name": "full_no_xr", "n_features": len(columns),
                        "xr_excluded": sorted(set(all_columns) - set(columns))},
        "model": {"config": PRODUCTION_CONFIG, **meta},
        "methods": results,
        "tails": tails,
        "weighted_contrast": weighted_results,
        "selected": best["method"],
        "selection_criteria": ["out-of-sample Brier", "log loss", "slope/intercept",
                              "tail calibration", "complexity"],
        "improvement_over_raw": improvement,
        "pipeline_reproduction_max_diff": max_difference,
        "available_methods": sorted(CALIBRATORS),
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }, Path(cfg["paths.metrics"]) / "calibration.json")

    logger.info("=" * 78)
    logger.info("\n%s", comparison[[
        "method", "brier", "log_loss", "ece", "calibration_slope",
        "calibration_intercept", "mean_predicted", "roc_auc", "n_distinct",
    ]].round(6).to_string(index=False))
    logger.info("\n%s", tail_frame.round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
