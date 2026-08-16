"""Phase 8 - final, one-time evaluation on the held-out test split.

Nothing here is fitted. The model, the calibrator, the feature list, the
threshold and the economics all come from ``models/frozen_manifest.json``,
which was written before this script was first run. The script refuses to start
if the manifest is absent.

After this runs, the test split is spent. Any subsequent change to the system
invalidates these numbers.

Usage
-----
    python scripts/evaluate.py
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.business.cost_model import CostModel, decide_global  # noqa: E402
from src.business.policy import policy_report  # noqa: E402
from src.evaluation.calibration_metrics import evaluate_calibration  # noqa: E402
from src.evaluation.classification_metrics import evaluate_predictions  # noqa: E402
from src.models.dataset import as_category, load_matrix, split_mask  # noqa: E402
from src.models.model_registry import load_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("evaluate")


def main() -> int:
    cfg = load_config()
    set_seed(int(cfg["seed"]))
    target = cfg["data.target"]
    models_dir = Path(cfg["paths.models"])

    manifest_path = models_dir / "frozen_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            "models/frozen_manifest.json is missing. Run scripts/freeze_manifest.py "
            "BEFORE evaluating on test - the manifest must be frozen first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    threshold = float(manifest["policy"]["threshold"])
    feature_columns = manifest["features"]["columns"]
    logger.info("frozen manifest %s | threshold %.4f | %d features",
                manifest["manifest_hash"][:16], threshold, len(feature_columns))

    payload = load_model(models_dir / "calibrated_model.joblib",
                         expected_columns=feature_columns)
    pipeline = payload["model"]
    cost_model = CostModel(**{k: v for k, v in manifest["economics"].items()
                              if k in ("margin_rate", "ead_fraction", "recovery_rate",
                                       "origination_cost", "rejection_cost")})

    started = time.perf_counter()
    frame = load_matrix(cfg)
    test_mask = split_mask(frame, "test")
    valid_mask = split_mask(frame, "valid")

    X_test = as_category(frame.loc[test_mask], feature_columns)
    y_test = frame.loc[test_mask, target].to_numpy()
    exposure_test = frame.loc[test_mask, cfg["business.exposure_column"]].to_numpy(dtype="float64")

    X_valid = as_category(frame.loc[valid_mask], feature_columns)
    y_valid = frame.loc[valid_mask, target].to_numpy()
    exposure_valid = frame.loc[valid_mask,
                               cfg["business.exposure_column"]].to_numpy(dtype="float64")
    del frame
    gc.collect()
    logger.info("TEST SET OPENED: %s applicants, %s defaults (%.4f%%)",
                f"{len(y_test):,}", f"{int(y_test.sum()):,}", 100 * y_test.mean())

    # ------------------------------------------------ 1. predictions & integrity
    with timed(logger, "scoring the test split"):
        p_test = pipeline.predict_proba(X_test)
        raw_test = pipeline.predict_raw(X_test)

    integrity = {
        "n_applicants": int(len(p_test)),
        "no_nan": bool(not np.isnan(p_test).any()),
        "within_unit_interval": bool(np.all((p_test >= 0) & (p_test <= 1))),
        "feature_contract_matches": list(X_test.columns) == list(feature_columns),
        "deterministic": bool(np.array_equal(p_test, pipeline.predict_proba(X_test))),
    }
    if not all(integrity.values()):
        raise RuntimeError(f"integrity check failed: {integrity}")
    logger.info("integrity checks passed: %s", integrity)

    approve = decide_global(p_test, threshold)
    distribution = {
        "mean_pd": float(p_test.mean()),
        "median_pd": float(np.median(p_test)),
        "min_pd": float(p_test.min()),
        "max_pd": float(p_test.max()),
        "pct_above_0.05": float((p_test > 0.05).mean()),
        "pct_above_0.10": float((p_test > 0.10).mean()),
        "pct_above_0.185": float((p_test > 0.185).mean()),
        "pct_above_0.25": float((p_test > 0.25).mean()),
        "pct_above_0.50": float((p_test > 0.50).mean()),
        "approval_rate": float(approve.mean()),
        "rejection_rate": float(1 - approve.mean()),
    }

    # ---------------------------------------------------- 2. model performance
    test_calibrated = {
        **evaluate_predictions(y_test, p_test, threshold=threshold, label="beta-calibrated"),
        **{k: v for k, v in evaluate_calibration(y_test, p_test).items()
           if k in ("brier", "log_loss", "ece", "mce",
                    "calibration_slope", "calibration_intercept",
                    "mean_predicted", "observed_rate")},
    }
    test_raw = {
        **evaluate_predictions(y_test, raw_test, threshold=threshold, label="raw"),
        **{k: v for k, v in evaluate_calibration(y_test, raw_test).items()
           if k in ("brier", "log_loss", "ece", "calibration_slope",
                    "calibration_intercept", "mean_predicted")},
    }

    # ------------------------------------------------------- 3. business policy
    business = policy_report(approve, y_test, p_test, exposure_test, cost_model,
                             label=f"frozen policy @ {threshold}")
    approve_all = policy_report(np.ones(len(y_test), dtype=bool), y_test, p_test,
                                exposure_test, cost_model, label="approve everyone")

    # -------------------------------------------- 4. validation vs test
    p_valid = pipeline.predict_proba(X_valid)
    valid_metrics = {
        **evaluate_predictions(y_valid, p_valid, threshold=threshold, label="valid"),
        **{k: v for k, v in evaluate_calibration(y_valid, p_valid).items()
           if k in ("brier", "log_loss", "ece", "calibration_slope")},
    }
    valid_business = policy_report(decide_global(p_valid, threshold), y_valid, p_valid,
                                   exposure_valid, cost_model, label="valid")

    comparison = []
    for name, v, t in (
        ("roc_auc", valid_metrics["roc_auc"], test_calibrated["roc_auc"]),
        ("pr_auc", valid_metrics["pr_auc"], test_calibrated["pr_auc"]),
        ("ks", valid_metrics["ks"], test_calibrated["ks"]),
        ("gini", valid_metrics["gini"], test_calibrated["gini"]),
        ("brier", valid_metrics["brier"], test_calibrated["brier"]),
        ("log_loss", valid_metrics["log_loss"], test_calibrated["log_loss"]),
        ("ece", valid_metrics["ece"], test_calibrated["ece"]),
        ("calibration_slope", valid_metrics["calibration_slope"],
         test_calibrated["calibration_slope"]),
        ("approval_rate", valid_business["approval_rate"], business["approval_rate"]),
        ("bad_rate_approved", valid_business["bad_rate_approved"],
         business["bad_rate_approved"]),
        ("realised_profit_per_1000", valid_business["realised_profit_per_1000"],
         business["realised_profit_per_1000"]),
        ("expected_profit_per_1000", valid_business["expected_profit_per_1000"],
         business["expected_profit_per_1000"]),
    ):
        comparison.append({
            "metric": name, "validation": v, "test": t, "difference": t - v,
            "relative_change": (t - v) / abs(v) if v not in (0, None) else None,
        })

    # ------------------------------------------------- 5. business sanity check
    deciles = pd.qcut(exposure_test, 10, labels=False, duplicates="drop")
    by_decile = []
    for d in sorted(pd.unique(deciles)):
        mask = deciles == d
        summary = cost_model.portfolio_summary(approve[mask], y_test[mask], exposure_test[mask])
        by_decile.append({
            "exposure_decile": int(d) + 1,
            "n": int(mask.sum()),
            "median_exposure": float(np.median(exposure_test[mask])),
            "approval_rate": summary["approval_rate"],
            "bad_rate_approved": summary["bad_rate_approved"],
            "mean_pd": float(p_test[mask].mean()),
            "realised_profit": summary["total_profit"],
            "profit_per_application": summary["profit_per_application"],
        })

    sanity = {
        "approved_exposure": {
            "median": float(np.median(exposure_test[approve])),
            "mean": float(exposure_test[approve].mean()),
            "p95": float(np.percentile(exposure_test[approve], 95)),
            "total": float(exposure_test[approve].sum()),
        },
        "rejected_exposure": {
            "median": float(np.median(exposure_test[~approve])),
            "mean": float(exposure_test[~approve].mean()),
            "p95": float(np.percentile(exposure_test[~approve], 95)),
            "total": float(exposure_test[~approve].sum()),
        },
        "approved_bad_rate": float(y_test[approve].mean()),
        "rejected_bad_rate": float(y_test[~approve].mean()),
        "approved_mean_pd": float(p_test[approve].mean()),
        "rejected_mean_pd": float(p_test[~approve].mean()),
        "profit_by_exposure_decile": by_decile,
    }
    logger.info("approved bad rate %.4f | rejected bad rate %.4f",
                sanity["approved_bad_rate"], sanity["rejected_bad_rate"])

    # ------------------------------------------------------------- persist
    report = {
        "manifest_hash": manifest["manifest_hash"],
        "threshold": threshold,
        "test_prediction_distribution": distribution,
        "integrity": integrity,
        "test_metrics_calibrated": test_calibrated,
        "test_metrics_raw": test_raw,
        "test_business": business,
        "test_business_approve_all": approve_all,
        "validation_metrics": valid_metrics,
        "validation_business": valid_business,
        "validation_vs_test": comparison,
        "sanity": sanity,
        "runtime_seconds": round(time.perf_counter() - started, 1),
        "declaration": "Test split evaluated exactly once against the frozen manifest. "
                       "No component was refitted, retuned or reselected.",
    }
    write_json(report, Path(cfg["paths.metrics"]) / "final_test_evaluation.json")
    pd.DataFrame(comparison).to_csv(
        Path(cfg["paths.reports"]) / "validation_vs_test.csv", index=False)
    pd.DataFrame(by_decile).to_csv(
        Path(cfg["paths.reports"]) / "profit_by_exposure_decile.csv", index=False)

    # Predictions kept for the SHAP stage, so the test set is scored only once.
    np.save(Path(cfg["paths.processed"]) / "test_predictions.npy", p_test)

    logger.info("=" * 78)
    logger.info("TEST  ROC-AUC %.5f | PR-AUC %.5f | Brier %.6f | slope %.4f",
                test_calibrated["roc_auc"], test_calibrated["pr_auc"],
                test_calibrated["brier"], test_calibrated["calibration_slope"])
    logger.info("TEST  approval %.2f%% | approved bad rate %.2f%% | realised %+.0f MU/1000",
                100 * business["approval_rate"], 100 * business["bad_rate_approved"],
                business["realised_profit_per_1000"])
    logger.info("\n%s", pd.DataFrame(comparison).round(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
