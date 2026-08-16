"""Phase 10 step 11 - one-time evaluation on the NEW final holdout.

Refuses to run without ``models/final_manifest.json``. Nothing is fitted. After
this runs the new holdout is spent, exactly as the Phase 8 test split is.

These results are NOT comparable to the Phase 8 test results: different model,
different training data, different holdout. Both are reported separately and
neither replaces the other.

Usage
-----
    python scripts/final_holdout_evaluation.py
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
from src.fairness.fairness_audit import (  # noqa: E402
    bootstrap_disparity,
    disparity_summary,
    group_metrics,
)
from src.models.dataset import as_category, load_matrix  # noqa: E402
from src.models.model_registry import load_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("final_holdout")

AGE_BINS = [0, 25, 35, 45, 55, 65, 200]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    target, key = cfg["data.target"], cfg["data.primary_key"]
    models_dir = Path(cfg["paths.models"])
    started = time.perf_counter()

    manifest_path = models_dir / "final_manifest.json"
    if not manifest_path.exists():
        raise SystemExit("models/final_manifest.json missing - freeze the final model first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    threshold = float(manifest["policy"]["threshold"])
    feature_columns = manifest["features"]["columns"]
    logger.info("final manifest %s | %s | %d features | threshold %.4f",
                manifest["manifest_hash"][:16], manifest["selected_candidate"],
                len(feature_columns), threshold)

    pipeline = load_model(models_dir / "final_model.joblib",
                          expected_columns=feature_columns)["model"]
    cost_model = CostModel(**{k: v for k, v in manifest["economics"].items()
                              if k in ("margin_rate", "ead_fraction", "recovery_rate",
                                       "origination_cost", "rejection_cost")})

    holdout_splits = pd.read_parquet(
        Path(cfg["paths.processed"]) / "final_holdout_splits.parquet")
    frame = load_matrix(cfg, with_splits=False).merge(
        holdout_splits[[key, "phase10_split"]], on=key, how="inner", validate="one_to_one")
    holdout = frame[frame["phase10_split"] == "final_holdout"].reset_index(drop=True)
    del frame
    gc.collect()

    X = as_category(holdout, feature_columns)
    y = holdout[target].to_numpy()
    exposure = holdout[cfg["business.exposure_column"]].to_numpy(dtype="float64")
    gender = holdout["CODE_GENDER"].astype("object").fillna("<missing>").to_numpy()
    age_band = pd.cut(-holdout["DAYS_BIRTH"] / 365.25,
                      bins=AGE_BINS, labels=AGE_LABELS).astype("object").to_numpy()

    logger.info("FINAL HOLDOUT OPENED: %s applicants, %s defaults (%.4f%%)",
                f"{len(y):,}", f"{int(y.sum()):,}", 100 * y.mean())

    with timed(logger, "scoring"):
        p = pipeline.predict_proba(X)

    integrity = {
        "n_applicants": int(len(p)),
        "no_nan": bool(not np.isnan(p).any()),
        "within_unit_interval": bool(np.all((p >= 0) & (p <= 1))),
        "feature_contract_matches": list(X.columns) == list(feature_columns),
        "deterministic": bool(np.array_equal(p, pipeline.predict_proba(X))),
        "gender_not_a_feature": "CODE_GENDER" not in feature_columns,
    }
    if not all(integrity.values()):
        raise RuntimeError(f"integrity failed: {integrity}")
    logger.info("integrity: %s", integrity)

    approve = decide_global(p, threshold)
    performance = evaluate_predictions(y, p, threshold=threshold)
    calibration = evaluate_calibration(y, p)
    business = policy_report(approve, y, p, exposure, cost_model, label="final policy")
    approve_all = policy_report(np.ones(len(y), dtype=bool), y, p, exposure,
                                cost_model, label="approve everyone")

    gender_table = group_metrics(y, p, gender, threshold, exposure=exposure,
                                 cost_model=cost_model)
    age_table = group_metrics(y, p, age_band, threshold, exposure=exposure,
                              cost_model=cost_model)
    gender_disparity = disparity_summary(gender_table)
    age_disparity = disparity_summary(age_table)
    gender_boot = bootstrap_disparity(y, p, gender, threshold, "F", "M",
                                      n_resamples=1000, seed=seed)

    logger.info("HOLDOUT ROC-AUC %.5f | PR-AUC %.5f | Brier %.6f | slope %.4f",
                performance["roc_auc"], performance["pr_auc"],
                calibration["brier"], calibration["calibration_slope"])
    logger.info("HOLDOUT approval %.2f%% | approved bad rate %.2f%% | realised %+.0f MU/1000",
                100 * business["approval_rate"], 100 * business["bad_rate_approved"],
                business["realised_profit_per_1000"])
    logger.info("\n%s", gender_table[[
        "group", "n", "observed_default_rate", "approval_rate", "tpr_defaults_caught",
        "fpr_good_rejected", "bad_rate_approved", "brier", "ece", "calibration_slope",
    ]].round(5).to_string(index=False))
    logger.info("\n%s", age_table[[
        "group", "n", "observed_default_rate", "approval_rate", "tpr_defaults_caught",
        "fpr_good_rejected", "bad_rate_approved", "calibration_slope",
    ]].round(5).to_string(index=False))

    report = {
        "manifest_hash": manifest["manifest_hash"],
        "model": manifest["selected_candidate"],
        "n_features": len(feature_columns),
        "threshold": threshold,
        "holdout": {"n": int(len(y)), "n_defaults": int(y.sum()),
                    "default_rate": float(y.mean()),
                    "source": "Phase 10 final holdout, read exactly once"},
        "integrity": integrity,
        "predictive": {k: performance[k] for k in ("roc_auc", "pr_auc", "ks", "gini")},
        "calibration": {k: calibration[k] for k in
                        ("brier", "log_loss", "ece", "mce", "calibration_slope",
                         "calibration_intercept", "mean_predicted", "observed_rate")},
        "business": business,
        "business_approve_all": approve_all,
        "fairness_gender": {"group_metrics": gender_table.to_dict("records"),
                            "disparity": gender_disparity,
                            "bootstrap": gender_boot},
        "fairness_age": {"group_metrics": age_table.to_dict("records"),
                         "disparity": age_disparity},
        "comparability_note": (
            "NOT comparable to the Phase 8 test evaluation. Different model "
            "(gender removed), different training data (reduced development set), "
            "different holdout. Phase 8 Model A results remain the immutable "
            "record for that model."
        ),
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }
    write_json(report, Path(cfg["paths.metrics"]) / "final_holdout_evaluation.json")
    gender_table.to_csv(Path(cfg["paths.reports"]) / "final_holdout_fairness_gender.csv",
                        index=False)
    age_table.to_csv(Path(cfg["paths.reports"]) / "final_holdout_fairness_age.csv", index=False)

    logger.info("holdout now SPENT. Do not change anything in response to these results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
