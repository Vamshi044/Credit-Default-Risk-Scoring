"""Build the drift-monitoring baseline and run a PSI report.

The baseline is the score distribution the model produced on the Phase 10
development validation split - the population it was calibrated against. New
scoring populations are compared to it by ``POST /monitoring/drift``.

A worked demonstration is included: `application_test` (the unlabelled Kaggle
file) is scored and compared against the baseline. That is a genuine
out-of-time-ish population, and it exercises the feature-PSI path on real data.

PSI is a drift indicator, not proof of degradation. A large PSI with stable
performance is common.

Usage
-----
    python scripts/monitor.py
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

from src.models.dataset import as_category  # noqa: E402
from src.models.model_registry import load_model  # noqa: E402
from src.monitoring.psi import classify_psi, feature_psi_report, score_psi  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import write_json  # noqa: E402

logger = get_logger("monitor")


def main() -> int:
    cfg = load_config()
    models_dir = Path(cfg["paths.models"])
    processed = Path(cfg["paths.processed"])
    started = time.perf_counter()

    manifest = json.loads((models_dir / "final_manifest.json").read_text(encoding="utf-8"))
    columns = manifest["features"]["columns"]
    pipeline = load_model(models_dir / "final_model.joblib",
                          expected_columns=columns)["model"]

    splits = pd.read_parquet(processed / "final_holdout_splits.parquet")
    frame = pd.read_parquet(processed / "features_train.parquet").merge(
        splits[["SK_ID_CURR", "phase10_split"]], on="SK_ID_CURR",
        how="inner", validate="one_to_one")

    reference_rows = frame[frame["phase10_split"] == "dev_valid"]
    X_reference = as_category(reference_rows, columns)
    with timed(logger, "scoring the baseline population"):
        reference_scores = pipeline.predict_proba(X_reference)
    logger.info("baseline: %s applicants, mean PD %.5f",
                f"{len(reference_scores):,}", reference_scores.mean())

    baseline_path = Path(cfg["paths.metrics"]) / "monitoring_baseline.json"
    write_json({
        "manifest_hash": manifest["manifest_hash"],
        "population": "Phase 10 dev_valid",
        "n": int(len(reference_scores)),
        "mean": float(reference_scores.mean()),
        "median": float(np.median(reference_scores)),
        "p95": float(np.percentile(reference_scores, 95)),
        "scores": [round(float(s), 6) for s in reference_scores],
    }, baseline_path, with_provenance=False)
    logger.info("baseline written -> %s", baseline_path)

    # ------------------------------------------------ worked drift example
    from src.data.load import table_path

    test_path = table_path(cfg, "application_test")
    report: dict = {}
    if (processed / "features_application_test.parquet").exists():
        current = pd.read_parquet(processed / "features_application_test.parquet")
        X_current = as_category(current, columns)
        with timed(logger, "scoring application_test"):
            current_scores = pipeline.predict_proba(X_current)

        score_report = score_psi(reference_scores, current_scores, n_bins=10,
                                 warning=float(cfg["monitoring.psi.warning_threshold"]),
                                 critical=float(cfg["monitoring.psi.critical_threshold"]))
        logger.info("SCORE PSI = %.5f (%s) | reference mean %.5f -> current %.5f",
                    score_report["score_psi"], score_report["status"],
                    score_report["reference_mean"], score_report["current_mean"])

        with timed(logger, "feature-level PSI"):
            features = feature_psi_report(
                X_reference, X_current,
                n_bins=int(cfg["monitoring.psi.n_bins"]),
                warning=float(cfg["monitoring.psi.warning_threshold"]),
                critical=float(cfg["monitoring.psi.critical_threshold"]),
                columns=columns)
        top = features.head(int(cfg["monitoring.psi.top_n_features"]))
        logger.info("most-shifted features:\n%s",
                    top.head(10)[["feature", "psi", "status"]].round(5).to_string(index=False))

        counts = features["status"].value_counts().to_dict()
        logger.info("feature PSI status counts: %s", counts)

        report = {
            "score_psi": {k: v for k, v in score_report.items() if k != "detail"},
            "feature_psi_top": top.to_dict("records"),
            "feature_status_counts": {k: int(v) for k, v in counts.items()},
            "n_reference": int(len(reference_scores)),
            "n_current": int(len(current_scores)),
        }
        features.to_csv(Path(cfg["paths.reports"]) / "psi_report.csv", index=False)
        del current, X_current
        gc.collect()
    else:
        logger.warning("%s not built - skipping the worked drift example", test_path)

    write_json({
        "manifest_hash": manifest["manifest_hash"],
        "baseline": {"population": "Phase 10 dev_valid",
                     "n": int(len(reference_scores)),
                     "mean_score": float(reference_scores.mean())},
        "worked_example": report,
        "thresholds": {"warning": cfg["monitoring.psi.warning_threshold"],
                       "critical": cfg["monitoring.psi.critical_threshold"]},
        "interpretation": (
            "PSI is a distribution-drift indicator, not proof of model "
            "degradation. A high PSI with stable performance is common and often "
            "benign; a low PSI does not certify the model is still accurate, "
            "because concept drift is invisible to it."
        ),
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }, Path(cfg["paths.metrics"]) / "monitoring_report.json")

    if report:
        logger.info("overall drift status: %s",
                    classify_psi(report["score_psi"]["score_psi"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
