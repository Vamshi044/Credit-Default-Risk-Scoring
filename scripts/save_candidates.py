"""Refit the winning configurations, measure inference cost, and persist them.

Run after `scripts/train.py`. Fits only the configurations the benchmark
selected, records batch and single-row scoring latency and artifact size, and
saves each with its feature contract for Phase 6.

Still train-only fitting, still evaluated on validation. The test split is not
read.

Usage
-----
    python scripts/save_candidates.py
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.calibration_metrics import evaluate_calibration  # noqa: E402
from src.evaluation.classification_metrics import evaluate_predictions  # noqa: E402
from src.models.baseline import build_logistic_pipeline  # noqa: E402
from src.models.dataset import (  # noqa: E402
    as_category,
    categorical_columns,
    linear_feature_columns,
    load_matrix,
    select_columns,
    split_mask,
)
from src.models.gbdt import (  # noqa: E402
    LIGHTGBM_GRID,
    XGBOOST_GRID,
    measure_inference,
    train_lightgbm,
    train_xgboost,
)
from src.models.model_registry import save_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("save_candidates")

# Chosen by the Phase 5 benchmark on validation PR-AUC.
BEST_LIGHTGBM = "lgb_regularised"
BEST_XGBOOST = "xgb_slow"


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    target = cfg["data.target"]
    n_jobs = int(cfg["models.lightgbm.n_jobs"])
    models_dir = Path(cfg["paths.models"])

    frame = load_matrix(cfg)
    dev = frame[frame["split"].isin(["train", "valid"])].reset_index(drop=True)
    del frame
    gc.collect()

    train_mask, valid_mask = split_mask(dev, "train"), split_mask(dev, "valid")
    y_train = dev.loc[train_mask, target].to_numpy()
    y_valid = dev.loc[valid_mask, target].to_numpy()
    full_columns = select_columns(dev, "full", cfg)

    records = []

    # ------------------------------------------------------------- logistic
    linear_columns, _ = linear_feature_columns(dev, full_columns, train_mask)
    linear_categoricals = categorical_columns(dev, linear_columns)
    linear_numerics = [c for c in linear_columns if c not in linear_categoricals]

    with timed(logger, "logistic regression"):
        pipeline = build_logistic_pipeline(
            linear_numerics, linear_categoricals,
            C=float(cfg["models.logistic_regression.C"]),
            class_weight=None, seed=seed,
        )
        pipeline.fit(dev.loc[train_mask, linear_columns], y_train)

    X_valid_linear = dev.loc[valid_mask, linear_columns]
    probabilities = pipeline.predict_proba(X_valid_linear)[:, 1]
    inference = measure_inference(pipeline, X_valid_linear)
    path = save_model(pipeline, models_dir / "logistic_regression.joblib",
                      feature_columns=linear_columns,
                      metadata={"library": "sklearn", "config": "logreg_unweighted",
                                "class_weight": None, "seed": seed})
    records.append({
        "model": "logistic_regression", **inference,
        "artifact_mb": round(path.stat().st_size / 1024**2, 2),
        "n_features": len(linear_columns),
        **{k: v for k, v in evaluate_predictions(y_valid, probabilities).items()
           if k in ("roc_auc", "pr_auc", "brier")},
    })
    del pipeline, X_valid_linear
    gc.collect()

    # ---------------------------------------------------------------- trees
    X = as_category(dev, full_columns)
    X_train, X_valid = X.loc[train_mask], X.loc[valid_mask]

    for name, grid, trainer, filename in (
        (BEST_LIGHTGBM, LIGHTGBM_GRID, train_lightgbm, "lightgbm.joblib"),
        (BEST_XGBOOST, XGBOOST_GRID, train_xgboost, "xgboost.joblib"),
    ):
        params = next(p for p in grid if p["name"] == name)
        with timed(logger, f"refit {name}"):
            model, meta = trainer(X_train, y_train, X_valid, y_valid, params,
                                  seed=seed, n_jobs=n_jobs)

        probabilities = model.predict_proba(X_valid)[:, 1]
        metrics = evaluate_predictions(y_valid, probabilities)
        calibration = evaluate_calibration(y_valid, probabilities)
        inference = measure_inference(model, X_valid)
        path = save_model(model, models_dir / filename,
                          feature_columns=full_columns, metadata=meta)

        records.append({
            "model": name, **inference,
            "artifact_mb": round(path.stat().st_size / 1024**2, 2),
            "n_features": len(full_columns),
            "train_seconds": meta["train_seconds"],
            "best_iteration": meta["best_iteration"],
            "roc_auc": metrics["roc_auc"], "pr_auc": metrics["pr_auc"],
            "brier": metrics["brier"],
            "calibration_slope": calibration["calibration_slope"],
            "ece": calibration["ece"],
            # Kept for the calibration phase: these describe how extreme the
            # raw probabilities are before any calibrator is fitted.
            "p_min": float(np.min(probabilities)),
            "p_max": float(np.max(probabilities)),
            "p_p99": float(np.percentile(probabilities, 99)),
            "share_above_0.5": float((probabilities > 0.5).mean()),
            "share_below_0.01": float((probabilities < 0.01).mean()),
        })
        logger.info("%s: single-row %.3f ms, batch %s rows/s, artifact %.2f MB",
                    name, inference["single_row_ms"], f"{inference['rows_per_second']:,.0f}",
                    records[-1]["artifact_mb"])
        del model
        gc.collect()

    write_json({"candidates": records},
               Path(cfg["paths.metrics"]) / "candidate_artifacts.json")

    for r in records:
        logger.info("%-22s single-row %7.3f ms | batch %10s rows/s | %6.2f MB",
                    r["model"], r["single_row_ms"],
                    f"{r['rows_per_second']:,.0f}", r["artifact_mb"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
