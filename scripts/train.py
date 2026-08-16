"""Phase 5 - model benchmark.

Runs, in order:

1. Logistic regression baseline (pruned feature set, preprocessing in a Pipeline)
2. LightGBM grid
3. XGBoost grid
4. Class-weighting experiment on the best configuration of each library
5. Cross-seed robustness on the promising configurations
6. XR feature-set decision across seeds
7. Feature-set comparison

Protocol
--------
* Everything is fitted on **train** and scored on **validation**.
* The **test** split is never read by this script. Enforced by loading only
  train and validation rows into the model matrices.
* No threshold is selected and no profit is computed - Phase 5 stops before
  the business decision.

Usage
-----
    python scripts/train.py
    python scripts/train.py --quick     # smaller grids, for a smoke test
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load import available_memory_mb  # noqa: E402
from src.evaluation.calibration_metrics import evaluate_calibration  # noqa: E402
from src.evaluation.classification_metrics import evaluate_predictions  # noqa: E402
from src.evaluation.plots import (  # noqa: E402
    confusion_matrices,
    roc_and_pr_curves,
    score_distributions,
    seed_stability,
)
from src.models.baseline import build_logistic_pipeline, coefficient_table  # noqa: E402
from src.models.dataset import (  # noqa: E402
    FEATURE_SETS,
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
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("train")

# A fixed reporting threshold for Phase 5 confusion matrices only. The lending
# threshold is chosen in the business phase, on validation, against the cost
# model. 0.5 is deliberately NOT used: at 8% prevalence it approves nearly
# everyone and the matrix is uninformative.
DEV_THRESHOLD = 0.10
SEEDS = [42, 202, 1337]


def free_mb() -> int | None:
    value = available_memory_mb()
    return round(value) if value else None


def evaluate(y_true, y_prob, label, *, extra=None) -> dict:
    """Discrimination + calibration block for one model."""
    metrics = evaluate_predictions(y_true, y_prob, threshold=DEV_THRESHOLD, label=label)
    calibration = evaluate_calibration(y_true, y_prob, label=label)
    return {
        **{k: v for k, v in metrics.items() if k != "at_threshold"},
        "at_dev_threshold": metrics["at_threshold"],
        "ece": calibration["ece"],
        "mce": calibration["mce"],
        "calibration_slope": calibration["calibration_slope"],
        "calibration_intercept": calibration["calibration_intercept"],
        "mean_predicted": calibration["mean_predicted"],
        "observed_rate": calibration["observed_rate"],
        "predicted_over_observed": calibration["predicted_over_observed"],
        **(extra or {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="smaller grids for a smoke test")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    target = cfg["data.target"]
    n_jobs = int(cfg["models.lightgbm.n_jobs"])
    figures = Path(cfg["paths.figures"])
    metrics_dir = Path(cfg["paths.metrics"])

    overall_start = time.perf_counter()
    memory_trace = [{"stage": "start", "free_mb": free_mb()}]

    frame = load_matrix(cfg)
    # Drop the test rows immediately. The test split cannot leak into a
    # decision made from data that was never loaded.
    dev = frame[frame["split"].isin(["train", "valid"])].reset_index(drop=True)
    n_test_excluded = len(frame) - len(dev)
    del frame
    gc.collect()
    logger.info("development rows: %s (test rows excluded: %s)",
                f"{len(dev):,}", f"{n_test_excluded:,}")
    memory_trace.append({"stage": "loaded", "free_mb": free_mb()})

    train_mask = split_mask(dev, "train")
    valid_mask = split_mask(dev, "valid")
    y_train = dev.loc[train_mask, target].to_numpy()
    y_valid = dev.loc[valid_mask, target].to_numpy()
    imbalance_ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    logger.info("train %s / valid %s, imbalance 1:%.1f",
                f"{train_mask.sum():,}", f"{valid_mask.sum():,}", imbalance_ratio)

    full_columns = select_columns(dev, "full", cfg)
    results: list[dict] = []
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    artefacts: dict[str, object] = {}

    # ---------------------------------------------------------------- logistic
    linear_columns, pruning = linear_feature_columns(dev, full_columns, train_mask)
    linear_categoricals = categorical_columns(dev, linear_columns)
    linear_numerics = [c for c in linear_columns if c not in linear_categoricals]

    logistic_results = []
    for weight_label, class_weight in (("balanced", "balanced"), ("none", None)):
        pipeline = build_logistic_pipeline(
            linear_numerics, linear_categoricals,
            C=float(cfg["models.logistic_regression.C"]),
            class_weight=class_weight, seed=seed,
        )
        start = time.perf_counter()
        with timed(logger, f"logistic regression (class_weight={weight_label})"):
            pipeline.fit(dev.loc[train_mask, linear_columns], y_train)
        train_seconds = time.perf_counter() - start

        probabilities = pipeline.predict_proba(dev.loc[valid_mask, linear_columns])[:, 1]
        inference = measure_inference(pipeline, dev.loc[valid_mask, linear_columns])
        record = evaluate(y_valid, probabilities, f"logreg ({weight_label})", extra={
            "library": "sklearn", "config": f"logreg_{weight_label}",
            "n_features": len(linear_columns), "seed": seed,
            "train_seconds": round(train_seconds, 2), **inference,
            "class_weight": weight_label,
        })
        logistic_results.append(record)
        results.append(record)
        logger.info("logreg(%s): AUC=%.5f PR-AUC=%.5f Brier=%.5f slope=%.3f",
                    weight_label, record["roc_auc"], record["pr_auc"],
                    record["brier"], record["calibration_slope"])

        if weight_label == "none":
            artefacts["logistic_coefficients"] = coefficient_table(pipeline).to_dict("records")
            curves["logreg"] = (y_valid, probabilities)
        del pipeline
        gc.collect()

    memory_trace.append({"stage": "logistic", "free_mb": free_mb()})

    # ------------------------------------------------------------------- trees
    X_full = as_category(dev, full_columns)
    X_train = X_full.loc[train_mask]
    X_valid = X_full.loc[valid_mask]

    lgb_grid = LIGHTGBM_GRID[:2] if args.quick else LIGHTGBM_GRID
    xgb_grid = XGBOOST_GRID[:2] if args.quick else XGBOOST_GRID

    grid_results: dict[str, list[dict]] = {"lightgbm": [], "xgboost": []}
    failures: list[dict] = []

    for library, grid, trainer in (("lightgbm", lgb_grid, train_lightgbm),
                                   ("xgboost", xgb_grid, train_xgboost)):
        for params in grid:
            try:
                with timed(logger, f"{params['name']}"):
                    model, meta = trainer(X_train, y_train, X_valid, y_valid, params,
                                          seed=seed, n_jobs=n_jobs)
            except Exception as exc:  # noqa: BLE001 - recorded, not hidden
                logger.error("%s FAILED: %s: %s", params["name"], type(exc).__name__, exc)
                failures.append({"config": params["name"], "library": library,
                                 "error": f"{type(exc).__name__}: {exc}",
                                 "free_mb_at_failure": free_mb()})
                continue

            probabilities = model.predict_proba(X_valid)[:, 1]
            record = evaluate(y_valid, probabilities, params["name"], extra={
                "n_features": len(full_columns), **meta,
            })
            grid_results[library].append(record)
            results.append(record)
            logger.info("%-18s AUC=%.5f PR-AUC=%.5f Brier=%.5f trees=%d %.1fs",
                        params["name"], record["roc_auc"], record["pr_auc"],
                        record["brier"], meta["best_iteration"], meta["train_seconds"])
            del model
            gc.collect()
        memory_trace.append({"stage": f"{library}_grid", "free_mb": free_mb()})

    if not grid_results["lightgbm"]:
        raise SystemExit("every LightGBM configuration failed; cannot continue")

    best_lgb = max(grid_results["lightgbm"], key=lambda r: r["pr_auc"])
    best_xgb = max(grid_results["xgboost"], key=lambda r: r["pr_auc"]) if grid_results["xgboost"] else None
    logger.info("best LightGBM: %s (PR-AUC %.5f)", best_lgb["config"], best_lgb["pr_auc"])
    if best_xgb:
        logger.info("best XGBoost : %s (PR-AUC %.5f)", best_xgb["config"], best_xgb["pr_auc"])

    lgb_params = next(p for p in LIGHTGBM_GRID if p["name"] == best_lgb["config"])
    xgb_params = next((p for p in XGBOOST_GRID if best_xgb and p["name"] == best_xgb["config"]), None)

    # ------------------------------------------------ class-weighting experiment
    weighting: list[dict] = []
    for library, params, trainer in (("lightgbm", lgb_params, train_lightgbm),
                                     ("xgboost", xgb_params, train_xgboost)):
        if params is None:
            continue
        for label, weight in (("unweighted", None), ("scale_pos_weight", imbalance_ratio)):
            try:
                model, meta = trainer(X_train, y_train, X_valid, y_valid, params,
                                      seed=seed, n_jobs=n_jobs, scale_pos_weight=weight)
            except Exception as exc:  # noqa: BLE001
                failures.append({"config": f"{params['name']}_{label}", "library": library,
                                 "error": f"{type(exc).__name__}: {exc}"})
                continue
            probabilities = model.predict_proba(X_valid)[:, 1]
            record = evaluate(y_valid, probabilities, f"{params['name']} [{label}]",
                              extra={"weighting": label, **meta})
            weighting.append(record)
            logger.info("%-14s %-18s AUC=%.5f PR-AUC=%.5f Brier=%.5f mean_pred=%.4f slope=%.3f",
                        library, label, record["roc_auc"], record["pr_auc"], record["brier"],
                        record["mean_predicted"], record["calibration_slope"])
            if library == "lightgbm" and label == "unweighted":
                curves["lightgbm"] = (y_valid, probabilities)
            if library == "lightgbm" and label == "scale_pos_weight":
                curves["lightgbm (weighted)"] = (y_valid, probabilities)
            if library == "xgboost" and label == "unweighted":
                curves["xgboost"] = (y_valid, probabilities)
            del model
            gc.collect()
    memory_trace.append({"stage": "weighting", "free_mb": free_mb()})

    # ------------------------------------------------------- cross-seed stability
    seed_rows: list[dict] = []
    for library, params, trainer in (("lightgbm", lgb_params, train_lightgbm),
                                     ("xgboost", xgb_params, train_xgboost)):
        if params is None:
            continue
        for s in SEEDS:
            try:
                model, meta = trainer(X_train, y_train, X_valid, y_valid, params,
                                      seed=s, n_jobs=n_jobs)
            except Exception as exc:  # noqa: BLE001
                failures.append({"config": f"{params['name']}_seed{s}", "library": library,
                                 "error": f"{type(exc).__name__}: {exc}"})
                continue
            probabilities = model.predict_proba(X_valid)[:, 1]
            record = evaluate(y_valid, probabilities, f"{library} seed {s}")
            seed_rows.append({"model": library, "config": params["name"], "seed": s,
                              "roc_auc": record["roc_auc"], "pr_auc": record["pr_auc"],
                              "brier": record["brier"],
                              "train_seconds": meta["train_seconds"]})
            del model
            gc.collect()
    memory_trace.append({"stage": "seeds", "free_mb": free_mb()})

    del X_train, X_valid, X_full
    gc.collect()

    # ----------------------------------------------- XR decision + feature sets
    feature_set_rows: list[dict] = []
    xr_rows: list[dict] = []
    xr_columns = [c for c in full_columns if c.startswith("XR_")]
    no_xr_columns = [c for c in full_columns if not c.startswith("XR_")]

    for set_name in FEATURE_SETS:
        columns = select_columns(dev, set_name, cfg)
        X = as_category(dev, columns)
        model, meta = train_lightgbm(X.loc[train_mask], y_train, X.loc[valid_mask], y_valid,
                                     lgb_params, seed=seed, n_jobs=n_jobs)
        record = evaluate(y_valid, model.predict_proba(X.loc[valid_mask])[:, 1], set_name)
        feature_set_rows.append({"feature_set": set_name, "n_features": len(columns),
                                 "roc_auc": record["roc_auc"], "pr_auc": record["pr_auc"],
                                 "brier": record["brier"]})
        logger.info("feature set %-28s features=%-4d AUC=%.5f PR-AUC=%.5f",
                    set_name, len(columns), record["roc_auc"], record["pr_auc"])
        del model, X
        gc.collect()

    # The XR question needs several seeds: Phase 4 saw -0.00098 AUC from one
    # run, which is inside the noise band and cannot settle the decision.
    for label, columns in (("with_XR", full_columns), ("without_XR", no_xr_columns)):
        X = as_category(dev, columns)
        for s in SEEDS:
            model, _ = train_lightgbm(X.loc[train_mask], y_train, X.loc[valid_mask], y_valid,
                                      lgb_params, seed=s, n_jobs=n_jobs)
            record = evaluate(y_valid, model.predict_proba(X.loc[valid_mask])[:, 1], label)
            xr_rows.append({"variant": label, "seed": s, "n_features": len(columns),
                            "roc_auc": record["roc_auc"], "pr_auc": record["pr_auc"]})
            del model
            gc.collect()
        del X
        gc.collect()
        logger.info("XR variant %s done", label)
    memory_trace.append({"stage": "feature_sets", "free_mb": free_mb()})

    # -------------------------------------------------------------- figures
    roc_and_pr_curves(curves, figures / "10_roc_pr_curves.png")
    score_distributions(curves, figures / "11_score_distributions.png")
    confusion_matrices(curves, DEV_THRESHOLD, figures / "12_confusion_matrices.png")
    seed_table = pd.DataFrame(seed_rows)
    if not seed_table.empty:
        seed_stability(seed_table, figures / "13_seed_stability.png")

    # -------------------------------------------------------------- reports
    comparison = pd.DataFrame([{
        "model": r["label"], "n_features": r.get("n_features"),
        "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"], "ks": r["ks"], "gini": r["gini"],
        "brier": r["brier"], "log_loss": r["log_loss"],
        "calibration_slope": r["calibration_slope"], "mean_predicted": r["mean_predicted"],
        "train_seconds": r.get("train_seconds"),
        "single_row_ms": r.get("single_row_ms"),
    } for r in results]).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    comparison.to_csv(Path(cfg["paths.reports"]) / "model_comparison.csv", index=False)

    seed_summary = []
    if not seed_table.empty:
        for (model_name, config), group in seed_table.groupby(["model", "config"]):
            for metric in ("roc_auc", "pr_auc"):
                seed_summary.append({
                    "model": model_name, "config": config, "metric": metric,
                    "mean": float(group[metric].mean()), "std": float(group[metric].std(ddof=1)),
                    "min": float(group[metric].min()), "max": float(group[metric].max()),
                    "n_seeds": int(len(group)),
                })
        seed_table.to_csv(Path(cfg["paths.reports"]) / "seed_stability.csv", index=False)

    xr_table = pd.DataFrame(xr_rows)
    xr_decision = None
    if not xr_table.empty:
        grouped = xr_table.groupby("variant")[["roc_auc", "pr_auc"]].agg(["mean", "std"])
        with_auc = float(grouped.loc["with_XR", ("roc_auc", "mean")])
        without_auc = float(grouped.loc["without_XR", ("roc_auc", "mean")])
        with_pr = float(grouped.loc["with_XR", ("pr_auc", "mean")])
        without_pr = float(grouped.loc["without_XR", ("pr_auc", "mean")])
        xr_decision = {
            "with_XR_roc_auc_mean": with_auc, "without_XR_roc_auc_mean": without_auc,
            "with_XR_pr_auc_mean": with_pr, "without_XR_pr_auc_mean": without_pr,
            "delta_roc_auc": with_auc - without_auc,
            "delta_pr_auc": with_pr - without_pr,
            "n_seeds": len(SEEDS),
            "per_seed": xr_rows,
        }
        xr_table.to_csv(Path(cfg["paths.reports"]) / "xr_decision.csv", index=False)

    report = {
        "protocol": {
            "trained_on": "train", "evaluated_on": "valid",
            "test_rows_excluded": int(n_test_excluded),
            "test_touched": False,
            "dev_threshold": DEV_THRESHOLD,
            "seeds": SEEDS,
            "note": "no threshold selection, no profit computation, no calibration fitting",
        },
        "data": {
            "n_train": int(train_mask.sum()), "n_valid": int(valid_mask.sum()),
            "imbalance_ratio": imbalance_ratio,
            "n_features_full": len(full_columns),
            "n_features_linear": len(linear_columns),
            "n_xr_features": len(xr_columns),
        },
        "linear_pruning": pruning,
        "comparison": comparison.to_dict("records"),
        "grid_results": grid_results,
        "logistic_results": logistic_results,
        "class_weighting": weighting,
        "seed_stability": seed_rows,
        "seed_summary": seed_summary,
        "feature_sets": feature_set_rows,
        "xr_decision": xr_decision,
        "failures": failures,
        "artefacts": artefacts,
        "memory_trace": memory_trace,
        "runtime_seconds_total": round(time.perf_counter() - overall_start, 1),
    }
    write_json(report, metrics_dir / "model_benchmark.json")

    logger.info("=" * 78)
    logger.info("\n%s", comparison.head(14).to_string(index=False))
    logger.info("total runtime %.1f s", report["runtime_seconds_total"])
    if failures:
        logger.warning("%d experiment(s) failed - see report", len(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
