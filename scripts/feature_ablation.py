"""Phase 4 step 5 - does each relational family actually add signal?

Feature families are expensive to build and to maintain, and "more features"
is not evidence of value. This script adds one family at a time and measures
what each contributes.

Protocol
--------
* Trained on the **train** split, evaluated on the **validation** split.
* The **test** split is not read.
* A deliberately lightweight LightGBM (300 trees, lr 0.05, early stopping) -
  this measures marginal information, not final model quality, and a tuned
  model here would waste an hour to answer a question a cheap one answers.
* One fixed seed. Differences below roughly 0.002 AUC should be treated as
  noise rather than signal; the report says so rather than ranking them.

Usage
-----
    python scripts/feature_ablation.py
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.split import load_splits  # noqa: E402
from src.evaluation.classification_metrics import evaluate_predictions  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("feature_ablation")

# Cumulative: each step adds one family to the previous set.
STEPS = [
    ("application only", ["APP_", "RAW"]),
    ("+ bureau", ["APP_", "RAW", "BUREAU_"]),
    ("+ previous applications", ["APP_", "RAW", "BUREAU_", "PREV_"]),
    ("+ installments", ["APP_", "RAW", "BUREAU_", "PREV_", "INST_"]),
    ("+ POS/cash", ["APP_", "RAW", "BUREAU_", "PREV_", "INST_", "POS_"]),
    ("+ credit card", ["APP_", "RAW", "BUREAU_", "PREV_", "INST_", "POS_", "CC_"]),
    ("full (+ cross-table)", ["APP_", "RAW", "BUREAU_", "PREV_", "INST_", "POS_", "CC_",
                              "XR_", "HAS_"]),
]

RELATIONAL_PREFIXES = ("BUREAU_", "PREV_", "INST_", "POS_", "CC_", "XR_", "HAS_")


def select_columns(all_columns: list[str], prefixes: list[str], key: str, target: str) -> list[str]:
    """Columns belonging to the requested families.

    ``RAW`` means the untouched application columns, which carry no prefix.
    """
    selected = []
    for column in all_columns:
        if column in (key, target):
            continue
        if column.startswith(RELATIONAL_PREFIXES):
            if any(column.startswith(p) for p in prefixes if p != "RAW"):
                selected.append(column)
        elif column.startswith("APP_"):
            if "APP_" in prefixes:
                selected.append(column)
        elif "RAW" in prefixes:
            selected.append(column)
    return selected


def prepare(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Encode categoricals for LightGBM without leaking across splits.

    Categories are derived from the column's own values in the full feature
    matrix, which is an unsupervised transformation - no target is involved -
    so it is safe to apply globally.
    """
    subset = frame[columns].copy()
    for column in subset.columns:
        if subset[column].dtype == "object" or isinstance(subset[column].dtype, pd.CategoricalDtype):
            subset[column] = subset[column].astype("category")
    return subset


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    key, target = cfg["data.primary_key"], cfg["data.target"]

    features_path = Path(cfg["paths.processed"]) / "features_train.parquet"
    if not features_path.exists():
        raise SystemExit(f"{features_path} not found. Run scripts/build_features.py first.")

    frame = pd.read_parquet(features_path)
    splits = load_splits(Path(cfg["paths.processed"]) / "splits.parquet")
    frame = frame.merge(splits[[key, "split"]], on=key, how="left", validate="one_to_one")

    train_mask = frame["split"] == "train"
    valid_mask = frame["split"] == "valid"
    logger.info("train %s, valid %s", f"{int(train_mask.sum()):,}", f"{int(valid_mask.sum()):,}")

    y_train = frame.loc[train_mask, target].to_numpy()
    y_valid = frame.loc[valid_mask, target].to_numpy()
    all_columns = [c for c in frame.columns if c not in (key, target, "split")]

    results = []
    previous_auc = None

    for label, prefixes in STEPS:
        columns = select_columns(all_columns, prefixes, key, target)
        if not columns:
            continue

        X = prepare(frame, columns)
        X_train = X.loc[train_mask]
        X_valid = X.loc[valid_mask]

        start = time.perf_counter()
        with timed(logger, f"ablation: {label} ({len(columns)} features)"):
            model = lgb.LGBMClassifier(
                objective="binary", n_estimators=300, learning_rate=0.05,
                num_leaves=31, min_child_samples=100, subsample=0.85, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=1.0, n_jobs=int(cfg["models.lightgbm.n_jobs"]),
                random_state=seed, verbose=-1,
            )
            model.fit(
                X_train, y_train,
                eval_set=[(X_valid, y_valid)], eval_metric="auc",
                callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)],
            )
        elapsed = time.perf_counter() - start

        probabilities = model.predict_proba(X_valid)[:, 1]
        metrics = evaluate_predictions(y_valid, probabilities, label=label)
        delta = None if previous_auc is None else metrics["roc_auc"] - previous_auc
        previous_auc = metrics["roc_auc"]

        results.append({
            "step": label,
            "n_features": len(columns),
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "ks": metrics["ks"],
            "gini": metrics["gini"],
            "delta_auc": delta,
            "best_iteration": int(model.best_iteration_ or 0),
            "seconds": round(elapsed, 1),
        })
        logger.info("%-26s features=%-4d AUC=%.5f  PR-AUC=%.5f  delta=%s",
                    label, len(columns), metrics["roc_auc"], metrics["pr_auc"],
                    f"{delta:+.5f}" if delta is not None else "  base")

        del X, X_train, X_valid, model
        gc.collect()

    table = pd.DataFrame(results)
    table.to_csv(Path(cfg["paths.reports"]) / "feature_ablation.csv", index=False)
    write_json({
        "protocol": {
            "trained_on": "train", "evaluated_on": "valid", "test_touched": False,
            "model": "LightGBM 300 trees, lr 0.05, early stopping 40",
            "seed": seed,
            "note": "single seed; AUC differences below ~0.002 are within noise",
        },
        "results": results,
    }, Path(cfg["paths.metrics"]) / "feature_ablation.json")

    logger.info("\n%s", table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
