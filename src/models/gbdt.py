"""LightGBM and XGBoost candidates.

Both are gradient-boosted trees and both are treated as first-class
candidates. They differ in ways that matter here:

* **Missing values.** LightGBM and XGBoost both route NaN natively. That is
  worth a lot on this matrix, where mean missingness is 20.13% and the
  ``CC_`` family is 73.59% missing *because only 28.26% of applicants hold a
  card*. Imputing that would replace "no credit card" with a fabricated
  balance.
* **Categoricals.** LightGBM has had native categorical splits for years;
  XGBoost gained them behind ``enable_categorical`` with ``tree_method="hist"``.
  Both consume the pandas ``category`` dtype directly, so neither needs
  one-hot encoding and the two see the same information.

Grids are small and principled rather than exhaustive. The brief asked for a
controlled search, and on this hardware a large sweep would cost hours to move
AUC by less than the seed-to-seed noise measured in Phase 4.
"""

from __future__ import annotations

import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Conservative complexity throughout: 8% prevalence with ~14k positives in the
# training split does not support deep trees, and the Phase 4 ablation showed
# the signal is diffuse rather than concentrated in a few interactions.
LIGHTGBM_GRID: list[dict[str, Any]] = [
    {"name": "lgb_shallow", "num_leaves": 16, "learning_rate": 0.05, "min_child_samples": 200,
     "colsample_bytree": 0.7, "subsample": 0.85, "reg_lambda": 1.0},
    {"name": "lgb_default", "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 100,
     "colsample_bytree": 0.7, "subsample": 0.85, "reg_lambda": 1.0},
    {"name": "lgb_wide", "num_leaves": 64, "learning_rate": 0.05, "min_child_samples": 100,
     "colsample_bytree": 0.6, "subsample": 0.85, "reg_lambda": 5.0},
    {"name": "lgb_slow", "num_leaves": 31, "learning_rate": 0.02, "min_child_samples": 150,
     "colsample_bytree": 0.6, "subsample": 0.85, "reg_lambda": 5.0},
    {"name": "lgb_regularised", "num_leaves": 24, "learning_rate": 0.03, "min_child_samples": 300,
     "colsample_bytree": 0.5, "subsample": 0.8, "reg_lambda": 20.0, "reg_alpha": 1.0},
]

XGBOOST_GRID: list[dict[str, Any]] = [
    {"name": "xgb_shallow", "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 30,
     "colsample_bytree": 0.7, "subsample": 0.85, "reg_lambda": 1.0},
    {"name": "xgb_default", "max_depth": 6, "learning_rate": 0.05, "min_child_weight": 30,
     "colsample_bytree": 0.7, "subsample": 0.85, "reg_lambda": 1.0},
    {"name": "xgb_deep", "max_depth": 8, "learning_rate": 0.05, "min_child_weight": 50,
     "colsample_bytree": 0.6, "subsample": 0.8, "reg_lambda": 5.0},
    {"name": "xgb_slow", "max_depth": 6, "learning_rate": 0.02, "min_child_weight": 50,
     "colsample_bytree": 0.6, "subsample": 0.85, "reg_lambda": 5.0},
    {"name": "xgb_regularised", "max_depth": 5, "learning_rate": 0.03, "min_child_weight": 100,
     "colsample_bytree": 0.5, "subsample": 0.8, "reg_lambda": 20.0, "reg_alpha": 1.0},
]


def train_lightgbm(
    X_train: pd.DataFrame, y_train: np.ndarray,
    X_valid: pd.DataFrame, y_valid: np.ndarray,
    params: dict[str, Any],
    *,
    seed: int = 42,
    n_estimators: int = 3000,
    early_stopping_rounds: int = 150,
    n_jobs: int = 6,
    scale_pos_weight: float | None = None,
) -> tuple[lgb.LGBMClassifier, dict[str, Any]]:
    """Fit one LightGBM configuration with early stopping on validation."""
    settings = {k: v for k, v in params.items() if k != "name"}
    model = lgb.LGBMClassifier(
        objective="binary",
        # `metric="auc"` REPLACES LightGBM's default binary_logloss rather than
        # adding to it. This matters more than it looks.
        #
        # Passing only eval_metric="auc" leaves logloss tracked as well, and the
        # early-stopping callback fires on whichever metric stalls first. Under
        # scale_pos_weight the weighted validation logloss degrades from the
        # first iteration, so training stopped at best_iteration=1 and the model
        # scored AUC 0.722 - which looks exactly like "class weighting destroys
        # LightGBM" and is actually a stopping-rule artefact. With the metric
        # pinned, the weighted model reaches AUC 0.787, matching XGBoost.
        metric="auc",
        n_estimators=n_estimators,
        subsample_freq=1,
        n_jobs=n_jobs,
        random_state=seed,
        verbose=-1,
        scale_pos_weight=scale_pos_weight,
        **settings,
    )

    start = time.perf_counter()
    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False,
                                      first_metric_only=True),
                   lgb.log_evaluation(0)],
    )
    train_seconds = time.perf_counter() - start

    meta = {
        "library": "lightgbm",
        "config": params.get("name", "lightgbm"),
        "params": settings,
        "seed": seed,
        "scale_pos_weight": scale_pos_weight,
        "best_iteration": int(model.best_iteration_ or n_estimators),
        "train_seconds": round(train_seconds, 2),
        "n_trees": int(model.booster_.num_trees()),
    }
    return model, meta


def train_xgboost(
    X_train: pd.DataFrame, y_train: np.ndarray,
    X_valid: pd.DataFrame, y_valid: np.ndarray,
    params: dict[str, Any],
    *,
    seed: int = 42,
    n_estimators: int = 3000,
    early_stopping_rounds: int = 150,
    n_jobs: int = 6,
    scale_pos_weight: float | None = None,
) -> tuple[xgb.XGBClassifier, dict[str, Any]]:
    """Fit one XGBoost configuration with early stopping on validation.

    ``max_bin`` is reduced from the default 256. The histogram builder holds
    ``n_features x max_bin`` accumulators, and on a 355-column matrix with
    roughly 1.2 GB free that is the difference between fitting and swapping.
    """
    settings = {k: v for k, v in params.items() if k != "name"}
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        max_bin=128,
        enable_categorical=True,
        n_estimators=n_estimators,
        early_stopping_rounds=early_stopping_rounds,
        n_jobs=n_jobs,
        random_state=seed,
        scale_pos_weight=scale_pos_weight if scale_pos_weight else 1.0,
        verbosity=0,
        **settings,
    )

    start = time.perf_counter()
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
    train_seconds = time.perf_counter() - start

    meta = {
        "library": "xgboost",
        "config": params.get("name", "xgboost"),
        "params": settings,
        "seed": seed,
        "scale_pos_weight": scale_pos_weight,
        "best_iteration": int(getattr(model, "best_iteration", n_estimators) or n_estimators),
        "train_seconds": round(train_seconds, 2),
        "max_bin": 128,
    }
    return model, meta


def measure_inference(model, X: pd.DataFrame, *, repeats: int = 3) -> dict[str, float]:
    """Batch and single-row scoring latency.

    Single-row latency is the number that matters for the API: a lender scores
    one applicant per request, and per-row cost at batch size 1 is dominated by
    fixed overhead rather than by throughput.
    """
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_proba(X)
        timings.append(time.perf_counter() - start)
    batch_seconds = float(np.median(timings))

    single = X.iloc[[0]]
    single_timings = []
    for _ in range(20):
        start = time.perf_counter()
        model.predict_proba(single)
        single_timings.append(time.perf_counter() - start)

    return {
        "batch_rows": int(len(X)),
        "batch_seconds": round(batch_seconds, 3),
        "rows_per_second": round(len(X) / batch_seconds, 1) if batch_seconds > 0 else None,
        "single_row_ms": round(float(np.median(single_timings)) * 1000, 3),
    }
