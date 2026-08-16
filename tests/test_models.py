"""Tests for the model layer.

The early-stopping test is a regression test for a real bug that produced a
plausible-looking wrong conclusion, which is the most dangerous kind.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.baseline import build_logistic_pipeline
from src.models.dataset import (
    FEATURE_SETS,
    find_near_constant,
    find_redundant_pairs,
    linear_feature_columns,
    select_columns,
)
from src.models.gbdt import train_lightgbm


class _Cfg(dict):
    """Minimal stand-in for the real Config object."""

    def __getitem__(self, key):
        return {"data.primary_key": "SK_ID_CURR", "data.target": "TARGET"}[key]


@pytest.fixture
def imbalanced_frame():
    """Synthetic data with a genuine signal and an 8% positive rate."""
    rng = np.random.default_rng(0)
    n = 6_000
    signal = rng.normal(size=n)
    noise = rng.normal(size=n)
    probability = 1 / (1 + np.exp(-(-2.9 + 1.1 * signal)))
    y = (rng.random(n) < probability).astype(int)
    return pd.DataFrame({
        "SK_ID_CURR": np.arange(n),
        "TARGET": y,
        "APP_SIGNAL": signal,
        "BUREAU_NOISE": noise,
        "BUREAU_SIGNAL_COPY": signal * 2.0 + 1.0,      # perfectly collinear
        "XR_EXTRA": rng.normal(size=n),
        "POS_CONSTANT": np.ones(n),
        "CAT": pd.Series(rng.choice(["a", "b", "c"], n)).astype("category"),
    })


# ---------------------------------------------------------------------------
# early-stopping regression
# ---------------------------------------------------------------------------

def test_weighted_lightgbm_does_not_stop_at_first_iteration(imbalanced_frame):
    """Regression test.

    LightGBM tracks its default binary_logloss alongside a requested eval
    metric, and the early-stopping callback fires on whichever stalls first.
    Under scale_pos_weight the weighted logloss degrades immediately, so
    training stopped at best_iteration=1 and produced AUC 0.722 on the real
    data - which reads as "class weighting breaks LightGBM" and is actually a
    stopping-rule artefact.

    train_lightgbm now pins metric="auc" and sets first_metric_only=True.
    """
    frame = imbalanced_frame
    columns = ["APP_SIGNAL", "BUREAU_NOISE"]
    split = 4_000
    X_train, X_valid = frame[columns].iloc[:split], frame[columns].iloc[split:]
    y_train = frame["TARGET"].to_numpy()[:split]
    y_valid = frame["TARGET"].to_numpy()[split:]

    ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    _, meta = train_lightgbm(
        X_train, y_train, X_valid, y_valid,
        {"name": "t", "num_leaves": 8, "learning_rate": 0.1, "min_child_samples": 50},
        seed=0, n_estimators=200, early_stopping_rounds=30, n_jobs=2,
        scale_pos_weight=ratio,
    )
    assert meta["best_iteration"] > 1, (
        "weighted training stopped at the first iteration - the early-stopping "
        "metric is being contaminated by binary_logloss again"
    )


def test_unweighted_and_weighted_reach_similar_rankings(imbalanced_frame):
    """Class weighting should barely move AUC. If it moves it a lot, something
    is wrong with the fit, not with the theory."""
    from sklearn.metrics import roc_auc_score

    frame = imbalanced_frame
    columns = ["APP_SIGNAL", "BUREAU_NOISE"]
    split = 4_000
    X_train, X_valid = frame[columns].iloc[:split], frame[columns].iloc[split:]
    y_train = frame["TARGET"].to_numpy()[:split]
    y_valid = frame["TARGET"].to_numpy()[split:]
    ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    params = {"name": "t", "num_leaves": 8, "learning_rate": 0.1, "min_child_samples": 50}
    plain, _ = train_lightgbm(X_train, y_train, X_valid, y_valid, params,
                              seed=0, n_estimators=200, early_stopping_rounds=30, n_jobs=2)
    weighted, _ = train_lightgbm(X_train, y_train, X_valid, y_valid, params,
                                 seed=0, n_estimators=200, early_stopping_rounds=30,
                                 n_jobs=2, scale_pos_weight=ratio)

    auc_plain = roc_auc_score(y_valid, plain.predict_proba(X_valid)[:, 1])
    auc_weighted = roc_auc_score(y_valid, weighted.predict_proba(X_valid)[:, 1])
    assert abs(auc_plain - auc_weighted) < 0.05


def test_weighting_inflates_predicted_probabilities(imbalanced_frame):
    """The expected cost of weighting: mean prediction leaves the base rate."""
    frame = imbalanced_frame
    columns = ["APP_SIGNAL", "BUREAU_NOISE"]
    split = 4_000
    X_train, X_valid = frame[columns].iloc[:split], frame[columns].iloc[split:]
    y_train = frame["TARGET"].to_numpy()[:split]
    y_valid = frame["TARGET"].to_numpy()[split:]
    ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    params = {"name": "t", "num_leaves": 8, "learning_rate": 0.1, "min_child_samples": 50}

    weighted, _ = train_lightgbm(X_train, y_train, X_valid, y_valid, params,
                                 seed=0, n_estimators=200, early_stopping_rounds=30,
                                 n_jobs=2, scale_pos_weight=ratio)
    mean_prediction = weighted.predict_proba(X_valid)[:, 1].mean()
    assert mean_prediction > 2 * y_valid.mean()


# ---------------------------------------------------------------------------
# feature-set selection and pruning
# ---------------------------------------------------------------------------

def test_feature_sets_are_nested(imbalanced_frame):
    cfg = _Cfg()
    app_only = set(select_columns(imbalanced_frame, "application_only", cfg))
    relational = set(select_columns(imbalanced_frame, "application_plus_relational", cfg))
    full = set(select_columns(imbalanced_frame, "full", cfg))
    assert app_only < relational < full


def test_xr_columns_only_in_full_set(imbalanced_frame):
    cfg = _Cfg()
    relational = select_columns(imbalanced_frame, "application_plus_relational", cfg)
    full = select_columns(imbalanced_frame, "full", cfg)
    assert not any(c.startswith("XR_") for c in relational)
    assert any(c.startswith("XR_") for c in full)


def test_unknown_feature_set_raises(imbalanced_frame):
    with pytest.raises(ValueError, match="unknown feature set"):
        select_columns(imbalanced_frame, "nonexistent", _Cfg())


def test_target_and_key_never_selected(imbalanced_frame):
    cfg = _Cfg()
    for name in FEATURE_SETS:
        columns = select_columns(imbalanced_frame, name, cfg)
        assert "TARGET" not in columns
        assert "SK_ID_CURR" not in columns


def test_near_constant_detection(imbalanced_frame):
    flagged = find_near_constant(imbalanced_frame, ["POS_CONSTANT", "APP_SIGNAL"])
    assert flagged == ["POS_CONSTANT"]


def test_redundant_pair_detection_drops_one_of_a_collinear_pair(imbalanced_frame):
    dropped, pairs = find_redundant_pairs(
        imbalanced_frame, ["APP_SIGNAL", "BUREAU_SIGNAL_COPY", "BUREAU_NOISE"]
    )
    assert len(dropped) == 1
    assert set(dropped) < {"APP_SIGNAL", "BUREAU_SIGNAL_COPY"}
    assert pairs[0]["r"] == pytest.approx(1.0, abs=1e-6)
    assert "BUREAU_NOISE" not in dropped


def test_linear_pruning_removes_both_kinds(imbalanced_frame):
    columns = ["APP_SIGNAL", "BUREAU_SIGNAL_COPY", "BUREAU_NOISE", "POS_CONSTANT"]
    mask = np.ones(len(imbalanced_frame), dtype=bool)
    kept, report = linear_feature_columns(imbalanced_frame, columns, mask)
    assert "POS_CONSTANT" not in kept
    assert report["n_near_constant_dropped"] == 1
    assert report["n_redundant_dropped"] == 1
    assert len(kept) == 2


# ---------------------------------------------------------------------------
# logistic pipeline
# ---------------------------------------------------------------------------

def test_logistic_pipeline_fits_and_handles_missing(imbalanced_frame):
    frame = imbalanced_frame.copy()
    frame.loc[:200, "APP_SIGNAL"] = np.nan          # imputer must cope

    pipeline = build_logistic_pipeline(["APP_SIGNAL", "BUREAU_NOISE"], ["CAT"], seed=0)
    pipeline.fit(frame[["APP_SIGNAL", "BUREAU_NOISE", "CAT"]], frame["TARGET"])
    probabilities = pipeline.predict_proba(frame[["APP_SIGNAL", "BUREAU_NOISE", "CAT"]])[:, 1]

    assert probabilities.shape == (len(frame),)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    assert not np.isnan(probabilities).any()


def test_logistic_pipeline_tolerates_unseen_category(imbalanced_frame):
    """An unknown category at scoring time must not raise - the API will meet
    values that were not in the training data."""
    frame = imbalanced_frame
    columns = ["APP_SIGNAL", "BUREAU_NOISE", "CAT"]
    pipeline = build_logistic_pipeline(["APP_SIGNAL", "BUREAU_NOISE"], ["CAT"], seed=0)
    pipeline.fit(frame[columns], frame["TARGET"])

    unseen = frame[columns].head(5).copy()
    unseen["CAT"] = pd.Series(["zzz"] * 5, index=unseen.index).astype("object")
    probabilities = pipeline.predict_proba(unseen)[:, 1]
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_unweighted_logistic_is_better_calibrated_than_balanced(imbalanced_frame):
    """class_weight='balanced' preserves ranking but inflates probabilities."""
    from sklearn.metrics import brier_score_loss

    frame = imbalanced_frame
    columns = ["APP_SIGNAL", "BUREAU_NOISE", "CAT"]
    y = frame["TARGET"]

    plain = build_logistic_pipeline(["APP_SIGNAL", "BUREAU_NOISE"], ["CAT"],
                                    class_weight=None, seed=0).fit(frame[columns], y)
    balanced = build_logistic_pipeline(["APP_SIGNAL", "BUREAU_NOISE"], ["CAT"],
                                       class_weight="balanced", seed=0).fit(frame[columns], y)

    brier_plain = brier_score_loss(y, plain.predict_proba(frame[columns])[:, 1])
    brier_balanced = brier_score_loss(y, balanced.predict_proba(frame[columns])[:, 1])
    assert brier_plain < brier_balanced
