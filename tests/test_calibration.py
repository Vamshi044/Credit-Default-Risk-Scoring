"""Tests for probability calibration and the calibrated inference pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.calibration.calibrator import (
    CALIBRATORS,
    BetaCalibrator,
    CalibratedModel,
    IdentityCalibrator,
    IsotonicCalibrator,
    SigmoidCalibrator,
    build_calibrator,
    logit,
    tail_calibration,
)
from src.data.split import make_splits, split_summary
from src.models.model_registry import load_model, save_model


@pytest.fixture
def miscalibrated():
    """Scores that rank well but are systematically over-confident.

    Built by squashing true probabilities through a power transform, which
    preserves order and breaks the probability scale - exactly the failure a
    calibrator is meant to repair.
    """
    rng = np.random.default_rng(0)
    n = 20_000
    p_true = rng.beta(1.5, 17.0, n)
    y = (rng.random(n) < p_true).astype(int)
    p_raw = np.clip(p_true**0.6 * 1.4, 1e-6, 1 - 1e-6)
    half = n // 2
    return (p_raw[:half], y[:half]), (p_raw[half:], y[half:])


class _StubModel:
    """Returns a stored column as the positive-class probability."""

    def __init__(self, column: str = "score") -> None:
        self.column = column

    def predict_proba(self, X):
        p = X[self.column].to_numpy(dtype="float64")
        return np.column_stack([1 - p, p])


# ---------------------------------------------------------------------------
# probability bounds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(CALIBRATORS))
def test_output_stays_in_unit_interval(name, miscalibrated):
    (p_fit, y_fit), (p_eval, _) = miscalibrated
    calibrator = build_calibrator(name).fit(p_fit, y_fit)
    out = calibrator.transform(p_eval)
    assert np.all(out >= 0.0) and np.all(out <= 1.0)
    assert not np.isnan(out).any()
    assert out.shape == p_eval.shape


@pytest.mark.parametrize("name", sorted(CALIBRATORS))
def test_extreme_inputs_do_not_produce_nan(name, miscalibrated):
    """0 and 1 must survive: logit and log both blow up without clipping."""
    (p_fit, y_fit), _ = miscalibrated
    calibrator = build_calibrator(name).fit(p_fit, y_fit)
    out = calibrator.transform(np.array([0.0, 1e-12, 0.5, 1 - 1e-12, 1.0]))
    assert np.all(np.isfinite(out))
    assert np.all((out >= 0) & (out <= 1))


def test_logit_handles_boundary_values():
    values = logit(np.array([0.0, 0.5, 1.0]))
    assert np.all(np.isfinite(values))
    assert values[1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# the transformation itself
# ---------------------------------------------------------------------------

def test_identity_calibrator_is_a_no_op(miscalibrated):
    (p_fit, y_fit), (p_eval, _) = miscalibrated
    out = IdentityCalibrator().fit(p_fit, y_fit).transform(p_eval)
    assert out == pytest.approx(p_eval, abs=1e-12)


@pytest.mark.parametrize("cls", [SigmoidCalibrator, IsotonicCalibrator, BetaCalibrator])
def test_calibration_is_monotone(cls, miscalibrated):
    """Every mapping here must be non-decreasing - that is what guarantees
    ranking is preserved."""
    (p_fit, y_fit), _ = miscalibrated
    calibrator = cls().fit(p_fit, y_fit)
    grid = np.linspace(0.001, 0.999, 500)
    out = calibrator.transform(grid)
    assert np.all(np.diff(out) >= -1e-12)


@pytest.mark.parametrize("cls", [SigmoidCalibrator, BetaCalibrator])
def test_smooth_calibrators_preserve_ranking_exactly(cls, miscalibrated):
    """Strictly monotone mappings leave ROC-AUC unchanged."""
    from sklearn.metrics import roc_auc_score

    (p_fit, y_fit), (p_eval, y_eval) = miscalibrated
    calibrated = cls().fit(p_fit, y_fit).transform(p_eval)
    assert roc_auc_score(y_eval, calibrated) == pytest.approx(
        roc_auc_score(y_eval, p_eval), abs=1e-9
    )


def test_isotonic_collapses_distinct_values(miscalibrated):
    """Isotonic maps to a step function, so it creates ties.

    This is not a defect but it has a cost: tied scores cannot be ranked
    against each other, which is why isotonic can lose PR-AUC even though it is
    monotone. Measured on the real data: PR-AUC 0.2676 against 0.2764 for the
    smooth mappings.
    """
    (p_fit, y_fit), (p_eval, _) = miscalibrated
    calibrated = IsotonicCalibrator().fit(p_fit, y_fit).transform(p_eval)
    assert len(np.unique(calibrated)) < len(np.unique(p_eval)) / 10


def test_calibration_improves_a_miscalibrated_score(miscalibrated):
    from sklearn.metrics import brier_score_loss

    (p_fit, y_fit), (p_eval, y_eval) = miscalibrated
    raw = brier_score_loss(y_eval, p_eval)
    for cls in (SigmoidCalibrator, IsotonicCalibrator, BetaCalibrator):
        calibrated = cls().fit(p_fit, y_fit).transform(p_eval)
        assert brier_score_loss(y_eval, calibrated) < raw


def test_unfitted_calibrator_raises():
    for cls in (SigmoidCalibrator, IsotonicCalibrator, BetaCalibrator):
        with pytest.raises(RuntimeError, match="not fitted"):
            cls().transform(np.array([0.1, 0.2]))


def test_unknown_calibrator_name_raises():
    with pytest.raises(ValueError, match="unknown calibrator"):
        build_calibrator("platt_but_misspelled")


# ---------------------------------------------------------------------------
# leakage
# ---------------------------------------------------------------------------

def test_calibration_and_evaluation_rows_are_disjoint():
    """The split the pipeline relies on must actually partition the data."""
    rng = np.random.default_rng(1)
    n = 50_000
    ids = pd.Series(np.arange(n))
    y = pd.Series((rng.random(n) < 0.08).astype(int))

    splits = make_splits(ids, y, test_size=0.2, calib_size=0.15, valid_size=0.15,
                         seed=42, stratify=True)
    groups = {name: set(splits.loc[splits["split"] == name, "SK_ID_CURR"])
              for name in ("train", "valid", "calib", "test")}

    assert not (groups["calib"] & groups["valid"]), "calibration rows leak into evaluation"
    assert not (groups["train"] & groups["calib"])
    assert not (groups["train"] & groups["valid"])
    assert not (groups["test"] & (groups["train"] | groups["valid"] | groups["calib"]))
    assert sum(len(g) for g in groups.values()) == n


def test_fitting_and_evaluating_on_the_same_rows_looks_better_than_it_is():
    """Demonstrates why the split matters.

    Isotonic scored in-sample beats isotonic scored out-of-sample, because the
    step function has partly memorised its own fitting data. If this test ever
    fails, the leakage guard has stopped being meaningful.
    """
    from sklearn.metrics import brier_score_loss

    rng = np.random.default_rng(3)
    n = 4_000                                   # small, so overfitting shows
    p_true = rng.beta(1.5, 17.0, n)
    y = (rng.random(n) < p_true).astype(int)
    p_raw = np.clip(p_true**0.6 * 1.4, 1e-6, 1 - 1e-6)

    fit_slice, eval_slice = slice(0, n // 2), slice(n // 2, n)
    calibrator = IsotonicCalibrator().fit(p_raw[fit_slice], y[fit_slice])

    in_sample = brier_score_loss(y[fit_slice], calibrator.transform(p_raw[fit_slice]))
    out_of_sample = brier_score_loss(y[eval_slice], calibrator.transform(p_raw[eval_slice]))
    assert in_sample < out_of_sample


def test_split_assignment_is_reproducible():
    rng = np.random.default_rng(2)
    n = 20_000
    ids = pd.Series(np.arange(n))
    y = pd.Series((rng.random(n) < 0.08).astype(int))

    kwargs = {"test_size": 0.2, "calib_size": 0.15, "valid_size": 0.15, "stratify": True}
    first = make_splits(ids, y, seed=42, **kwargs)
    second = make_splits(ids, y, seed=42, **kwargs)
    different = make_splits(ids, y, seed=7, **kwargs)

    assert first["split"].tolist() == second["split"].tolist()
    assert first["split"].tolist() != different["split"].tolist()


def test_stratification_holds_the_default_rate_across_splits():
    rng = np.random.default_rng(4)
    n = 60_000
    ids = pd.Series(np.arange(n))
    y = pd.Series((rng.random(n) < 0.08).astype(int))
    summary = split_summary(make_splits(ids, y, test_size=0.2, calib_size=0.15,
                                        valid_size=0.15, seed=42, stratify=True))
    spread = summary["default_rate"].max() - summary["default_rate"].min()
    assert spread < 0.005


# ---------------------------------------------------------------------------
# the served pipeline
# ---------------------------------------------------------------------------

@pytest.fixture
def calibrated_pipeline(miscalibrated):
    (p_fit, y_fit), (p_eval, _) = miscalibrated
    frame = pd.DataFrame({"score": p_eval, "unused": np.zeros(len(p_eval))})
    calibrator = BetaCalibrator().fit(p_fit, y_fit)
    return CalibratedModel(_StubModel(), calibrator, ["score", "unused"]), frame


def test_pipeline_applies_model_then_calibrator(calibrated_pipeline):
    pipeline, frame = calibrated_pipeline
    raw = pipeline.predict_raw(frame)
    calibrated = pipeline.predict_proba(frame)
    assert raw == pytest.approx(frame["score"].to_numpy())
    assert calibrated == pytest.approx(pipeline.calibrator.transform(raw))
    assert not np.allclose(raw, calibrated)


def test_pipeline_inference_is_deterministic(calibrated_pipeline):
    pipeline, frame = calibrated_pipeline
    first = pipeline.predict_proba(frame)
    second = pipeline.predict_proba(frame)
    assert np.array_equal(first, second)


def test_pipeline_rejects_missing_features(calibrated_pipeline):
    pipeline, frame = calibrated_pipeline
    with pytest.raises(ValueError, match="required feature"):
        pipeline.predict_proba(frame.drop(columns=["unused"]))


def test_pipeline_is_insensitive_to_column_order(calibrated_pipeline):
    """Reordered inputs must produce identical output - the contract realigns."""
    pipeline, frame = calibrated_pipeline
    shuffled = frame[["unused", "score"]]
    assert np.array_equal(pipeline.predict_proba(frame), pipeline.predict_proba(shuffled))


def test_saved_and_loaded_pipeline_agree(calibrated_pipeline, tmp_path):
    pipeline, frame = calibrated_pipeline
    before = pipeline.predict_proba(frame)

    path = tmp_path / "calibrated.joblib"
    save_model(pipeline, path, feature_columns=pipeline.feature_columns,
               metadata={"calibration_method": "beta"})
    payload = load_model(path, expected_columns=pipeline.feature_columns)
    after = payload["model"].predict_proba(frame)

    assert np.array_equal(before, after)
    assert payload["metadata"]["calibration_method"] == "beta"
    assert payload["n_features"] == 2


def test_load_model_detects_feature_contract_mismatch(calibrated_pipeline, tmp_path):
    pipeline, _ = calibrated_pipeline
    path = tmp_path / "m.joblib"
    save_model(pipeline, path, feature_columns=pipeline.feature_columns)
    with pytest.raises(ValueError, match="feature contract mismatch"):
        load_model(path, expected_columns=["score", "something_else"])


def test_artifact_carries_provenance(calibrated_pipeline, tmp_path):
    pipeline, _ = calibrated_pipeline
    path = tmp_path / "m.joblib"
    save_model(pipeline, path, feature_columns=pipeline.feature_columns)
    payload = joblib.load(path)
    assert "provenance" in payload
    assert "packages" in payload["provenance"]
    assert payload["provenance"]["packages"]["lightgbm"]


# ---------------------------------------------------------------------------
# tail diagnostics
# ---------------------------------------------------------------------------

def test_tail_calibration_selects_the_riskiest_slices(miscalibrated):
    _, (p_eval, y_eval) = miscalibrated
    rows = tail_calibration(y_eval, p_eval, fractions=(0.01, 0.10))
    assert rows[0]["n"] == max(1, round(0.01 * len(p_eval)))
    # The riskiest 1% must have a higher observed default rate than the top 10%.
    assert rows[0]["observed_rate"] > rows[1]["observed_rate"]
    assert rows[0]["mean_predicted"] > rows[1]["mean_predicted"]


def test_tail_ratio_reports_over_prediction(miscalibrated):
    _, (p_eval, y_eval) = miscalibrated
    rows = tail_calibration(y_eval, p_eval, fractions=(0.05,))
    row = rows[0]
    assert row["predicted_over_observed"] == pytest.approx(
        row["mean_predicted"] / row["observed_rate"]
    )
    assert row["difference"] == pytest.approx(row["mean_predicted"] - row["observed_rate"])


def test_artifacts_exist_after_calibration_run():
    """Skips cleanly on a fresh clone where the pipeline has not been run."""
    models = Path("models")
    expected = ["calibrated_model.joblib", "calibrator.joblib", "lightgbm_no_xr.joblib"]
    if not all((models / name).exists() for name in expected):
        pytest.skip("calibration artifacts not built in this environment")

    payload = load_model(models / "calibrated_model.joblib")
    assert payload["metadata"]["calibration_method"] in CALIBRATORS
    assert payload["n_features"] == 350
    assert not any(c.startswith("XR_") for c in payload["feature_columns"])
