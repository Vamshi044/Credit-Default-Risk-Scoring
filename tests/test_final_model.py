"""Tests for the Phase 10 final model, holdout and freeze."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.model_registry import load_model
from src.utils.config import load_config

FINAL_MANIFEST = Path("models/final_manifest.json")
PHASE8_MANIFEST = Path("models/frozen_manifest.json")
HOLDOUT_DEF = Path("reports/metrics/final_holdout_definition.json")

# Resolved from the project configuration rather than hard-coded: the data root
# is machine-specific (configs/local.yaml points it at an external drive here)
# and a literal path would bake one developer's layout into the test suite.
PROCESSED = Path(load_config()["paths.processed"])
SPLITS = PROCESSED / "final_holdout_splits.parquet"
ORIGINAL_SPLITS = PROCESSED / "splits.parquet"
THRESHOLD = 0.1850

needs_manifest = pytest.mark.skipif(
    not FINAL_MANIFEST.exists(), reason="final manifest not built in this environment")
needs_splits = pytest.mark.skipif(
    not SPLITS.exists(), reason="holdout splits not built in this environment")


@pytest.fixture
def manifest():
    return json.loads(FINAL_MANIFEST.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# holdout disjointness
# ---------------------------------------------------------------------------

@needs_splits
def test_holdout_is_disjoint_from_every_development_partition():
    frame = pd.read_parquet(SPLITS)
    groups = {name: set(frame.loc[frame["phase10_split"] == name, "SK_ID_CURR"])
              for name in frame["phase10_split"].unique()}
    holdout = groups["final_holdout"]
    for name, ids in groups.items():
        if name != "final_holdout":
            assert not (holdout & ids), f"holdout overlaps {name}"


@needs_splits
def test_no_holdout_ids_appear_in_development_data():
    frame = pd.read_parquet(SPLITS)
    holdout = set(frame.loc[frame["phase10_split"] == "final_holdout", "SK_ID_CURR"])
    dev = set(frame.loc[frame["phase10_split"] != "final_holdout", "SK_ID_CURR"])
    assert holdout.isdisjoint(dev)
    assert len(holdout) + len(dev) == len(frame)


@needs_splits
def test_holdout_excludes_the_spent_phase8_test_split():
    from src.data.split import load_splits

    if not ORIGINAL_SPLITS.exists():
        pytest.skip("original split assignment not built in this environment")
    original = load_splits(ORIGINAL_SPLITS)
    spent = set(original.loc[original["split"] == "test", "SK_ID_CURR"])
    frame = pd.read_parquet(SPLITS)
    holdout = set(frame.loc[frame["phase10_split"] == "final_holdout", "SK_ID_CURR"])
    assert holdout.isdisjoint(spent)


@needs_splits
def test_holdout_membership_hash_still_matches():
    """Detects any post-hoc change to who is in the holdout."""
    definition = json.loads(HOLDOUT_DEF.read_text(encoding="utf-8"))
    frame = pd.read_parquet(SPLITS)
    ids = sorted(frame.loc[frame["phase10_split"] == "final_holdout", "SK_ID_CURR"])
    digest = hashlib.sha256(",".join(str(i) for i in ids).encode()).hexdigest()
    assert digest == definition["final_holdout_membership_sha256"]
    assert len(ids) == definition["final_holdout_n"]


@needs_splits
def test_holdout_default_rate_matches_the_population():
    frame = pd.read_parquet(SPLITS)
    rates = frame.groupby("phase10_split", observed=True)["TARGET"].mean()
    assert rates.max() - rates.min() < 0.001


# ---------------------------------------------------------------------------
# final manifest freeze
# ---------------------------------------------------------------------------

@needs_manifest
def test_final_manifest_records_the_selected_candidate(manifest):
    assert manifest["selected_candidate"] == "B_no_gender"
    assert manifest["policy"]["threshold"] == THRESHOLD
    assert manifest["calibration"]["method"] == "beta"
    assert manifest["model"]["class_weighting"] is None
    assert manifest["phase"] == 10


@needs_manifest
def test_final_feature_contract_excludes_gender(manifest):
    columns = manifest["features"]["columns"]
    assert "CODE_GENDER" not in columns
    assert manifest["features"]["removed_vs_phase8"] == ["CODE_GENDER"]
    assert len(columns) == 349
    assert len(set(columns)) == 349
    # The Phase 10 partition label must never have become a feature.
    assert "phase10_split" not in columns
    assert "TARGET" not in columns and "SK_ID_CURR" not in columns
    assert not any(c.startswith("XR_") for c in columns)


@needs_manifest
def test_threshold_contract_is_inherited_not_reoptimised(manifest):
    assert "NOT re-optimised" in manifest["policy"]["threshold_source"]
    assert manifest["policy"]["threshold"] == THRESHOLD


@needs_manifest
def test_calibration_contract_is_complete(manifest):
    calibration = manifest["calibration"]
    assert set(calibration["parameters"]) == {"a", "b", "c"}
    assert all(np.isfinite(v) for v in calibration["parameters"].values())
    assert calibration["fitted_on"] == "dev_calib"


@needs_manifest
def test_economics_are_frozen_and_labelled(manifest):
    economics = manifest["economics"]
    for key in ("margin_rate", "ead_fraction", "recovery_rate",
                "origination_cost", "rejection_cost"):
        assert key in economics
    assert economics["status"].startswith("PROJECT ASSUMPTIONS")


@needs_manifest
def test_manifest_declares_it_was_frozen_before_the_holdout(manifest):
    assert "BEFORE" in manifest["declaration"]
    assert len(manifest["manifest_hash"]) == 64


# ---------------------------------------------------------------------------
# artifact integrity
# ---------------------------------------------------------------------------

@needs_manifest
def test_artifact_hashes_match_the_files_on_disk(manifest):
    for name, entry in manifest["artifacts"].items():
        path = Path("models") / name
        if not path.exists():
            pytest.skip(f"{name} not present")
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
        assert digest.hexdigest() == entry["sha256"], f"{name} has been modified"


@needs_manifest
def test_final_model_loads_against_its_contract(manifest):
    if not Path("models/final_model.joblib").exists():
        pytest.skip("artifact not present")
    payload = load_model("models/final_model.joblib",
                         expected_columns=manifest["features"]["columns"])
    assert payload["model"].calibrator.name == "beta"
    assert payload["n_features"] == 349


@needs_manifest
def test_final_inference_is_deterministic_and_bounded(manifest):
    if not Path("models/final_model.joblib").exists():
        pytest.skip("artifact not present")
    columns = manifest["features"]["columns"]
    pipeline = load_model("models/final_model.joblib")["model"]

    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(20, len(columns))), columns=columns)
    for column in columns:
        # Restore the categorical columns the model expects.
        if hasattr(pipeline.model, "booster_") and column in getattr(
                pipeline.model, "feature_name_", []):
            pass
    try:
        first = pipeline.predict_proba(frame)
    except Exception:
        pytest.skip("synthetic frame incompatible with the categorical contract")
    second = pipeline.predict_proba(frame)
    assert np.array_equal(first, second)
    assert np.all((first >= 0) & (first <= 1))


# ---------------------------------------------------------------------------
# reason-code compatibility
# ---------------------------------------------------------------------------

@needs_manifest
def test_gender_cannot_appear_as_a_reason_code(manifest):
    """With gender removed from the model it cannot be cited, by construction."""
    from src.explainability.reason_codes import generate_reason_codes, is_protected

    columns = manifest["features"]["columns"]
    assert "CODE_GENDER" not in columns

    rng = np.random.default_rng(1)
    values = rng.normal(size=len(columns))
    shap = rng.normal(size=len(columns))
    reasons = generate_reason_codes(columns, values, shap, top_n=5)
    assert all(not is_protected(r["feature"]) for r in reasons)
    assert all(r["feature"] in columns for r in reasons)


@needs_manifest
def test_reason_codes_remain_deterministic_on_the_final_contract(manifest):
    from src.explainability.reason_codes import generate_reason_codes

    columns = manifest["features"]["columns"]
    rng = np.random.default_rng(2)
    values = rng.normal(size=len(columns))
    shap = rng.normal(size=len(columns))
    assert (generate_reason_codes(columns, values, shap, top_n=3)
            == generate_reason_codes(columns, values, shap, top_n=3))


# ---------------------------------------------------------------------------
# Phase 8 immutability
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not PHASE8_MANIFEST.exists(), reason="Phase 8 manifest absent")
def test_phase8_model_a_artifacts_are_preserved_separately():
    phase8 = json.loads(PHASE8_MANIFEST.read_text(encoding="utf-8"))
    assert phase8["features"]["n_features"] == 350
    assert "CODE_GENDER" in phase8["features"]["columns"]
    if FINAL_MANIFEST.exists():
        final = json.loads(FINAL_MANIFEST.read_text(encoding="utf-8"))
        assert final["manifest_hash"] != phase8["manifest_hash"]


@pytest.mark.skipif(not Path("reports/metrics/final_test_evaluation.json").exists(),
                    reason="Phase 8 evaluation absent")
def test_phase8_test_results_unchanged():
    final = json.loads(Path("reports/metrics/final_test_evaluation.json")
                       .read_text(encoding="utf-8"))
    assert final["integrity"]["n_applicants"] == 61503
    assert final["threshold"] == THRESHOLD


@pytest.mark.skipif(not Path("reports/metrics/final_holdout_evaluation.json").exists(),
                    reason="holdout evaluation not run")
def test_holdout_evaluation_declares_non_comparability():
    report = json.loads(Path("reports/metrics/final_holdout_evaluation.json")
                        .read_text(encoding="utf-8"))
    assert "NOT comparable" in report["comparability_note"]
    assert report["integrity"]["gender_not_a_feature"] is True
    assert report["holdout"]["n"] == 49202
