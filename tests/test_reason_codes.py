"""Tests for reason codes and the frozen decision system."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.business.cost_model import decide_global
from src.explainability.reason_codes import (
    GENERIC_REASON,
    PROTECTED_FEATURES,
    REASON_RULES,
    classify_feature,
    generate_reason_codes,
    is_protected,
    reason_code_catalogue,
    validate_reason_codes,
)

FROZEN_THRESHOLD = 0.1850
MANIFEST = Path("models/frozen_manifest.json")


@pytest.fixture
def applicant():
    """A small feature vector with a deliberate mix of signals."""
    names = [
        "EXT_SOURCE_2", "APP_ANNUITY_TO_INCOME", "BUREAU_OVERDUE_RATIO",
        "INST_LATE_RATE", "CC_UTILISATION_MEAN", "CODE_GENDER",
        "APP_AGE_YEARS", "SOME_UNMAPPED_FEATURE",
    ]
    values = np.array([0.21, 0.42, 0.30, 0.25, 0.95, 1.0, 34.0, 7.0])
    #                  protective, then risk-increasing, incl. two protected
    shap = np.array([-0.40, 0.35, 0.30, 0.25, 0.20, 0.90, 0.80, 0.05])
    return names, values, shap


# ---------------------------------------------------------------------------
# mapping table
# ---------------------------------------------------------------------------

def test_every_rule_has_category_and_explanation():
    for rule in REASON_RULES:
        assert rule.match and rule.category and rule.explanation
        assert rule.category.isupper()
        assert len(rule.explanation) > 15


def test_catalogue_is_exported_for_audit():
    catalogue = reason_code_catalogue()
    assert len(catalogue) == len(REASON_RULES)
    assert set(catalogue[0]) == {"feature_pattern", "category", "explanation"}


def test_classify_is_deterministic_and_first_match_wins():
    for _ in range(5):
        assert classify_feature("EXT_SOURCE_2")[0] == "WEAK_EXTERNAL_SCORE"
    assert classify_feature("INST_LATE_RATE")[0] == "LATE_PAYMENTS"
    assert classify_feature("CC_UTILISATION_MEAN")[0] == "HIGH_UTILISATION"
    assert classify_feature("BUREAU_OVERDUE_RATIO")[0] == "BUREAU_DELINQUENCY"


def test_unmapped_feature_falls_back_rather_than_inventing():
    assert classify_feature("TOTALLY_UNKNOWN_COLUMN") == GENERIC_REASON


# ---------------------------------------------------------------------------
# protected attributes
# ---------------------------------------------------------------------------

def test_protected_features_are_recognised():
    for feature in PROTECTED_FEATURES:
        assert is_protected(feature)


def test_one_hot_expansions_of_protected_features_are_caught():
    assert is_protected("CODE_GENDER_F")
    assert is_protected("NAME_FAMILY_STATUS_Married")
    assert not is_protected("EXT_SOURCE_2")


def test_protected_features_never_appear_as_reasons(applicant):
    names, values, shap = applicant
    # CODE_GENDER and APP_AGE_YEARS carry the two LARGEST contributions here.
    reasons = generate_reason_codes(names, values, shap, top_n=5)
    cited = {r["feature"] for r in reasons}
    assert "CODE_GENDER" not in cited
    assert "APP_AGE_YEARS" not in cited
    assert all(not is_protected(f) for f in cited)


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------

def test_reasons_are_ordered_by_contribution(applicant):
    names, values, shap = applicant
    reasons = generate_reason_codes(names, values, shap, top_n=3)
    contributions = [r["shap_contribution"] for r in reasons]
    assert contributions == sorted(contributions, reverse=True)
    assert reasons[0]["rank"] == 1


def test_only_risk_increasing_features_are_cited(applicant):
    names, values, shap = applicant
    reasons = generate_reason_codes(names, values, shap, top_n=8)
    assert all(r["shap_contribution"] > 0 for r in reasons)
    # EXT_SOURCE_2 reduced risk here, so it must not be a decline reason.
    assert "EXT_SOURCE_2" not in {r["feature"] for r in reasons}


def test_generation_is_deterministic(applicant):
    names, values, shap = applicant
    first = generate_reason_codes(names, values, shap, top_n=3)
    second = generate_reason_codes(names, values, shap, top_n=3)
    assert first == second


def test_ties_are_broken_alphabetically():
    names = ["ZZZ_FEATURE", "AAA_FEATURE"]
    values = np.array([1.0, 1.0])
    shap = np.array([0.5, 0.5])          # exact tie
    reasons = generate_reason_codes(names, values, shap, top_n=2)
    assert reasons[0]["feature"] == "AAA_FEATURE"


def test_one_reason_per_category():
    """Three phrasings of 'you pay late' is a worse notice than three causes."""
    names = ["INST_LATE_RATE", "INST_LATE_COUNT", "INST_DELAY_MEAN", "CC_UTILISATION_MEAN"]
    values = np.array([0.3, 5.0, 12.0, 0.9])
    shap = np.array([0.40, 0.35, 0.30, 0.10])
    reasons = generate_reason_codes(names, values, shap, top_n=3)
    categories = [r["category"] for r in reasons]
    assert len(categories) == len(set(categories))
    assert "HIGH_UTILISATION" in categories


def test_min_contribution_filters_noise(applicant):
    names, values, shap = applicant
    assert generate_reason_codes(names, values, shap, top_n=8, min_contribution=0.5) == []


def test_missing_feature_value_is_flagged():
    names = ["EXT_SOURCE_1"]
    reasons = generate_reason_codes(names, np.array([np.nan]), np.array([0.5]), top_n=1)
    assert reasons[0]["feature_missing"] is True
    assert reasons[0]["feature_value"] is None


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="length mismatch"):
        generate_reason_codes(["A", "B"], np.array([1.0]), np.array([0.1, 0.2]))


def test_validation_confirms_every_property(applicant):
    names, values, shap = applicant
    reasons = generate_reason_codes(names, values, shap, top_n=3)
    checks = validate_reason_codes(reasons, names)
    assert len(checks) == len(reasons)
    for check in checks:
        assert check["feature_exists"]
        assert check["contribution_increases_risk"]
        assert check["category_matches_mapping"]
        assert check["explanation_matches_mapping"]
        assert check["not_protected"]


def test_validation_detects_an_unknown_feature(applicant):
    names, values, shap = applicant
    reasons = generate_reason_codes(names, values, shap, top_n=1)
    checks = validate_reason_codes(reasons, ["a_completely_different_column"])
    assert checks[0]["feature_exists"] is False


# ---------------------------------------------------------------------------
# frozen policy
# ---------------------------------------------------------------------------

def test_policy_decision_rule_is_strict_less_than():
    p = np.array([FROZEN_THRESHOLD - 1e-9, FROZEN_THRESHOLD, FROZEN_THRESHOLD + 1e-9])
    assert decide_global(p, FROZEN_THRESHOLD).tolist() == [True, False, False]


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not built in this environment")
def test_frozen_manifest_matches_the_agreed_policy():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["policy"]["threshold"] == FROZEN_THRESHOLD
    assert manifest["calibration"]["method"] == "beta"
    assert manifest["model"]["config_name"] == "lgb_regularised"
    assert manifest["model"]["class_weighting"] is None
    assert manifest["features"]["n_features"] == 350


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not built in this environment")
def test_frozen_feature_contract_excludes_xr_and_has_no_duplicates():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    columns = manifest["features"]["columns"]
    assert len(columns) == 350
    assert len(set(columns)) == 350
    assert not any(c.startswith("XR_") for c in columns)
    assert "TARGET" not in columns
    assert "SK_ID_CURR" not in columns


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not built in this environment")
def test_manifest_records_economics_and_seeds():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for key in ("margin_rate", "ead_fraction", "recovery_rate",
                "origination_cost", "rejection_cost"):
        assert key in manifest["economics"]
    assert manifest["economics"]["status"].startswith("PROJECT ASSUMPTIONS")
    assert manifest["seeds"]["global"] == 42
    assert len(manifest["manifest_hash"]) == 64


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not built in this environment")
def test_manifest_records_calibration_parameters():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parameters = manifest["calibration"]["parameters"]
    assert set(parameters) == {"a", "b", "c"}
    assert all(np.isfinite(v) for v in parameters.values())


@pytest.mark.skipif(not Path("models/calibrated_model.joblib").exists(),
                    reason="artifact not built in this environment")
def test_saved_pipeline_reloads_and_matches_contract():
    from src.models.model_registry import load_model

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    payload = load_model("models/calibrated_model.joblib",
                         expected_columns=manifest["features"]["columns"])
    assert payload["model"].calibrator.name == "beta"
    assert payload["n_features"] == 350
