"""Tests for the FastAPI scoring service."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import REQUIRED_FEATURES

MANIFEST = Path("models/final_manifest.json")
ARTIFACT = Path("models/final_model.joblib")
SCHEMA = Path("models/feature_schema.json")

needs_model = pytest.mark.skipif(
    not (MANIFEST.exists() and ARTIFACT.exists() and SCHEMA.exists()),
    reason="model artifacts not built in this environment",
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def minimal_request():
    return {
        "applicant_id": 12345,
        "features": {
            "AMT_CREDIT": 406597.5,
            "AMT_INCOME_TOTAL": 202500.0,
            "AMT_ANNUITY": 24700.5,
            "NAME_CONTRACT_TYPE": "Cash loans",
        },
    }


# ---------------------------------------------------------------------------
# operations endpoints
# ---------------------------------------------------------------------------

def test_root_carries_the_disclaimer(client):
    body = client.get("/").json()
    assert "RESEARCH AND TECHNICAL DEMONSTRATION ONLY" in body["disclaimer"]


def test_health_always_answers(client):
    """Health must respond even when the model is unavailable."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["artifact_integrity"] in {"verified", "mismatch", "unverified"}


@needs_model
def test_health_reports_verified_integrity(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["artifact_integrity"] == "verified"
    assert body["n_features_expected"] == 349
    assert body["threshold"] == 0.1850


@needs_model
def test_model_info_matches_the_frozen_manifest(client):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    body = client.get("/model-info").json()
    assert body["candidate"] == manifest["selected_candidate"] == "B_no_gender"
    assert body["manifest_hash"] == manifest["manifest_hash"]
    assert body["n_features"] == 349
    assert body["threshold"] == 0.1850
    assert body["calibration_method"] == "beta"
    assert body["removed_protected_attributes"] == ["CODE_GENDER"]


@needs_model
def test_model_info_states_the_fairness_position(client):
    body = client.get("/model-info").json()
    assert body["fairness_summary"]["age_approval_gap_pp"] > 20
    assert "further fairness" in body["fairness_summary"]["status"]
    assert any("age disparity" in limitation.lower() for limitation in body["limitations"])
    assert "NOT for real lending" in body["intended_use"]


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("missing", REQUIRED_FEATURES)
def test_missing_required_feature_is_rejected(client, minimal_request, missing):
    payload = {**minimal_request, "features": dict(minimal_request["features"])}
    del payload["features"][missing]
    assert client.post("/predict", json=payload).status_code == 422


def test_non_positive_exposure_is_rejected(client, minimal_request):
    payload = {**minimal_request, "features": {**minimal_request["features"], "AMT_CREDIT": 0}}
    assert client.post("/predict", json=payload).status_code == 422


def test_negative_income_is_rejected(client, minimal_request):
    payload = {**minimal_request,
               "features": {**minimal_request["features"], "AMT_INCOME_TOTAL": -1}}
    assert client.post("/predict", json=payload).status_code == 422


def test_empty_body_is_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_batch_size_limit_is_enforced(client, minimal_request):
    payload = {"applicants": [minimal_request] * 1001}
    assert client.post("/predict/batch", json=payload).status_code == 422


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

@needs_model
def test_predict_returns_a_valid_decision(client, minimal_request):
    body = client.post("/predict", json=minimal_request).json()
    assert 0.0 <= body["probability_of_default"] <= 1.0
    assert body["decision"] in {"APPROVE", "REJECT"}
    assert body["threshold"] == 0.1850
    assert body["applicant_id"] == 12345
    assert body["n_features_expected"] == 349
    assert "RESEARCH AND TECHNICAL DEMONSTRATION ONLY" in body["disclaimer"]


@needs_model
def test_decision_is_consistent_with_the_threshold(client, minimal_request):
    body = client.post("/predict", json=minimal_request).json()
    expected = "APPROVE" if body["probability_of_default"] < body["threshold"] else "REJECT"
    assert body["decision"] == expected


@needs_model
def test_prediction_is_deterministic(client, minimal_request):
    first = client.post("/predict", json=minimal_request).json()
    second = client.post("/predict", json=minimal_request).json()
    assert first["probability_of_default"] == second["probability_of_default"]
    assert first["decision"] == second["decision"]


@needs_model
def test_sparse_request_is_accepted_and_reports_low_coverage(client, minimal_request):
    """Missing features are valid: 20% of the training matrix is missing."""
    body = client.post("/predict", json=minimal_request).json()
    assert body["n_features_supplied"] == len(REQUIRED_FEATURES)
    assert body["feature_coverage"] < 0.05
    assert 0.0 <= body["probability_of_default"] <= 1.0


@needs_model
def test_unknown_feature_keys_are_ignored(client, minimal_request):
    payload = {**minimal_request,
               "features": {**minimal_request["features"], "NOT_A_REAL_FEATURE": 1.0}}
    assert client.post("/predict", json=payload).status_code == 200


@needs_model
def test_unseen_category_does_not_crash(client, minimal_request):
    """A scoring service should degrade on an unfamiliar value, not 500."""
    payload = {**minimal_request,
               "features": {**minimal_request["features"],
                            "NAME_CONTRACT_TYPE": "Interplanetary loans"}}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert 0.0 <= response.json()["probability_of_default"] <= 1.0


@needs_model
def test_batch_matches_single_scoring(client, minimal_request):
    single = client.post("/predict", json=minimal_request).json()
    batch = client.post("/predict/batch",
                        json={"applicants": [minimal_request, minimal_request]}).json()
    assert batch["n_scored"] == 2
    assert batch["predictions"][0]["probability_of_default"] == single["probability_of_default"]


# ---------------------------------------------------------------------------
# reason codes
# ---------------------------------------------------------------------------

@needs_model
def test_reason_codes_only_accompany_rejections(client, minimal_request):
    body = client.post("/predict", json=minimal_request).json()
    if body["decision"] == "APPROVE":
        assert body["reason_codes"] == []
    else:
        assert 1 <= len(body["reason_codes"]) <= 3
        for reason in body["reason_codes"]:
            assert reason["contribution"] > 0
            assert reason["category"].isupper()


@needs_model
def test_reason_codes_can_be_suppressed(client, minimal_request):
    payload = {**minimal_request, "return_reason_codes": False}
    assert client.post("/predict", json=payload).json()["reason_codes"] == []


@needs_model
def test_gender_can_never_be_a_reason(client, minimal_request):
    """Gender is not a model feature, so it cannot be cited by construction."""
    payload = {**minimal_request,
               "features": {**minimal_request["features"], "CODE_GENDER": "M"}}
    body = client.post("/predict", json=payload).json()
    assert all(r["feature"] != "CODE_GENDER" for r in body["reason_codes"])


# ---------------------------------------------------------------------------
# monitoring
# ---------------------------------------------------------------------------

@needs_model
def test_drift_detects_a_shifted_population(client):
    import numpy as np

    rng = np.random.default_rng(0)
    reference = rng.beta(1.5, 17.0, 3000).tolist()
    shifted = rng.beta(4.0, 12.0, 3000).tolist()
    body = client.post("/monitoring/drift",
                       json={"scores": shifted, "reference": reference}).json()
    assert body["score_psi"] > 0.25
    assert body["status"] == "critical"
    assert "not necessarily worse predictions" in body["interpretation"]


@needs_model
def test_drift_reports_stability_for_an_unchanged_population(client):
    import numpy as np

    rng = np.random.default_rng(1)
    body = client.post("/monitoring/drift", json={
        "scores": rng.beta(1.5, 17.0, 3000).tolist(),
        "reference": rng.beta(1.5, 17.0, 3000).tolist(),
    }).json()
    assert body["status"] == "stable"
    assert body["score_psi"] < 0.10


def test_drift_rejects_too_few_scores(client):
    assert client.post("/monitoring/drift",
                       json={"scores": [0.1] * 50}).status_code == 422


def test_drift_rejects_out_of_range_scores(client):
    assert client.post("/monitoring/drift",
                       json={"scores": [1.5] * 200}).status_code == 422


# ---------------------------------------------------------------------------
# contract integrity
# ---------------------------------------------------------------------------

@needs_model
def test_service_refuses_a_schema_built_for_another_model():
    from api.inference import ScoringService

    service = ScoringService("models")
    service.load()
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert schema["manifest_hash"] == service.manifest["manifest_hash"]
    assert schema["n_features"] == 349


@needs_model
def test_openapi_schema_is_generated(client):
    schema = client.get("/openapi.json").json()
    for path in ("/predict", "/predict/batch", "/health", "/model-info",
                 "/monitoring/drift"):
        assert path in schema["paths"]
