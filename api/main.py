"""FastAPI scoring service.

Endpoints
---------
``POST /predict``        score one applicant
``POST /predict/batch``  score up to 1,000 applicants
``GET  /health``         liveness plus artifact integrity
``GET  /model-info``     the frozen model card
``POST /monitoring/drift`` PSI of a new score population against a baseline

Every response carries the research-only disclaimer. That is deliberate: a
consumer of this API cannot end up with a decision detached from the caveat.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.inference import DISCLAIMER, get_service  # noqa: E402
from api.schemas import (  # noqa: E402
    BatchPredictRequest,
    BatchPredictResponse,
    DriftRequest,
    DriftResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from src.monitoring.psi import classify_psi, psi_numeric  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger("api")

PSI_WARNING = 0.10
PSI_CRITICAL = 0.25


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001 - signature fixed by FastAPI
    """Load and verify the artifact at startup, not on the first request.

    A container that cannot serve should fail immediately and visibly, rather
    than accepting traffic and erroring on the first real applicant.
    """
    try:
        service = get_service()
        if service.loaded:
            logger.info("model ready: %s, integrity %s",
                        service.manifest.get("selected_candidate"), service.integrity)
        else:
            logger.error("model artifacts not found - /predict will return 503")
    except Exception as exc:  # noqa: BLE001 - surfaced through /health
        logger.error("startup failed: %s", exc)
    yield


app = FastAPI(
    title="Credit Default Risk Scoring API",
    description=(
        "Calibrated probability of default and a cost-sensitive lending "
        "decision.\n\n**RESEARCH AND TECHNICAL DEMONSTRATION ONLY.** The final "
        "fairness audit found significant unmitigated age disparities. "
        "Deployment as a lending system requires further fairness, legal, "
        "compliance and model-risk review."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _require_model():
    service = get_service()
    if not service.loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts unavailable. Build them with "
                   "scripts/select_final_model.py before serving.",
        )
    return service


@app.get("/health", response_model=HealthResponse, tags=["operations"])
def health() -> HealthResponse:
    service = get_service()
    return HealthResponse(
        status="ok" if service.loaded and service.integrity == "verified" else "degraded",
        model_loaded=service.loaded,
        artifact_integrity=service.integrity,
        n_features_expected=len(service.feature_columns),
        threshold=service.threshold if service.loaded else float("nan"),
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["operations"])
def model_info() -> ModelInfoResponse:
    service = _require_model()
    return ModelInfoResponse(**service.model_info())


@app.post("/predict", response_model=PredictResponse, tags=["scoring"])
def predict(request: PredictRequest) -> PredictResponse:
    service = _require_model()

    probability, frame = service.predict(request.features)
    decision = service.decide(probability)
    coverage, supplied = service.coverage(request.features)

    reasons = []
    # Reason codes are an adverse-action artefact: they are produced for
    # declines, not for approvals.
    if decision == "REJECT" and request.return_reason_codes:
        try:
            reasons = [
                {"rank": r["rank"], "category": r["category"],
                 "explanation": r["explanation"], "feature": r["feature"],
                 "contribution": r["shap_contribution"]}
                for r in service.reason_codes(frame)
            ]
        except Exception as exc:  # noqa: BLE001 - a decision is still valid without reasons
            logger.error("reason-code generation failed: %s", exc)

    return PredictResponse(
        applicant_id=request.applicant_id,
        probability_of_default=round(probability, 6),
        decision=decision,
        threshold=service.threshold,
        reason_codes=reasons,
        model_version=service.manifest.get("manifest_hash", "")[:16],
        feature_coverage=round(coverage, 4),
        n_features_supplied=supplied,
        n_features_expected=len(service.feature_columns),
        disclaimer=DISCLAIMER,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["scoring"])
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    predictions = [predict(applicant) for applicant in request.applicants]
    return BatchPredictResponse(predictions=predictions, n_scored=len(predictions))


@app.post("/monitoring/drift", response_model=DriftResponse, tags=["operations"])
def drift(request: DriftRequest) -> DriftResponse:
    """PSI of a new score population against a reference.

    PSI is a drift *indicator*, not proof of degradation, and the response says
    so. A high PSI with stable performance is common and often benign.
    """
    # Called for the 503 side effect: drift monitoring is only meaningful for a
    # service that is actually able to score.
    _require_model()
    if request.scores is None:
        raise HTTPException(status_code=422, detail="scores are required")

    reference = request.reference
    if reference is None:
        baseline_path = Path("reports/metrics/monitoring_baseline.json")
        if not baseline_path.exists():
            raise HTTPException(
                status_code=422,
                detail="no reference supplied and no stored baseline found; "
                       "run scripts/monitor.py to create one",
            )
        import json

        reference = json.loads(baseline_path.read_text(encoding="utf-8"))["scores"]

    value = psi_numeric(np.asarray(reference), np.asarray(request.scores), n_bins=10)
    state = classify_psi(value, warning=PSI_WARNING, critical=PSI_CRITICAL)

    interpretation = {
        "stable": "No significant shift in the score distribution.",
        "warning": "Moderate shift. Investigate; this is not proof of degradation.",
        "critical": "Major shift. Investigate promptly. PSI indicates distribution "
                    "change, not necessarily worse predictions.",
        "unknown": "PSI could not be computed.",
    }[state]

    return DriftResponse(
        score_psi=round(float(value), 6),
        status=state,
        warning_threshold=PSI_WARNING,
        critical_threshold=PSI_CRITICAL,
        n_current=len(request.scores),
        n_reference=len(reference),
        interpretation=interpretation,
    )


@app.get("/", include_in_schema=False)
def root() -> JSONResponse:
    return JSONResponse({
        "service": "Credit Default Risk Scoring API",
        "version": "1.0.0",
        "docs": "/docs",
        "disclaimer": DISCLAIMER,
    })
