"""Request and response contracts for the scoring service.

Why the API takes engineered features, not a raw application form
-----------------------------------------------------------------
349 of the model's features are aggregates over six relational tables - credit
bureau records, previous applications, instalment histories, POS and card
balances. Those cannot be computed from an HTTP request body; they require a
join across tables holding an applicant's entire credit history.

So the honest architecture is: **feature engineering is an upstream batch
process**, and this service scores a feature vector that has already been
built. Pretending otherwise would produce an API that looks friendlier and
cannot work.

Missing features are permitted and are **not** an error. Mean missingness in
the training matrix is 20%, the credit-card family is 74% missing because only
28% of applicants hold a card, and LightGBM routes NaN natively. Absence is
information here, so the service passes it through rather than imputing.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# Features required in every request. Deliberately a short list: these are the
# application-form fields that are essentially never missing in the source data
# and that the decision economics depend on. Everything else may be omitted.
REQUIRED_FEATURES: tuple[str, ...] = (
    "AMT_CREDIT",        # exposure - the cost model cannot price a loan without it
    "AMT_INCOME_TOTAL",
    "AMT_ANNUITY",
    "NAME_CONTRACT_TYPE",
)


class PredictRequest(BaseModel):
    """One applicant to score."""

    applicant_id: int | None = Field(
        default=None,
        description="Optional caller-side identifier, echoed back for correlation.",
    )
    features: dict[str, Any] = Field(
        ...,
        description=(
            "Engineered feature vector produced by the batch pipeline. Unknown "
            "keys are ignored; features the model expects but the caller omits "
            "are treated as missing, which is a valid state."
        ),
    )
    return_reason_codes: bool = Field(
        default=True,
        description="Compute SHAP-based adverse-action reasons. Adds latency.",
    )

    @field_validator("features")
    @classmethod
    def check_required(cls, value: dict[str, Any]) -> dict[str, Any]:
        missing = [f for f in REQUIRED_FEATURES if f not in value or value[f] is None]
        if missing:
            raise ValueError(f"required features missing or null: {missing}")

        exposure = value["AMT_CREDIT"]
        if not isinstance(exposure, (int, float)) or exposure <= 0:
            raise ValueError("AMT_CREDIT must be a positive number")
        income = value["AMT_INCOME_TOTAL"]
        if not isinstance(income, (int, float)) or income < 0:
            raise ValueError("AMT_INCOME_TOTAL must be a non-negative number")
        return value

    model_config = {
        "json_schema_extra": {
            "example": {
                "applicant_id": 100002,
                "features": {
                    "AMT_CREDIT": 406597.5,
                    "AMT_INCOME_TOTAL": 202500.0,
                    "AMT_ANNUITY": 24700.5,
                    "NAME_CONTRACT_TYPE": "Cash loans",
                    "EXT_SOURCE_2": 0.2629,
                    "EXT_SOURCE_3": 0.1394,
                    "APP_CREDIT_TO_GOODS": 1.1666,
                    "BUREAU_COUNT": 8,
                    "INST_LATE_RATE": 0.12,
                },
            }
        }
    }


class ReasonCode(BaseModel):
    rank: int
    category: str = Field(description="Stable machine-readable reason code.")
    explanation: str = Field(description="Human-readable adverse-action reason.")
    feature: str = Field(description="The model feature this reason maps to.")
    contribution: float = Field(description="SHAP contribution in log-odds.")


class PredictResponse(BaseModel):
    applicant_id: int | None
    probability_of_default: float = Field(ge=0.0, le=1.0)
    decision: Literal["APPROVE", "REJECT"]
    threshold: float
    reason_codes: list[ReasonCode] = Field(
        default_factory=list,
        description="Populated for REJECT decisions only. Empty on APPROVE.",
    )
    model_version: str
    feature_coverage: float = Field(
        ge=0.0, le=1.0,
        description="Share of expected features the caller supplied. Low coverage "
                    "is permitted but degrades the prediction.",
    )
    n_features_supplied: int
    n_features_expected: int
    disclaimer: str

    model_config = {"protected_namespaces": ()}


class BatchPredictRequest(BaseModel):
    applicants: list[PredictRequest] = Field(..., max_length=1000)


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    n_scored: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    artifact_integrity: Literal["verified", "mismatch", "unverified"]
    n_features_expected: int
    threshold: float

    model_config = {"protected_namespaces": ()}


class ModelInfoResponse(BaseModel):
    model_name: str
    candidate: str
    manifest_hash: str
    n_features: int
    threshold: float
    calibration_method: str
    calibration_parameters: dict[str, float]
    lightgbm_parameters: dict[str, Any]
    n_trees: int
    economics: dict[str, Any]
    training_data: dict[str, Any]
    removed_protected_attributes: list[str]
    performance: dict[str, Any]
    fairness_summary: dict[str, Any]
    intended_use: str
    limitations: list[str]

    model_config = {"protected_namespaces": ()}


class DriftRequest(BaseModel):
    """Scores or feature values from a new population, for PSI monitoring."""

    scores: list[float] | None = Field(
        default=None, description="Calibrated probabilities from the new population.")
    reference: list[float] | None = Field(
        default=None,
        description="Reference scores. Omit to compare against the stored baseline.")

    @field_validator("scores")
    @classmethod
    def check_scores(cls, value):
        if value is not None:
            if len(value) < 100:
                raise ValueError("at least 100 scores are needed for a stable PSI")
            if any(not 0.0 <= s <= 1.0 for s in value):
                raise ValueError("scores must lie in [0, 1]")
        return value


class DriftResponse(BaseModel):
    score_psi: float
    status: Literal["stable", "warning", "critical", "unknown"]
    warning_threshold: float
    critical_threshold: float
    n_current: int
    n_reference: int
    interpretation: str
