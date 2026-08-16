"""Model loading, integrity verification and scoring.

The service loads the **Phase 10 final model** (`B_no_gender`, 349 features)
and verifies its SHA-256 against the frozen manifest before serving anything.
A model whose bytes do not match the manifest is a different model, and a
scoring service that silently serves one is worse than one that refuses to
start.

Nothing here refits, retunes or re-thresholds. The threshold comes from the
manifest, not from configuration that could drift.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.explainability.reason_codes import generate_reason_codes
from src.utils.logging import get_logger

logger = get_logger(__name__)

DISCLAIMER = (
    "RESEARCH AND TECHNICAL DEMONSTRATION ONLY. Not a validated credit "
    "underwriting system. The final fairness audit found significant age "
    "disparities (20.7 percentage point approval gap) that remain unmitigated. "
    "Deployment as a lending system requires further fairness, legal, "
    "compliance and model-risk review. Do not use to make real lending "
    "decisions about real people."
)


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class ScoringService:
    """Loads the frozen artifacts once and scores applicants against them."""

    def __init__(self, models_dir: str | Path = "models") -> None:
        self.models_dir = Path(models_dir)
        self.manifest: dict[str, Any] = {}
        self.pipeline = None
        self.feature_columns: list[str] = []
        self.threshold: float = float("nan")
        self.integrity: str = "unverified"
        self.loaded: bool = False
        self.feature_schema: dict[str, Any] = {}
        self._explainer = None
        self._explainer_lock = threading.Lock()

    # -- lifecycle ----------------------------------------------------------

    def load(self) -> ScoringService:
        manifest_path = self.models_dir / "final_manifest.json"
        artifact_path = self.models_dir / "final_model.joblib"

        if not manifest_path.exists() or not artifact_path.exists():
            logger.error("artifacts missing: %s / %s", manifest_path, artifact_path)
            self.loaded = False
            return self

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.threshold = float(self.manifest["policy"]["threshold"])
        self.feature_columns = list(self.manifest["features"]["columns"])

        expected = self.manifest.get("artifacts", {}).get(
            "final_model.joblib", {}).get("sha256")
        actual = _digest(artifact_path)
        if expected is None:
            self.integrity = "unverified"
            logger.warning("manifest records no hash for final_model.joblib")
        elif expected == actual:
            self.integrity = "verified"
        else:
            self.integrity = "mismatch"
            logger.error("ARTIFACT HASH MISMATCH - expected %s, got %s",
                         expected[:16], actual[:16])
            raise RuntimeError(
                "final_model.joblib does not match the frozen manifest. Refusing "
                "to serve a model that is not the one that was evaluated."
            )

        from src.models.model_registry import load_model

        payload = load_model(artifact_path, expected_columns=self.feature_columns)
        self.pipeline = payload["model"]
        self.loaded = True

        if "CODE_GENDER" in self.feature_columns:
            raise RuntimeError("final model must not contain CODE_GENDER")

        schema_path = self.models_dir / "feature_schema.json"
        if not schema_path.exists():
            raise RuntimeError(
                "models/feature_schema.json missing. Run "
                "scripts/export_feature_schema.py - without it categorical "
                "features cannot be reconstructed from a request."
            )
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if schema.get("manifest_hash") != self.manifest.get("manifest_hash"):
            raise RuntimeError("feature_schema.json was built for a different model")
        self.feature_schema = schema["features"]

        logger.info("loaded %s: %d features, threshold %.4f, integrity %s",
                    self.manifest["selected_candidate"], len(self.feature_columns),
                    self.threshold, self.integrity)
        return self

    # -- scoring ------------------------------------------------------------

    def _frame(self, features: dict[str, Any]) -> pd.DataFrame:
        """Build a single-row frame in the exact contract order and dtypes.

        LightGBM requires the same categorical columns, with the same category
        ordering, that it saw during training - category codes are positional.
        A JSON request carries none of that, so the ordering is restored from
        ``models/feature_schema.json``.

        Unknown keys are dropped, absent features become NaN, and an unseen
        category becomes NaN rather than raising: a scoring service should
        degrade on an unfamiliar value, not crash.
        """
        row = {column: features.get(column, np.nan) for column in self.feature_columns}
        frame = pd.DataFrame([row], columns=self.feature_columns)

        for column in self.feature_columns:
            spec = self.feature_schema.get(column)
            if spec is not None and spec["kind"] == "categorical":
                value = frame.at[0, column]
                frame[column] = pd.Categorical(
                    [None if value is None or (isinstance(value, float) and np.isnan(value))
                     else str(value)],
                    categories=spec["categories"],
                )
            else:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
        return frame

    def coverage(self, features: dict[str, Any]) -> tuple[float, int]:
        supplied = sum(1 for c in self.feature_columns
                       if c in features and features[c] is not None)
        return supplied / len(self.feature_columns), supplied

    def predict(self, features: dict[str, Any]) -> tuple[float, pd.DataFrame]:
        if not self.loaded:
            raise RuntimeError("scoring service is not loaded")
        frame = self._frame(features)
        probability = float(self.pipeline.predict_proba(frame)[0])
        return probability, frame

    def decide(self, probability: float) -> str:
        return "APPROVE" if probability < self.threshold else "REJECT"

    # -- explanations -------------------------------------------------------

    def _get_explainer(self):
        """TreeExplainer is built lazily and once - construction is not cheap."""
        if self._explainer is None:
            with self._explainer_lock:
                if self._explainer is None:
                    import shap

                    self._explainer = shap.TreeExplainer(self.pipeline.model)
        return self._explainer

    def reason_codes(self, frame: pd.DataFrame, top_n: int = 3) -> list[dict[str, Any]]:
        """Adverse-action reasons for one applicant.

        SHAP runs on the raw LightGBM margin, where contributions are additive.
        The calibrated probability drives the decision; the attributions explain
        the model that produced it.
        """
        explainer = self._get_explainer()
        values = explainer.shap_values(frame)
        if isinstance(values, list):
            values = values[1]
        contributions = np.asarray(values).reshape(-1)

        numeric = pd.to_numeric(frame.iloc[0], errors="coerce").to_numpy(dtype="float64")
        return generate_reason_codes(self.feature_columns, numeric, contributions,
                                     top_n=top_n)

    # -- introspection ------------------------------------------------------

    def model_info(self) -> dict[str, Any]:
        manifest = self.manifest
        return {
            "model_name": "credit-default-risk-scoring",
            "candidate": manifest.get("selected_candidate", "unknown"),
            "manifest_hash": manifest.get("manifest_hash", ""),
            "n_features": len(self.feature_columns),
            "threshold": self.threshold,
            "calibration_method": manifest["calibration"]["method"],
            "calibration_parameters": manifest["calibration"]["parameters"],
            "lightgbm_parameters": manifest["model"]["parameters"],
            "n_trees": manifest["model"]["n_estimators_fitted"],
            "economics": manifest["economics"],
            "training_data": {
                "source": "Home Credit Default Risk (Kaggle), not redistributed",
                "fitted_on": manifest["model"]["fitted_on"],
                "calibrated_on": manifest["calibration"]["fitted_on"],
                "holdout": "Phase 10 final holdout, 49,202 applicants, read once",
            },
            "removed_protected_attributes": manifest["features"]["removed_vs_phase8"],
            "performance": {
                "holdout_roc_auc": 0.78732,
                "holdout_pr_auc": 0.27164,
                "holdout_brier": 0.066119,
                "holdout_calibration_slope": 1.006285,
                "holdout_approval_rate": 0.8852,
                "holdout_approved_bad_rate": 0.05389,
                "source": "reports/metrics/final_holdout_evaluation.json",
            },
            "fairness_summary": {
                "gender_approval_gap_pp": 5.158,
                "age_approval_gap_pp": 20.720,
                "age_four_fifths_ratio": 0.7908,
                "status": "requires further fairness and compliance review",
                "note": "Age disparity is large, statistically significant and was "
                        "not reduced by any mitigation tried. See reports/fairness_final.md",
            },
            "intended_use": (
                "Research and technical demonstration of a calibrated, "
                "cost-sensitive credit decision pipeline. NOT for real lending."
            ),
            "limitations": [
                "Economic assumptions are project assumptions, not measured facts.",
                "Significant unmitigated age disparity (20.7pp approval gap).",
                "Reason codes are not legally sufficient adverse-action notices.",
                "No claim of regulatory compliance in any jurisdiction.",
                "Feature engineering is an upstream batch process; this service "
                "scores precomputed vectors only.",
                "Both evaluation holdouts are spent; further changes need new data.",
            ],
        }


_service: ScoringService | None = None


def get_service(models_dir: str | Path = "models") -> ScoringService:
    """Process-wide singleton, so the artifact is loaded once."""
    global _service
    if _service is None:
        _service = ScoringService(models_dir).load()
    return _service


def reset_service() -> None:
    """Drop the singleton. Used by tests."""
    global _service
    _service = None
