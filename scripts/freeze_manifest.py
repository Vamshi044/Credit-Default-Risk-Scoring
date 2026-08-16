"""Phase 8 step 0 - freeze the decision system before the test set is opened.

This script deliberately does **not** read `application_test` or the `test`
split. It records exactly what the system is, so that the final evaluation
cannot quietly become another round of model selection: once the manifest is
written, any change to the model, the calibrator, the feature list, the
threshold or the economics would produce a different manifest hash and be
visible in a diff.

Everything is taken from the artifacts Phase 6 persisted and the committed
configuration - nothing is refitted here.

Usage
-----
    python scripts/freeze_manifest.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.business.cost_model import CostModel  # noqa: E402
from src.models.gbdt import LIGHTGBM_GRID  # noqa: E402
from src.models.model_registry import load_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.reproducibility import provenance, write_json  # noqa: E402

logger = get_logger("freeze_manifest")

FROZEN_THRESHOLD = 0.1850
PRODUCTION_CONFIG = "lgb_regularised"


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "not a git repository"


def file_digest(path: Path) -> str:
    """SHA-256 of an artifact, so tampering is detectable."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    cfg = load_config()
    models_dir = Path(cfg["paths.models"])
    artifact_path = models_dir / "calibrated_model.joblib"

    payload = load_model(artifact_path)
    pipeline = payload["model"]
    feature_columns = payload["feature_columns"]

    if len(feature_columns) != 350:
        raise SystemExit(f"expected 350 features, artifact has {len(feature_columns)}")
    if any(c.startswith("XR_") for c in feature_columns):
        raise SystemExit("artifact contains XR features; Phase 5 excluded them")
    if pipeline.calibrator.name != "beta":
        raise SystemExit(f"expected beta calibration, artifact has {pipeline.calibrator.name}")

    cost_model = CostModel.from_config(cfg)
    lgb_params = next(p for p in LIGHTGBM_GRID if p["name"] == PRODUCTION_CONFIG)

    booster = pipeline.model.booster_
    manifest = {
        "frozen_at": provenance()["timestamp_utc"],
        "git_commit": git_commit(),
        "policy": {
            "decision_rule": "APPROVE if calibrated_pd < threshold else REJECT",
            "threshold": FROZEN_THRESHOLD,
            "threshold_fitted_on": "validation",
            "policy_type": "global threshold",
        },
        "model": {
            "library": "lightgbm",
            "config_name": PRODUCTION_CONFIG,
            "parameters": {k: v for k, v in lgb_params.items() if k != "name"},
            "n_estimators_fitted": int(booster.num_trees()),
            "objective": "binary",
            "metric": "auc",
            "early_stopping": "on the calib split, first_metric_only=True",
            "fitted_on": "train split (172,205 applicants)",
            "class_weighting": None,
        },
        "calibration": {
            "method": "beta",
            "form": "sigmoid(a*log(p) - b*log(1-p) + c)",
            "parameters": pipeline.calibrator.parameters,
            "fitted_on": "calib split (36,901 applicants)",
            "challenger": "sigmoid (Platt), documented but not shipped",
        },
        "features": {
            "n_features": len(feature_columns),
            "feature_set": "full_no_xr",
            "feature_version": cfg["project.feature_version"],
            "columns": list(feature_columns),
        },
        "preprocessing": {
            "missing_values": "passed to LightGBM natively, never imputed",
            "categoricals": "pandas category dtype, LightGBM native splits",
            "scaling": "none (trees are scale-invariant)",
            "outlier_treatment": "none",
            "days_employed_sentinel": "365243 mapped to NaN",
            "previous_application_sentinels": "365243 mapped to NaN in 5 DAYS_* columns",
            "bureau_days_credit_update": "positive values (17 rows) mapped to NaN",
            "installments": "collapsed to one row per (SK_ID_PREV, NUM_INSTALMENT_NUMBER) "
                            "before any ratio is computed",
        },
        "economics": {
            **cost_model.to_dict(),
            "source": "configs/economics.yaml",
            "status": "PROJECT ASSUMPTIONS, not measured facts",
        },
        "splits": {
            "seed": int(cfg["seed"]),
            "test_size": cfg["split.test_size"],
            "calib_size": cfg["split.calib_size"],
            "valid_size": cfg["split.valid_size"],
            "stratified": bool(cfg["split.stratify_on_target"]),
            "assignment_file": str(Path(cfg["paths.processed"]) / "splits.parquet"),
        },
        "seeds": {"global": int(cfg["seed"]), "model": int(cfg["seed"])},
        "artifacts": {
            name: {"path": str(models_dir / name), "sha256": file_digest(models_dir / name)}
            for name in ("calibrated_model.joblib", "lightgbm_no_xr.joblib", "calibrator.joblib")
            if (models_dir / name).exists()
        },
        "environment": provenance(),
        "validation_performance": payload["metadata"].get("validation_brier"),
        "declaration": (
            "This manifest was written BEFORE the test split was read. The test "
            "set is evaluated exactly once against this frozen system. No "
            "component may be changed in response to test results."
        ),
    }

    out = Path(cfg["paths.models"]) / "frozen_manifest.json"
    write_json(manifest, out, with_provenance=False)

    # A digest over the decision-relevant fields, so a later change is provable.
    core = json.dumps({
        "threshold": manifest["policy"]["threshold"],
        "model": manifest["model"]["parameters"],
        "n_trees": manifest["model"]["n_estimators_fitted"],
        "calibration": manifest["calibration"]["parameters"],
        "features": manifest["features"]["columns"],
        "economics": cost_model.to_dict(),
    }, sort_keys=True)
    manifest_hash = hashlib.sha256(core.encode()).hexdigest()
    write_json({**manifest, "manifest_hash": manifest_hash}, out, with_provenance=False)

    logger.info("=" * 70)
    logger.info("FROZEN MANIFEST")
    logger.info("  threshold      : %.4f", FROZEN_THRESHOLD)
    logger.info("  model          : %s, %d trees", PRODUCTION_CONFIG,
                manifest["model"]["n_estimators_fitted"])
    logger.info("  calibration    : beta %s", manifest["calibration"]["parameters"])
    logger.info("  features       : %d", len(feature_columns))
    logger.info("  git commit     : %s", manifest["git_commit"])
    logger.info("  manifest hash  : %s", manifest_hash)
    logger.info("  written to     : %s", out)
    logger.info("  TEST SET NOT READ BY THIS SCRIPT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
