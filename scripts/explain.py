"""Phase 8 - SHAP explanations, applicant examples and adverse-action reasons.

Uses the frozen LightGBM model. Nothing is refitted and no target label is used
anywhere in this script: SHAP explains the *model's output*, not the outcome.

SHAP is computed on the raw LightGBM margin (log-odds), which is the space the
trees are additive in. Additivity does not survive the beta calibration
transform, so contributions are reported and checked in margin space and the
calibrated probability is reported alongside as the decision quantity.

Usage
-----
    python scripts/explain.py
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explainability.reason_codes import (  # noqa: E402
    generate_reason_codes,
    reason_code_catalogue,
    validate_reason_codes,
)
from src.models.dataset import as_category, load_matrix, split_mask  # noqa: E402
from src.models.model_registry import load_model  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("explain")

SHAP_SAMPLE = 5000       # SHAP over all 61,503 test rows is unnecessary; 5,000
                         # gives stable global rankings at a fraction of the cost
ADDITIVITY_TOLERANCE = 1e-3


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    figures = Path(cfg["paths.figures"]) / "explainability"
    figures.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    manifest = json.loads((Path(cfg["paths.models"]) / "frozen_manifest.json")
                          .read_text(encoding="utf-8"))
    threshold = float(manifest["policy"]["threshold"])
    feature_columns = manifest["features"]["columns"]

    payload = load_model(Path(cfg["paths.models"]) / "calibrated_model.joblib",
                         expected_columns=feature_columns)
    pipeline = payload["model"]

    frame = load_matrix(cfg)
    test_mask = split_mask(frame, "test")
    X_test = as_category(frame.loc[test_mask], feature_columns).reset_index(drop=True)
    exposure = frame.loc[test_mask, cfg["business.exposure_column"]].to_numpy(dtype="float64")
    del frame
    gc.collect()

    p_calibrated = pipeline.predict_proba(X_test)
    logger.info("explaining %s test applicants (labels NOT used)", f"{len(X_test):,}")

    # -------------------------------------------------------------- SHAP
    rng = np.random.default_rng(seed)
    sample_idx = np.sort(rng.choice(len(X_test), size=min(SHAP_SAMPLE, len(X_test)),
                                    replace=False))
    X_sample = X_test.iloc[sample_idx]

    with timed(logger, f"TreeExplainer over {len(X_sample):,} applicants"):
        explainer = shap.TreeExplainer(pipeline.model)
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):        # older API returns per-class
            shap_values = shap_values[1]
        expected_value = explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = float(np.ravel(expected_value)[-1])

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = pd.DataFrame({
        "feature": feature_columns,
        "mean_abs_shap": mean_abs,
        # Direction: correlation between the feature value and its own
        # attribution. Positive means higher values push toward default.
        "direction": [
            float(np.corrcoef(
                pd.to_numeric(X_sample.iloc[:, j], errors="coerce").fillna(-999),
                shap_values[:, j])[0, 1])
            if np.std(shap_values[:, j]) > 0 else np.nan
            for j in range(len(feature_columns))
        ],
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance["share_of_total"] = importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()

    logger.info("top 10 by mean |SHAP|:\n%s",
                importance.head(10).round(5).to_string(index=False))

    # ------------------------------------------------------------ figures
    top20 = importance.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 8))
    colours = ["#E45756" if d > 0 else "#4C78A8" if d == d else "#8C8C8C"
               for d in top20["direction"]]
    ax.barh(range(len(top20)), top20["mean_abs_shap"], color=colours)
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20["feature"], fontsize=8)
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title(f"Global feature importance, {len(X_sample):,} test applicants\n"
                 "red = higher value raises predicted risk, blue = lowers it")
    fig.tight_layout()
    fig.savefig(figures / "01_global_importance.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    plt.figure(figsize=(10, 9))
    shap.summary_plot(shap_values, X_sample, max_display=20, show=False, plot_size=None)
    plt.title("SHAP beeswarm (test sample)", fontsize=11)
    plt.tight_layout()
    plt.savefig(figures / "02_beeswarm.png", dpi=130, bbox_inches="tight")
    plt.close()
    logger.info("figures written")

    # ------------------------------------------- additivity check
    # The booster is asked directly: SHAP's own `explainer.model.predict` casts
    # the frame to float and chokes on the pandas categorical columns that
    # LightGBM consumes natively.
    margins = pipeline.model.booster_.predict(X_sample, raw_score=True)
    reconstructed = shap_values.sum(axis=1) + expected_value
    additivity_error = float(np.max(np.abs(reconstructed - margins)))
    logger.info("SHAP additivity: max |sum(shap) + base - margin| = %.3e", additivity_error)

    # ------------------------------------------------- applicant examples
    p_sample = p_calibrated[sample_idx]
    exposure_sample = exposure[sample_idx]
    order = np.argsort(p_sample)

    def pick(condition_idx: int) -> int:
        return int(order[condition_idx])

    selections = {
        "low-risk approved": pick(int(0.05 * len(order))),
        "mid-risk approved": pick(int(0.50 * len(order))),
        "borderline approved": int(np.argmin(np.abs(p_sample - (threshold - 0.005)))),
        "borderline rejected": int(np.argmin(np.abs(p_sample - (threshold + 0.005)))),
        "high-risk rejected": pick(int(0.995 * len(order))),
        "large-exposure applicant": int(np.argmax(exposure_sample)),
    }

    examples, validations = [], []
    for label, i in selections.items():
        contributions = shap_values[i]
        values = pd.to_numeric(X_sample.iloc[i], errors="coerce").to_numpy(dtype="float64")

        reasons = generate_reason_codes(feature_columns, values, contributions, top_n=3)
        protective = generate_reason_codes(feature_columns, values, -contributions, top_n=3)
        validations.extend(validate_reason_codes(reasons, feature_columns))

        margin = float(margins[i])
        examples.append({
            "example": label,
            "calibrated_pd": round(float(p_sample[i]), 5),
            "threshold": threshold,
            "decision": "APPROVE" if p_sample[i] < threshold else "REJECT",
            "loan_amount_mu": round(float(exposure_sample[i]), 0),
            "raw_margin_log_odds": round(margin, 5),
            "shap_base_value": round(float(expected_value), 5),
            "shap_sum": round(float(contributions.sum()), 5),
            "additivity_error": round(abs(float(contributions.sum() + expected_value - margin)), 9),
            "top_risk_factors": [
                {"feature": r["feature"], "value": r["feature_value"],
                 "shap": r["shap_contribution"], "reason": r["explanation"]}
                for r in reasons
            ],
            "top_protective_factors": [
                {"feature": r["feature"], "value": r["feature_value"],
                 "shap": -r["shap_contribution"], "reason": r["explanation"]}
                for r in protective
            ],
            "adverse_action_reasons": [r["explanation"] for r in reasons]
            if p_sample[i] >= threshold else [],
        })
        logger.info("%-26s PD=%.4f %s | top reason: %s", label, p_sample[i],
                    examples[-1]["decision"],
                    reasons[0]["explanation"] if reasons else "none")

    # ------------------------------------------- reason-code coverage
    rejected_sample = np.where(p_sample >= threshold)[0]
    coverage_rng = np.random.default_rng(seed)
    audit_idx = coverage_rng.choice(rejected_sample,
                                    size=min(500, len(rejected_sample)), replace=False)
    category_counts: dict[str, int] = {}
    generic_used = 0
    for i in audit_idx:
        values = pd.to_numeric(X_sample.iloc[int(i)], errors="coerce").to_numpy(dtype="float64")
        reasons = generate_reason_codes(feature_columns, values, shap_values[int(i)], top_n=3)
        for r in reasons:
            category_counts[r["category"]] = category_counts.get(r["category"], 0) + 1
            if r["category"] == "OTHER_MODEL_FACTOR":
                generic_used += 1

    # Determinism: the same applicant must yield byte-identical reasons.
    probe = int(audit_idx[0])
    values = pd.to_numeric(X_sample.iloc[probe], errors="coerce").to_numpy(dtype="float64")
    first = generate_reason_codes(feature_columns, values, shap_values[probe], top_n=3)
    second = generate_reason_codes(feature_columns, values, shap_values[probe], top_n=3)
    deterministic = first == second

    report = {
        "manifest_hash": manifest["manifest_hash"],
        "shap": {
            "sample_size": int(len(X_sample)),
            "population": int(len(X_test)),
            "sampling": f"uniform without replacement, seed {seed}",
            "space": "raw LightGBM margin (log-odds)",
            "explainer": "shap.TreeExplainer",
            "expected_value": float(expected_value),
            "additivity_max_error": additivity_error,
            "additivity_tolerance": ADDITIVITY_TOLERANCE,
            "additivity_ok": bool(additivity_error < ADDITIVITY_TOLERANCE),
            "labels_used": False,
        },
        "global_importance_top20": importance.head(20).to_dict("records"),
        "examples": examples,
        "reason_code_validation": {
            "n_checked": len(validations),
            "all_features_exist": all(v["feature_exists"] for v in validations),
            "all_increase_risk": all(v["contribution_increases_risk"] for v in validations),
            "all_categories_match": all(v["category_matches_mapping"] for v in validations),
            "none_protected": all(v["not_protected"] for v in validations),
            "deterministic": deterministic,
        },
        "reason_code_coverage": {
            "n_rejected_audited": int(len(audit_idx)),
            "category_counts": dict(sorted(category_counts.items(),
                                           key=lambda kv: -kv[1])),
            "generic_fallback_used": generic_used,
            "generic_share": generic_used / max(sum(category_counts.values()), 1),
        },
        "reason_code_catalogue": reason_code_catalogue(),
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }
    write_json(report, Path(cfg["paths.metrics"]) / "explainability.json")
    importance.to_csv(Path(cfg["paths.reports"]) / "shap_importance.csv", index=False)
    pd.DataFrame(reason_code_catalogue()).to_csv(
        Path(cfg["paths.reports"]) / "reason_code_catalogue.csv", index=False)

    logger.info("reason-code validation: %s", report["reason_code_validation"])
    logger.info("generic fallback used in %.1f%% of reasons",
                100 * report["reason_code_coverage"]["generic_share"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
