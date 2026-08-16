"""Phase 7 - cost-sensitive decision policy and expected-profit optimisation.

Data usage
----------
* ``train``  - LightGBM (already fitted in Phase 6, refit here deterministically)
* ``calib``  - calibration mappings, fitted here on calib only
* ``valid``  - **policy development**: threshold search, policy comparison,
  sensitivity, bootstrap
* ``test``   - NOT READ. Dropped immediately after load.

Validation has now been used for model selection (Phase 5), calibration
evaluation (Phase 6) and threshold selection (here). It is therefore a spent
resource: validation profit is an optimistic estimate of the frozen policy's
performance, and only the single untouched test evaluation in a later phase
will give an unbiased figure. That is stated in the report rather than glossed.

Usage
-----
    python scripts/optimize_threshold.py
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.business.cost_model import CostModel, decide_breakeven, decide_global  # noqa: E402
from src.business.plots import (  # noqa: E402
    decision_flow,
    policy_comparison,
    profit_curves,
    sensitivity_heatmap,
    threshold_distribution,
)
from src.business.policy import (  # noqa: E402
    applicant_threshold_profile,
    approval_at_ceilings,
    bootstrap_policy,
    build_policies,
    policy_report,
)
from src.business.profit_curve import profit_curve  # noqa: E402
from src.business.threshold_optimizer import optimise_threshold  # noqa: E402
from src.calibration.calibrator import build_calibrator  # noqa: E402
from src.evaluation.calibration_metrics import evaluate_calibration  # noqa: E402
from src.evaluation.classification_metrics import evaluate_predictions  # noqa: E402
from src.models.dataset import as_category, load_matrix, select_columns, split_mask  # noqa: E402
from src.models.gbdt import LIGHTGBM_GRID, train_lightgbm  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("optimize_threshold")

PRODUCTION_CONFIG = "lgb_regularised"
CALIBRATION_METHODS = ["raw", "sigmoid", "beta"]
SELECTED_CALIBRATION = "beta"


def main() -> int:
    cfg = load_config()
    seed = int(cfg["seed"])
    set_seed(seed)
    target = cfg["data.target"]
    n_jobs = int(cfg["models.lightgbm.n_jobs"])
    figures = Path(cfg["paths.figures"]) / "business"
    figures.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    cost_model = CostModel.from_config(cfg)
    exposure_column = cfg["business.exposure_column"]
    logger.info("economic assumptions: %s", cost_model.to_dict())

    grid_cfg = cfg["business.threshold_grid"]
    thresholds = np.linspace(float(grid_cfg["start"]), float(grid_cfg["stop"]),
                             int(grid_cfg["num"]))

    # ---------------------------------------------------------------- data
    frame = load_matrix(cfg)
    dev = frame[frame["split"].isin(["train", "calib", "valid"])].reset_index(drop=True)
    n_test = int((frame["split"] == "test").sum())
    del frame
    gc.collect()

    train_mask = split_mask(dev, "train")
    calib_mask = split_mask(dev, "calib")
    valid_mask = split_mask(dev, "valid")

    columns = [c for c in select_columns(dev, "full", cfg) if not c.startswith("XR_")]
    y_calib = dev.loc[calib_mask, target].to_numpy()
    y_valid = dev.loc[valid_mask, target].to_numpy()
    y_train = dev.loc[train_mask, target].to_numpy()
    exposure_valid = dev.loc[valid_mask, exposure_column].to_numpy(dtype="float64")

    logger.info("valid: %s applicants, exposure median %.0f MU, p95 %.0f MU",
                f"{len(y_valid):,}", np.median(exposure_valid),
                np.percentile(exposure_valid, 95))
    logger.info("test rows excluded: %s", f"{n_test:,}")

    X = as_category(dev, columns)
    params = next(p for p in LIGHTGBM_GRID if p["name"] == PRODUCTION_CONFIG)
    with timed(logger, "refitting the frozen model"):
        model, meta = train_lightgbm(X.loc[train_mask], y_train, X.loc[calib_mask], y_calib,
                                     params, seed=seed, n_jobs=n_jobs)

    raw_calib = model.predict_proba(X.loc[calib_mask])[:, 1]
    raw_valid = model.predict_proba(X.loc[valid_mask])[:, 1]
    del X
    gc.collect()

    probabilities = {}
    for method in CALIBRATION_METHODS:
        calibrator = build_calibrator(method).fit(raw_calib, y_calib)
        probabilities[method] = calibrator.transform(raw_valid)

    p = probabilities[SELECTED_CALIBRATION]

    # ------------------------------------------------ applicant-specific p*
    p_star = cost_model.breakeven_probability(exposure_valid)
    threshold_profile = applicant_threshold_profile(exposure_valid, cost_model)
    logger.info("applicant p*: median %.4f, p05 %.4f, p95 %.4f (relative spread %.1f%%)",
                threshold_profile["median"], threshold_profile["p05"],
                threshold_profile["p95"], 100 * threshold_profile["relative_spread"])

    # -------------------------------------------------- global optimisation
    decision, curve = optimise_threshold(
        y_valid, p, exposure_valid, cost_model,
        objective="max_profit", thresholds=thresholds, fitted_on="validation",
    )
    global_threshold = decision.threshold

    # Expected-profit optimum, which is the theoretically correct target and
    # need not coincide with the realised-profit maximum on a finite sample.
    expected_by_threshold = np.array([
        cost_model.expected_portfolio_profit(decide_global(p, t), p, exposure_valid)
        for t in thresholds
    ])
    expected_optimum = float(thresholds[int(np.argmax(expected_by_threshold))])
    logger.info("realised-profit optimum %.4f | expected-profit optimum %.4f",
                global_threshold, expected_optimum)

    # ------------------------------------------------------ policy comparison
    policies = build_policies(y_valid, p, exposure_valid, cost_model, global_threshold)
    reports = [policy_report(mask, y_valid, p, exposure_valid, cost_model, label=name)
               for name, mask in policies.items()]
    for r in reports:
        logger.info("%-32s approve %5.1f%% bad %5.2f%% realised %+9.0f expected %+9.0f MU/1000",
                    r["policy"], 100 * r["approval_rate"],
                    100 * (r["bad_rate_approved"] if r["bad_rate_approved"] == r["bad_rate_approved"] else 0),
                    r["realised_profit_per_1000"], r["expected_profit_per_1000"])

    # ------------------------------------------------------ bad-rate ceilings
    ceilings = approval_at_ceilings(
        y_valid, p, exposure_valid, cost_model,
        [float(c) for c in cfg["business.bad_rate_ceilings"]], thresholds=thresholds,
    )

    # -------------------------------------------------------- calibration x business
    # Same protocol for every calibration variant: optimise its own threshold on
    # validation, then report. No cherry-picking across variants.
    calibration_business = []
    for method, probs in probabilities.items():
        variant_decision, _ = optimise_threshold(
            y_valid, probs, exposure_valid, cost_model,
            objective="max_profit", thresholds=thresholds, fitted_on="validation",
        )
        approved = decide_global(probs, variant_decision.threshold)
        report = policy_report(approved, y_valid, probs, exposure_valid, cost_model,
                               label=f"{method} @ own optimum")
        breakeven = decide_breakeven(probs, exposure_valid, cost_model)
        breakeven_report = policy_report(breakeven, y_valid, probs, exposure_valid,
                                         cost_model, label=f"{method} @ break-even")
        metrics = evaluate_predictions(y_valid, probs, threshold=variant_decision.threshold)
        calibration = evaluate_calibration(y_valid, probs)
        calibration_business.append({
            "calibration": method,
            "optimal_threshold": variant_decision.threshold,
            "roc_auc": metrics["roc_auc"], "pr_auc": metrics["pr_auc"],
            "ks": metrics["ks"], "gini": metrics["gini"],
            "brier": calibration["brier"], "ece": calibration["ece"],
            "calibration_slope": calibration["calibration_slope"],
            "global_approval_rate": report["approval_rate"],
            "global_bad_rate": report["bad_rate_approved"],
            "global_realised_per_1000": report["realised_profit_per_1000"],
            "global_expected_per_1000": report["expected_profit_per_1000"],
            "breakeven_approval_rate": breakeven_report["approval_rate"],
            "breakeven_realised_per_1000": breakeven_report["realised_profit_per_1000"],
            "breakeven_expected_per_1000": breakeven_report["expected_profit_per_1000"],
        })
        logger.info("calibration %-8s t*=%.4f approve %.1f%% realised %+.0f expected %+.0f",
                    method, variant_decision.threshold, 100 * report["approval_rate"],
                    report["realised_profit_per_1000"], report["expected_profit_per_1000"])

    # ------------------------------------------------------------ sensitivity
    sensitivity_cfg = cfg["business.sensitivity"]
    margins = [float(v) for v in sensitivity_cfg["margin_rate"]]
    recoveries = [float(v) for v in sensitivity_cfg["recovery_rate"]]

    threshold_matrix, approval_matrix, profit_matrix = [], [], []
    for recovery in recoveries:
        t_row, a_row, p_row = [], [], []
        for margin in margins:
            variant = cost_model.with_overrides(margin_rate=margin, recovery_rate=recovery)
            variant_curve = profit_curve(y_valid, p, exposure_valid, variant,
                                         thresholds=thresholds)
            best = variant_curve.loc[variant_curve["total_profit"].idxmax()]
            t_row.append(float(best["threshold"]))
            a_row.append(float(best["approval_rate"]))
            p_row.append(float(best["profit_per_1000_applications"]))
        threshold_matrix.append(t_row)
        approval_matrix.append(a_row)
        profit_matrix.append(p_row)

    one_way = []
    for parameter, values in (("margin_rate", margins), ("recovery_rate", recoveries),
                              ("ead_fraction", [float(v) for v in sensitivity_cfg["ead_fraction"]]),
                              ("origination_cost",
                               [float(v) for v in sensitivity_cfg["origination_cost"]])):
        for value in values:
            variant = cost_model.with_overrides(**{parameter: value})
            variant_curve = profit_curve(y_valid, p, exposure_valid, variant,
                                         thresholds=thresholds)
            best = variant_curve.loc[variant_curve["total_profit"].idxmax()]
            median_p_star = float(np.median(variant.breakeven_probability(exposure_valid)))
            one_way.append({
                "parameter": parameter, "value": value,
                "optimal_threshold": float(best["threshold"]),
                "median_applicant_p_star": median_p_star,
                "approval_rate": float(best["approval_rate"]),
                "bad_rate_approved": float(best["bad_rate_approved"]),
                "realised_profit_per_1000": float(best["profit_per_1000_applications"]),
            })

    # ------------------------------------------------------------- bootstrap
    boot_cfg = cfg["business.bootstrap"]
    bootstrap_results = {}
    # All three share the (probabilities, exposures, labels) signature so the
    # bootstrap can call them uniformly; each ignores what it does not need.
    def _global(pb, _eb, _yb):
        return decide_global(pb, global_threshold)

    def _breakeven(pb, eb, _yb):
        return decide_breakeven(pb, eb, cost_model)

    def _approve_all(pb, _eb, _yb):
        return np.ones(len(pb), dtype=bool)

    for name, fn in (
        ("global economic threshold", _global),
        ("applicant-specific break-even", _breakeven),
        ("approve everyone", _approve_all),
    ):
        with timed(logger, f"bootstrap: {name}"):
            bootstrap_results[name] = bootstrap_policy(
                fn, y_valid, p, exposure_valid, cost_model,
                n_resamples=int(boot_cfg["n_resamples"]), seed=int(boot_cfg["seed"]),
                confidence=float(boot_cfg["confidence"]),
            )
        ci = bootstrap_results[name]["realised_profit_per_1000"]
        logger.info("%-32s realised/1000 = %+.0f  95%% CI [%+.0f, %+.0f]",
                    name, ci["mean"], ci["lower"], ci["upper"])

    # ------------------------------------------------------ worked examples
    rng = np.random.default_rng(seed)
    order = np.argsort(p)
    picks = [order[int(q * (len(order) - 1))] for q in (0.10, 0.50, 0.85, 0.95, 0.995)]
    picks += [int(rng.choice(np.where(exposure_valid > np.percentile(exposure_valid, 99))[0]))]

    examples = []
    for rank, i in enumerate(picks, start=1):
        e = float(exposure_valid[i])
        pi = float(p[i])
        p_star_i = float(cost_model.breakeven_probability(e))
        ev_approve = float(cost_model.expected_profit_of_approving(pi, e))
        ev_reject = -float(cost_model.cost_of_rejection(e))
        examples.append({
            "example": f"applicant-{rank:02d}",
            "calibrated_pd": round(pi, 5),
            "loan_amount_mu": round(e, 0),
            "applicant_breakeven_threshold": round(p_star_i, 5),
            "global_threshold": round(global_threshold, 5),
            "expected_profit_if_approved_mu": round(ev_approve, 0),
            "expected_outcome_if_rejected_mu": round(ev_reject, 0),
            "decision_global_policy": "APPROVE" if pi < global_threshold else "REJECT",
            "decision_applicant_policy": "APPROVE" if pi < p_star_i else "REJECT",
        })

    # --------------------------------------------------------------- figures
    profit_curves(curve, global_threshold, figures / "01_profit_curves.png")
    policy_comparison(reports, figures / "02_policy_comparison.png")
    threshold_distribution(p_star, global_threshold, figures / "03_threshold_distribution.png")
    decision_flow(p, p_star, decide_breakeven(p, exposure_valid, cost_model),
                  figures / "04_decision_boundary.png")
    sensitivity_heatmap(np.array(threshold_matrix), margins, recoveries,
                        "margin rate", "recovery rate",
                        "Optimal global threshold by economic assumption",
                        figures / "05_sensitivity_threshold.png", fmt="{:.3f}")
    sensitivity_heatmap(np.array(approval_matrix) * 100, margins, recoveries,
                        "margin rate", "recovery rate",
                        "Approval rate % at the optimum",
                        figures / "06_sensitivity_approval.png", fmt="{:.1f}")

    # --------------------------------------------------------------- outputs
    curve.to_csv(Path(cfg["paths.reports"]) / "profit_curve.csv", index=False)
    pd.DataFrame(reports).to_csv(Path(cfg["paths.reports"]) / "policy_comparison.csv", index=False)
    pd.DataFrame(one_way).to_csv(Path(cfg["paths.reports"]) / "sensitivity.csv", index=False)
    pd.DataFrame(examples).to_csv(Path(cfg["paths.reports"]) / "decision_examples.csv", index=False)

    chosen = next(r for r in reports if r["policy"] == "global economic threshold")
    frozen_policy = {
        "model": PRODUCTION_CONFIG,
        "feature_set": "full_no_xr",
        "n_features": len(columns),
        "calibration": SELECTED_CALIBRATION,
        "policy_type": "global threshold",
        "threshold": global_threshold,
        "fitted_on": "validation",
        "cost_model": cost_model.to_dict(),
        "approval_rate": chosen["approval_rate"],
        "bad_rate_approved": chosen["bad_rate_approved"],
        "expected_profit_per_1000": chosen["expected_profit_per_1000"],
        "realised_profit_per_1000": chosen["realised_profit_per_1000"],
    }

    write_json({
        "economic_assumptions": {**cost_model.to_dict(), "source": "configs/economics.yaml",
                                 "status": "PROJECT ASSUMPTIONS, not measured facts"},
        "split_usage": {"model": "train", "calibration": "calib",
                        "policy_development": "valid", "test": "NOT READ",
                        "n_test_excluded": n_test,
                        "caveat": "validation is now a spent model-selection resource"},
        "model": {"config": PRODUCTION_CONFIG, **meta},
        "global_threshold": {
            "realised_optimum": global_threshold,
            "expected_optimum": expected_optimum,
            "decision": decision.to_dict(),
        },
        "applicant_threshold_profile": threshold_profile,
        "policies": reports,
        "bad_rate_ceilings": ceilings,
        "calibration_business": calibration_business,
        "sensitivity_one_way": one_way,
        "sensitivity_grid": {
            "margins": margins, "recoveries": recoveries,
            "optimal_threshold": threshold_matrix,
            "approval_rate": approval_matrix,
            "realised_profit_per_1000": profit_matrix,
        },
        "bootstrap": bootstrap_results,
        "examples": examples,
        "frozen_policy": frozen_policy,
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }, Path(cfg["paths.metrics"]) / "decision_policy.json")

    write_json(frozen_policy, Path(cfg["paths.models"]) / "decision_policy.json",
               with_provenance=True)

    logger.info("=" * 78)
    logger.info("FROZEN POLICY: %s + %s calibration, global threshold %.4f",
                PRODUCTION_CONFIG, SELECTED_CALIBRATION, global_threshold)
    logger.info("approval %.2f%%, approved bad rate %.2f%%, realised %+.0f MU/1000",
                100 * chosen["approval_rate"], 100 * chosen["bad_rate_approved"],
                chosen["realised_profit_per_1000"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
