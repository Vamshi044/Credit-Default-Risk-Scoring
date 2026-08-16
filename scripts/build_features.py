"""Phase 4 - build the applicant-level feature matrix.

Reads only from the raw directory; writes only to interim/processed on the
external data drive. Nothing under ``data/raw`` is modified.

Usage
-----
    python scripts/build_features.py
    python scripts/build_features.py --skip-aggregates   # reuse existing parquet
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load import available_memory_mb  # noqa: E402
from src.data.split import load_splits  # noqa: E402
from src.features.feature_pipeline import (  # noqa: E402
    StageRecorder,
    assemble,
    build_relational_aggregates,
    family_summary,
)
from src.utils.config import ensure_dirs, load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("build_features")

NEAR_CONSTANT_THRESHOLD = 0.9995
HIGH_CORRELATION_THRESHOLD = 0.95


def quality_report(frame: pd.DataFrame, target: str, key: str) -> dict:
    """Constant, near-constant, all-missing and pathological columns."""
    features = frame.drop(columns=[c for c in (target, key) if c in frame.columns])
    numeric = features.select_dtypes(include=[np.number])

    missing = features.isna().mean()
    dominant = {}
    for col in features.columns:
        counts = features[col].value_counts(dropna=True, normalize=True)
        if len(counts):
            dominant[col] = float(counts.iloc[0])

    infinite = {
        col: int(np.isinf(numeric[col]).sum())
        for col in numeric.columns
        if np.isinf(numeric[col]).any()
    }

    return {
        "n_features": int(features.shape[1]),
        "all_missing": sorted(missing[missing == 1.0].index.tolist()),
        "over_90pct_missing": sorted(missing[missing > 0.90].index.tolist()),
        "constant": sorted([c for c, d in dominant.items() if d >= 1.0]),
        "near_constant": sorted([
            c for c, d in dominant.items()
            if NEAR_CONSTANT_THRESHOLD <= d < 1.0
        ]),
        "infinite_values": infinite,
        "mean_missing_pct": float(missing.mean()),
        "median_missing_pct": float(missing.median()),
    }


def correlated_pairs(frame: pd.DataFrame, threshold: float, max_features: int = 400) -> list[dict]:
    """Highly correlated feature pairs.

    Restricted to the most-populated numeric columns: a full pairwise
    correlation over 600+ features costs more memory than this machine has
    spare, and the pairs that matter are among well-populated columns anyway.
    """
    numeric = frame.select_dtypes(include=[np.number])
    populated = numeric.isna().mean().nsmallest(max_features).index
    subset = numeric[populated]

    corr = subset.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    stacked = upper.stack()
    hits = stacked[stacked >= threshold].sort_values(ascending=False)
    return [{"a": a, "b": b, "r": float(r)} for (a, b), r in hits.items()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-aggregates", action="store_true",
                        help="reuse existing interim parquet files")
    args = parser.parse_args()

    cfg = load_config()
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))

    key = cfg["data.primary_key"]
    target = cfg["data.target"]
    interim = Path(cfg["paths.interim"])
    processed = Path(cfg["paths.processed"])
    recorder = StageRecorder()

    start_free = available_memory_mb()
    logger.info("free memory at start: %s MB", round(start_free) if start_free else "unknown")
    overall_start = time.perf_counter()

    # --- relational aggregates ---------------------------------------------
    if args.skip_aggregates:
        paths = {
            name: interim / f"{name}_features.parquet"
            for name in ("bureau", "previous_application", "installments", "pos_cash", "credit_card")
        }
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise SystemExit(f"--skip-aggregates given but these are absent: {missing}")
        build_stats = {"skipped": True}
    else:
        paths, build_stats = build_relational_aggregates(cfg, interim, recorder)

    # --- assemble train ------------------------------------------------------
    features, assemble_stats = assemble(cfg, "application_train", paths, recorder)

    # --- validation ----------------------------------------------------------
    splits = load_splits(processed / "splits.parquet")
    merged = features[[key]].merge(splits, on=key, how="left", validate="one_to_one")
    unassigned = int(merged["split"].isna().sum())
    if unassigned:
        raise RuntimeError(f"{unassigned:,} applicants have no split assignment")

    if features[key].duplicated().any():
        raise RuntimeError("duplicate applicants in the feature matrix")
    if target not in features.columns:
        raise RuntimeError("target column missing from the feature matrix")

    # The target must never appear as a feature under another name.
    leaked = [
        c for c in features.columns
        if c != target and (c.upper().startswith("TARGET") or c.upper().endswith("_TARGET"))
    ]
    if leaked:
        raise RuntimeError(f"target-like columns leaked into features: {leaked}")

    quality = quality_report(features, target, key)
    families = family_summary(features, target, key)
    correlated = correlated_pairs(features, HIGH_CORRELATION_THRESHOLD)

    # --- persist --------------------------------------------------------------
    out = processed / "features_train.parquet"
    features.to_parquet(out, index=False)
    size_mb = out.stat().st_size / 1024**2
    logger.info("wrote %s (%.1f MB)", out, size_mb)

    # application_test carries no label and is built only for drift monitoring.
    test_features, _ = assemble(cfg, "application_test", paths, recorder)
    test_out = processed / "features_application_test.parquet"
    test_features.to_parquet(test_out, index=False)

    train_columns = set(features.columns) - {target}
    test_columns = set(test_features.columns)
    only_train = sorted(train_columns - test_columns)
    only_test = sorted(test_columns - train_columns)
    logger.info("columns only in train (excluding target): %s", only_train or "none")
    logger.info("columns only in test: %s", only_test or "none")
    del test_features
    gc.collect()

    total_seconds = time.perf_counter() - overall_start
    end_free = available_memory_mb()

    report = {
        "n_applicants": int(len(features)),
        "n_columns": int(features.shape[1]),
        "n_features": int(features.shape[1] - 2),
        "families": families.to_dict(orient="records"),
        "coverage": assemble_stats["coverage"],
        "quality": quality,
        "highly_correlated_pairs": correlated[:60],
        "n_highly_correlated_pairs": len(correlated),
        "column_parity": {"only_in_train": only_train, "only_in_test": only_test},
        "build_stats": build_stats,
        "stages": recorder.stages,
        "runtime_seconds_total": round(total_seconds, 1),
        "memory": {
            "free_mb_at_start": round(start_free) if start_free else None,
            "free_mb_at_end": round(end_free) if end_free else None,
            "min_free_mb_observed": min(
                (s["free_memory_mb_after"] for s in recorder.stages
                 if s["free_memory_mb_after"]), default=None),
        },
        "outputs": {
            "features_train": str(out),
            "features_train_mb": round(size_mb, 1),
            "features_test": str(test_out),
            "features_test_mb": round(test_out.stat().st_size / 1024**2, 1),
        },
    }
    write_json(report, Path(cfg["paths.metrics"]) / "feature_build_report.json")
    families.to_csv(Path(cfg["paths.reports"]) / "feature_families.csv", index=False)

    # Feature dictionary: one row per column.
    dictionary = pd.DataFrame({
        "feature": features.columns,
        "dtype": [str(features[c].dtype) for c in features.columns],
        "missing_pct": [float(features[c].isna().mean()) for c in features.columns],
        "n_unique": [int(features[c].nunique(dropna=True)) for c in features.columns],
        "family": [
            next((p.rstrip("_") for p in ("APP_", "BUREAU_", "PREV_", "INST_", "POS_",
                                          "CC_", "XR_", "HAS_") if c.startswith(p)),
                 "raw application")
            for c in features.columns
        ],
    })
    dictionary.to_csv(Path(cfg["paths.reports"]) / "feature_dictionary.csv", index=False)

    logger.info("=" * 70)
    logger.info("applicants     : %s", f"{len(features):,}")
    logger.info("total columns  : %d (features: %d)", features.shape[1], features.shape[1] - 2)
    logger.info("parquet size   : %.1f MB", size_mb)
    logger.info("runtime        : %.1f s", total_seconds)
    logger.info("min free RAM   : %s MB", report["memory"]["min_free_mb_observed"])
    logger.info("\n%s", families.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
