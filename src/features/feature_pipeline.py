"""Assemble the applicant-level feature matrix.

Order of operations
-------------------
1. Build the application base (one row per applicant).
2. Build each relational aggregate independently, persisting it to Parquet and
   freeing it before the next table is opened. Only one large table is resident
   at any moment.
3. Join the aggregates onto the base, asserting after every join that the
   applicant count is unchanged and the key is still unique.
4. Add cross-table ratios that need columns from more than one source.
5. Add history-presence indicators.

Every join goes through :func:`safe_left_join`, which raises rather than warns.
A left join that silently multiplies rows produces a feature matrix that looks
correct and trains a model that is not.

Coverage is expected to be partial and is not an error: 29.1% of applicants
have credit-card history, 85.8% have bureau records. A missing aggregate means
"no such history", which is information, so the columns are left as NaN and an
explicit ``HAS_*_HISTORY`` flag is emitted alongside.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.load import available_memory_mb, table_path
from src.features.aggregation import assert_unique_key, downcast, safe_left_join, safe_ratio
from src.features.application_features import build_application_features
from src.features.bureau_features import build_bureau_features
from src.features.credit_card_features import build_credit_card_features
from src.features.installment_features import build_installment_features
from src.features.pos_cash_features import build_pos_cash_features
from src.features.previous_application_features import build_previous_application_features
from src.utils.logging import get_logger, timed

logger = get_logger(__name__)

FAMILY_PREFIXES = ("APP_", "BUREAU_", "PREV_", "INST_", "POS_", "CC_")


class StageRecorder:
    """Track runtime and memory for each stage, for the Phase 4 report."""

    def __init__(self) -> None:
        self.stages: list[dict[str, Any]] = []

    def record(self, name: str, seconds: float, rows: int, features: int,
               extra: dict | None = None) -> None:
        free = available_memory_mb()
        self.stages.append({
            "stage": name,
            "seconds": round(seconds, 1),
            "output_rows": rows,
            "output_features": features,
            "free_memory_mb_after": round(free) if free else None,
            **(extra or {}),
        })


def build_relational_aggregates(cfg, interim_dir: Path, recorder: StageRecorder) -> dict[str, Path]:
    """Build each relational aggregate, persist it, and free it immediately."""
    interim_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    stats: dict[str, dict] = {}

    builders = [
        ("bureau", lambda: build_bureau_features(
            table_path(cfg, "bureau"), table_path(cfg, "bureau_balance"),
            chunk_size=int(cfg["data.chunk_size"]) * 3)),
        ("previous_application", lambda: build_previous_application_features(
            table_path(cfg, "previous_application"))),
        ("installments", lambda: build_installment_features(
            table_path(cfg, "installments_payments"),
            n_partitions=8, chunk_size=int(cfg["data.chunk_size"]) * 2)),
        ("pos_cash", lambda: build_pos_cash_features(
            table_path(cfg, "pos_cash_balance"),
            n_partitions=4, chunk_size=int(cfg["data.chunk_size"]) * 2)),
        ("credit_card", lambda: build_credit_card_features(
            table_path(cfg, "credit_card_balance"),
            n_partitions=4, chunk_size=int(cfg["data.chunk_size"]) + 500_000)),
    ]

    for name, builder in builders:
        start = time.perf_counter()
        with timed(logger, f"building {name} features"):
            features, build_stats = builder()

        assert_unique_key(features, "SK_ID_CURR", name)
        out = interim_dir / f"{name}_features.parquet"
        features.to_parquet(out)
        paths[name] = out
        stats[name] = build_stats

        recorder.record(name, time.perf_counter() - start, len(features),
                        features.shape[1], {"parquet_mb": round(out.stat().st_size / 1024**2, 1)})
        logger.info("persisted %s -> %s (%.1f MB)", name, out.name, out.stat().st_size / 1024**2)

        del features
        gc.collect()

    return paths, stats


def assemble(
    cfg,
    application_table: str,
    aggregate_paths: dict[str, Path],
    recorder: StageRecorder,
) -> tuple[pd.DataFrame, dict]:
    """Join the aggregates onto the application base."""
    start = time.perf_counter()
    key = cfg["data.primary_key"]

    base, app_stats = build_application_features(table_path(cfg, application_table))
    assert_unique_key(base, key, "application")
    n_applicants = len(base)

    coverage: dict[str, float] = {}
    for name, path in aggregate_paths.items():
        aggregate = pd.read_parquet(path)
        before = len(base)
        base = safe_left_join(base, aggregate, on=key, label=name, expect_rows=before)

        marker = aggregate.columns[0]
        matched = int(base[marker].notna().sum())
        coverage[name] = matched / n_applicants
        # Absence of history is information, so it gets an explicit flag rather
        # than being left for the model to infer from a block of NaNs.
        base[f"HAS_{name.upper()}_HISTORY"] = base[marker].notna().astype("int8")

        del aggregate
        gc.collect()

    # --- cross-table ratios -------------------------------------------------
    # These need columns from more than one source, so they cannot live in any
    # single feature module.
    if "BUREAU_AMT_DEBT_TOTAL" in base:
        base["XR_BUREAU_DEBT_TO_INCOME"] = safe_ratio(
            base["BUREAU_AMT_DEBT_TOTAL"], base["AMT_INCOME_TOTAL"])
        base["XR_BUREAU_DEBT_TO_CREDIT_REQUESTED"] = safe_ratio(
            base["BUREAU_AMT_DEBT_TOTAL"], base["AMT_CREDIT"])
    if "BUREAU_AMT_ANNUITY_TOTAL" in base:
        # Total debt service across the bureau book plus the loan being applied
        # for, over income - the closest thing here to a true DTI.
        total_annuity = base["BUREAU_AMT_ANNUITY_TOTAL"].fillna(0) + base["AMT_ANNUITY"].fillna(0)
        base["XR_TOTAL_ANNUITY_TO_INCOME"] = safe_ratio(total_annuity, base["AMT_INCOME_TOTAL"])
    if "PREV_AMT_CREDIT_MEAN" in base:
        base["XR_CREDIT_TO_PREV_MEAN"] = safe_ratio(
            base["AMT_CREDIT"], base["PREV_AMT_CREDIT_MEAN"])
    if "INST_SHORTFALL_SUM" in base:
        base["XR_SHORTFALL_TO_INCOME"] = safe_ratio(
            base["INST_SHORTFALL_SUM"], base["AMT_INCOME_TOTAL"])

    base = downcast(base)
    assert_unique_key(base, key, "final")
    if len(base) != n_applicants:
        raise RuntimeError(
            f"applicant count changed during assembly: {n_applicants:,} -> {len(base):,}"
        )

    recorder.record("assemble", time.perf_counter() - start, len(base), base.shape[1])
    stats = {
        "application": app_stats,
        "coverage": coverage,
        "n_applicants": n_applicants,
        "n_columns": int(base.shape[1]),
    }
    return base, stats


def family_summary(frame: pd.DataFrame, target: str, key: str) -> pd.DataFrame:
    """Count features by naming prefix, for the report."""
    rows = []
    accounted: set[str] = {target, key}

    for prefix in FAMILY_PREFIXES:
        columns = [c for c in frame.columns if c.startswith(prefix)]
        accounted.update(columns)
        if columns:
            rows.append({
                "family": prefix.rstrip("_"),
                "n_features": len(columns),
                "mean_missing_pct": float(frame[columns].isna().mean().mean()),
            })

    cross = [c for c in frame.columns if c.startswith("XR_")]
    accounted.update(cross)
    if cross:
        rows.append({"family": "XR (cross-table)", "n_features": len(cross),
                     "mean_missing_pct": float(frame[cross].isna().mean().mean())})

    flags = [c for c in frame.columns if c.startswith("HAS_")]
    accounted.update(flags)
    if flags:
        rows.append({"family": "HAS_*_HISTORY", "n_features": len(flags),
                     "mean_missing_pct": float(frame[flags].isna().mean().mean())})

    raw = [c for c in frame.columns if c not in accounted]
    if raw:
        rows.append({"family": "raw application", "n_features": len(raw),
                     "mean_missing_pct": float(frame[raw].isna().mean().mean())})

    return pd.DataFrame(rows).sort_values("n_features", ascending=False).reset_index(drop=True)
