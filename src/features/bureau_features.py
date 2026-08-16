"""Credit-bureau history - BUREAU_ features.

Two-stage architecture, as the schema demands:

    bureau_balance  --(SK_ID_BUREAU)-->  bureau  --(SK_ID_CURR)-->  applicant

``bureau_balance`` has no ``SK_ID_CURR`` column and can only reach the applicant
through ``bureau``. It is 27.3M rows and is streamed; because every statistic
taken from it is combinable (counts and sums of status dummies, min/max of the
month index), chunk boundaries are harmless here - unlike the installments
collapse, which needed whole groups at once.

STATUS encoding
---------------
``bureau_balance.STATUS`` is one of ``C`` (closed), ``X`` (unknown), or ``0``-``5``
counting months of delinquency, where 5 is the worst. The digits are mapped to
a numeric DPD bucket and ``C``/``X`` become NaN, so a "closed" month is not
silently treated as zero days past due.

Leakage
-------
``DAYS_CREDIT_UPDATE`` records when the bureau last refreshed its information.
The audit found **17 rows** (0.00099%, 17 applicants) where this is positive,
meaning the refresh arrived after the application. Those individual values are
set to NaN; the rest of the row stays, since nothing else about it is
post-application.

``DAYS_CREDIT_ENDDATE`` is positive for 37.4% of rows and is kept: it is the
contractually scheduled end of an existing credit, known when the application
is made, not an observed outcome.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import iter_chunks, read_table
from src.features.aggregation import (
    StreamingGroupAggregator,
    categorical_share,
    downcast,
    safe_ratio,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

PREFIX = "BUREAU_"
STATUS_TO_DPD = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
RECENT_DAYS = -365 * 2


def build_bureau_balance_aggregates(path, *, chunk_size: int = 3_000_000) -> pd.DataFrame:
    """Per-SK_ID_BUREAU monthly-history summary, computed by streaming."""
    agg = StreamingGroupAggregator(
        "SK_ID_BUREAU",
        {
            "MONTHS_BALANCE": ["min", "max", "count"],
            "DPD": ["max", "mean", "nonzero"],
            "IS_CLOSED": ["sum"],
            "IS_UNKNOWN": ["sum"],
            "IS_DELINQUENT": ["sum"],
            "IS_SEVERE": ["sum"],
        },
        prefix="BB_",
    )

    for chunk in iter_chunks(
        path, chunk_size=chunk_size, usecols=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"]
    ):
        status = chunk["STATUS"].astype("object")
        chunk["DPD"] = status.map(STATUS_TO_DPD).astype("float32")
        chunk["IS_CLOSED"] = (status == "C").astype("int8")
        chunk["IS_UNKNOWN"] = (status == "X").astype("int8")
        chunk["IS_DELINQUENT"] = (chunk["DPD"] > 0).astype("int8")
        # 60+ days past due is the conventional "serious delinquency" line.
        chunk["IS_SEVERE"] = (chunk["DPD"] >= 2).astype("int8")
        agg.update(chunk)
        del chunk, status
        gc.collect()

    out = agg.result()
    if out.empty:
        return out

    out["BB_MONTHS_OBSERVED"] = out["BB_COUNT"]
    out["BB_DELINQUENT_RATE"] = safe_ratio(out["BB_IS_DELINQUENT_SUM"], out["BB_COUNT"])
    out["BB_SEVERE_RATE"] = safe_ratio(out["BB_IS_SEVERE_SUM"], out["BB_COUNT"])
    out["BB_CLOSED_RATE"] = safe_ratio(out["BB_IS_CLOSED_SUM"], out["BB_COUNT"])
    out["BB_UNKNOWN_RATE"] = safe_ratio(out["BB_IS_UNKNOWN_SUM"], out["BB_COUNT"])
    return downcast(out)


def build_bureau_features(
    bureau_path,
    bureau_balance_path,
    *,
    chunk_size: int = 3_000_000,
) -> tuple[pd.DataFrame, dict]:
    """Applicant-level bureau features."""
    stats: dict[str, object] = {}

    with_balance = build_bureau_balance_aggregates(bureau_balance_path, chunk_size=chunk_size)
    stats["bureau_balance_groups"] = int(len(with_balance))

    usecols = [
        "SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "CREDIT_CURRENCY", "CREDIT_TYPE",
        "DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT",
        "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_OVERDUE",
        "DAYS_CREDIT_UPDATE", "AMT_ANNUITY",
    ]
    bureau = read_table(Path(bureau_path), usecols=usecols)
    stats["bureau_rows"] = int(len(bureau))

    # Leakage fix: null the 17 post-application refresh timestamps.
    post_app = bureau["DAYS_CREDIT_UPDATE"] > 0
    stats["days_credit_update_nulled"] = int(post_app.sum())
    bureau.loc[post_app, "DAYS_CREDIT_UPDATE"] = np.nan
    logger.info("nulled %d post-application DAYS_CREDIT_UPDATE values", int(post_app.sum()))

    bureau = bureau.merge(with_balance, how="left", left_on="SK_ID_BUREAU", right_index=True)
    stats["bureau_rows_with_balance"] = int(bureau["BB_COUNT"].notna().sum())
    del with_balance
    gc.collect()

    bureau["IS_ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype("int8")
    bureau["IS_CLOSED"] = (bureau["CREDIT_ACTIVE"] == "Closed").astype("int8")
    bureau["IS_OVERDUE"] = (bureau["CREDIT_DAY_OVERDUE"] > 0).astype("int8")
    bureau["HAS_PROLONG"] = (bureau["CNT_CREDIT_PROLONG"] > 0).astype("int8")
    bureau["DEBT_TO_CREDIT"] = safe_ratio(bureau["AMT_CREDIT_SUM_DEBT"], bureau["AMT_CREDIT_SUM"])
    bureau["IS_RECENT"] = (bureau["DAYS_CREDIT"] >= RECENT_DAYS).astype("int8")

    g = bureau.groupby("SK_ID_CURR", observed=True)
    features = pd.DataFrame({
        # --- counts -------------------------------------------------------
        f"{PREFIX}COUNT": g.size(),
        f"{PREFIX}ACTIVE_COUNT": g["IS_ACTIVE"].sum(),
        f"{PREFIX}CLOSED_COUNT": g["IS_CLOSED"].sum(),
        f"{PREFIX}ACTIVE_RATIO": g["IS_ACTIVE"].mean(),
        f"{PREFIX}OVERDUE_COUNT": g["IS_OVERDUE"].sum(),
        f"{PREFIX}OVERDUE_RATIO": g["IS_OVERDUE"].mean(),
        f"{PREFIX}PROLONG_COUNT": g["HAS_PROLONG"].sum(),
        f"{PREFIX}CREDIT_TYPE_NUNIQUE": g["CREDIT_TYPE"].nunique(),

        # --- exposure -----------------------------------------------------
        f"{PREFIX}AMT_CREDIT_SUM_TOTAL": g["AMT_CREDIT_SUM"].sum(),
        f"{PREFIX}AMT_CREDIT_SUM_MEAN": g["AMT_CREDIT_SUM"].mean(),
        f"{PREFIX}AMT_CREDIT_SUM_MAX": g["AMT_CREDIT_SUM"].max(),
        f"{PREFIX}AMT_CREDIT_SUM_MIN": g["AMT_CREDIT_SUM"].min(),
        f"{PREFIX}AMT_DEBT_TOTAL": g["AMT_CREDIT_SUM_DEBT"].sum(),
        f"{PREFIX}AMT_DEBT_MEAN": g["AMT_CREDIT_SUM_DEBT"].mean(),
        f"{PREFIX}AMT_DEBT_MAX": g["AMT_CREDIT_SUM_DEBT"].max(),
        f"{PREFIX}AMT_LIMIT_TOTAL": g["AMT_CREDIT_SUM_LIMIT"].sum(),
        f"{PREFIX}AMT_ANNUITY_TOTAL": g["AMT_ANNUITY"].sum(),
        f"{PREFIX}DEBT_TO_CREDIT_MEAN": g["DEBT_TO_CREDIT"].mean(),
        f"{PREFIX}DEBT_TO_CREDIT_MAX": g["DEBT_TO_CREDIT"].max(),

        # --- delinquency --------------------------------------------------
        f"{PREFIX}AMT_OVERDUE_TOTAL": g["AMT_CREDIT_SUM_OVERDUE"].sum(),
        f"{PREFIX}AMT_OVERDUE_MAX": g["AMT_CREDIT_SUM_OVERDUE"].max(),
        f"{PREFIX}MAX_OVERDUE_AMT_MEAN": g["AMT_CREDIT_MAX_OVERDUE"].mean(),
        f"{PREFIX}MAX_OVERDUE_AMT_MAX": g["AMT_CREDIT_MAX_OVERDUE"].max(),
        f"{PREFIX}DAY_OVERDUE_MAX": g["CREDIT_DAY_OVERDUE"].max(),
        f"{PREFIX}DAY_OVERDUE_MEAN": g["CREDIT_DAY_OVERDUE"].mean(),

        # --- history length and recency ------------------------------------
        f"{PREFIX}DAYS_CREDIT_MIN": g["DAYS_CREDIT"].min(),
        f"{PREFIX}DAYS_CREDIT_MAX": g["DAYS_CREDIT"].max(),
        f"{PREFIX}DAYS_CREDIT_MEAN": g["DAYS_CREDIT"].mean(),
        f"{PREFIX}HISTORY_LENGTH_DAYS": g["DAYS_CREDIT"].max() - g["DAYS_CREDIT"].min(),
        f"{PREFIX}DAYS_ENDDATE_FACT_MAX": g["DAYS_ENDDATE_FACT"].max(),
        f"{PREFIX}DAYS_CREDIT_ENDDATE_MAX": g["DAYS_CREDIT_ENDDATE"].max(),
        f"{PREFIX}DAYS_UPDATE_MAX": g["DAYS_CREDIT_UPDATE"].max(),
        f"{PREFIX}RECENT_COUNT": g["IS_RECENT"].sum(),
        f"{PREFIX}RECENT_RATIO": g["IS_RECENT"].mean(),

        # --- monthly status history, via bureau_balance --------------------
        f"{PREFIX}BB_MONTHS_TOTAL": g["BB_MONTHS_OBSERVED"].sum(),
        f"{PREFIX}BB_MONTHS_MEAN": g["BB_MONTHS_OBSERVED"].mean(),
        f"{PREFIX}BB_DPD_MAX": g["BB_DPD_MAX"].max(),
        f"{PREFIX}BB_DPD_MEAN": g["BB_DPD_MEAN"].mean(),
        f"{PREFIX}BB_DELINQUENT_RATE_MEAN": g["BB_DELINQUENT_RATE"].mean(),
        f"{PREFIX}BB_DELINQUENT_RATE_MAX": g["BB_DELINQUENT_RATE"].max(),
        f"{PREFIX}BB_SEVERE_RATE_MEAN": g["BB_SEVERE_RATE"].mean(),
        f"{PREFIX}BB_CLOSED_RATE_MEAN": g["BB_CLOSED_RATE"].mean(),
        f"{PREFIX}BB_UNKNOWN_RATE_MEAN": g["BB_UNKNOWN_RATE"].mean(),
    })

    # Portfolio-level ratios, computed after aggregation so they describe the
    # applicant's whole bureau book rather than an average of per-credit ratios.
    features[f"{PREFIX}TOTAL_DEBT_TO_TOTAL_CREDIT"] = safe_ratio(
        features[f"{PREFIX}AMT_DEBT_TOTAL"], features[f"{PREFIX}AMT_CREDIT_SUM_TOTAL"]
    )
    features[f"{PREFIX}OVERDUE_TO_DEBT"] = safe_ratio(
        features[f"{PREFIX}AMT_OVERDUE_TOTAL"], features[f"{PREFIX}AMT_DEBT_TOTAL"]
    )

    # --- recent-window subset ---------------------------------------------
    recent = bureau[bureau["IS_RECENT"] == 1]
    if not recent.empty:
        rg = recent.groupby("SK_ID_CURR", observed=True)
        features = features.join(pd.DataFrame({
            f"{PREFIX}RECENT_ACTIVE_COUNT": rg["IS_ACTIVE"].sum(),
            f"{PREFIX}RECENT_OVERDUE_RATIO": rg["IS_OVERDUE"].mean(),
            f"{PREFIX}RECENT_AMT_CREDIT_SUM": rg["AMT_CREDIT_SUM"].sum(),
            f"{PREFIX}RECENT_DEBT_SUM": rg["AMT_CREDIT_SUM_DEBT"].sum(),
            f"{PREFIX}RECENT_BB_DPD_MAX": rg["BB_DPD_MAX"].max(),
        }), how="left")
    del recent
    gc.collect()

    for column in ("CREDIT_ACTIVE", "CREDIT_TYPE"):
        features = features.join(
            categorical_share(bureau, "SK_ID_CURR", column, PREFIX, min_share=0.005),
            how="left",
        )

    del bureau, g
    gc.collect()

    features.index.name = "SK_ID_CURR"
    features = downcast(features)
    stats["applicants"] = int(len(features))
    stats["features"] = int(features.shape[1])
    logger.info("bureau: %s applicants, %d features", f"{len(features):,}", features.shape[1])
    return features, stats
