"""Prior applications to Home Credit - PREV_ features.

What the lender already knows about this applicant from its own book: how often
they applied, how often they were refused, how much they asked for versus how
much was granted.

The refusal rate is the headline feature family. A prior refusal is the
lender's own earlier risk assessment, so it carries information that no bureau
record does.

Sentinels
---------
Five ``DAYS_*`` columns carry the 365243 sentinel at rates from 4.1% to 93.7%
(``DAYS_FIRST_DRAWING`` is 93.7%). They are converted to NaN before any
arithmetic; left in place they would drag every mean into the hundreds of
thousands.

``DAYS_LAST_DUE_1ST_VERSION`` is positive for 22.5% of rows. That is the
originally scheduled final due date, agreed when the prior loan was taken out,
so a future date is a plan rather than an observation and is retained.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import read_table
from src.features.aggregation import categorical_share, downcast, safe_ratio
from src.utils.logging import get_logger

logger = get_logger(__name__)

PREFIX = "PREV_"
SENTINEL = 365243
SENTINEL_COLUMNS = [
    "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE", "DAYS_TERMINATION",
]
RECENT_DAYS = -365 * 2

USECOLS = [
    "SK_ID_CURR", "SK_ID_PREV", "NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS",
    "NAME_YIELD_GROUP", "NAME_PRODUCT_TYPE", "CODE_REJECT_REASON", "NAME_CLIENT_TYPE",
    "AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT", "AMT_GOODS_PRICE",
    "RATE_DOWN_PAYMENT", "DAYS_DECISION", "CNT_PAYMENT", "SELLERPLACE_AREA",
    *SENTINEL_COLUMNS,
]


def build_previous_application_features(path) -> tuple[pd.DataFrame, dict]:
    prev = read_table(Path(path), usecols=USECOLS)
    stats: dict[str, object] = {"rows": int(len(prev))}

    sentinel_counts = {}
    for col in SENTINEL_COLUMNS:
        mask = prev[col] == SENTINEL
        sentinel_counts[col] = int(mask.sum())
        prev.loc[mask, col] = np.nan
    stats["sentinels_nulled"] = sentinel_counts
    logger.info("nulled %s sentinel values across %d columns",
                f"{sum(sentinel_counts.values()):,}", len(SENTINEL_COLUMNS))

    status = prev["NAME_CONTRACT_STATUS"].astype("object")
    prev["IS_APPROVED"] = (status == "Approved").astype("int8")
    prev["IS_REFUSED"] = (status == "Refused").astype("int8")
    prev["IS_CANCELED"] = (status == "Canceled").astype("int8")
    prev["IS_UNUSED"] = (status == "Unused offer").astype("int8")
    prev["IS_RECENT"] = (prev["DAYS_DECISION"] >= RECENT_DAYS).astype("int8")

    # How much less was granted than was asked for. Below 1 means the lender
    # trimmed the request, which is a softer signal than an outright refusal.
    prev["CREDIT_TO_APPLICATION"] = safe_ratio(prev["AMT_CREDIT"], prev["AMT_APPLICATION"])
    prev["CREDIT_TO_GOODS"] = safe_ratio(prev["AMT_CREDIT"], prev["AMT_GOODS_PRICE"])
    prev["ANNUITY_TO_CREDIT"] = safe_ratio(prev["AMT_ANNUITY"], prev["AMT_CREDIT"])

    g = prev.groupby("SK_ID_CURR", observed=True)
    features = pd.DataFrame({
        f"{PREFIX}COUNT": g.size(),
        f"{PREFIX}APPROVED_COUNT": g["IS_APPROVED"].sum(),
        f"{PREFIX}REFUSED_COUNT": g["IS_REFUSED"].sum(),
        f"{PREFIX}CANCELED_COUNT": g["IS_CANCELED"].sum(),
        f"{PREFIX}UNUSED_COUNT": g["IS_UNUSED"].sum(),
        f"{PREFIX}APPROVAL_RATIO": g["IS_APPROVED"].mean(),
        f"{PREFIX}REFUSAL_RATIO": g["IS_REFUSED"].mean(),
        f"{PREFIX}CANCEL_RATIO": g["IS_CANCELED"].mean(),

        f"{PREFIX}AMT_CREDIT_SUM": g["AMT_CREDIT"].sum(),
        f"{PREFIX}AMT_CREDIT_MEAN": g["AMT_CREDIT"].mean(),
        f"{PREFIX}AMT_CREDIT_MAX": g["AMT_CREDIT"].max(),
        f"{PREFIX}AMT_APPLICATION_MEAN": g["AMT_APPLICATION"].mean(),
        f"{PREFIX}AMT_APPLICATION_MAX": g["AMT_APPLICATION"].max(),
        f"{PREFIX}AMT_ANNUITY_MEAN": g["AMT_ANNUITY"].mean(),
        f"{PREFIX}AMT_GOODS_PRICE_MEAN": g["AMT_GOODS_PRICE"].mean(),
        f"{PREFIX}AMT_DOWN_PAYMENT_MEAN": g["AMT_DOWN_PAYMENT"].mean(),
        f"{PREFIX}RATE_DOWN_PAYMENT_MEAN": g["RATE_DOWN_PAYMENT"].mean(),

        f"{PREFIX}CREDIT_TO_APPLICATION_MEAN": g["CREDIT_TO_APPLICATION"].mean(),
        f"{PREFIX}CREDIT_TO_APPLICATION_MIN": g["CREDIT_TO_APPLICATION"].min(),
        f"{PREFIX}CREDIT_TO_GOODS_MEAN": g["CREDIT_TO_GOODS"].mean(),
        f"{PREFIX}ANNUITY_TO_CREDIT_MEAN": g["ANNUITY_TO_CREDIT"].mean(),

        f"{PREFIX}DAYS_DECISION_MAX": g["DAYS_DECISION"].max(),
        f"{PREFIX}DAYS_DECISION_MIN": g["DAYS_DECISION"].min(),
        f"{PREFIX}DAYS_DECISION_MEAN": g["DAYS_DECISION"].mean(),
        f"{PREFIX}HISTORY_LENGTH_DAYS": g["DAYS_DECISION"].max() - g["DAYS_DECISION"].min(),
        f"{PREFIX}CNT_PAYMENT_MEAN": g["CNT_PAYMENT"].mean(),
        f"{PREFIX}CNT_PAYMENT_SUM": g["CNT_PAYMENT"].sum(),
        f"{PREFIX}DAYS_TERMINATION_MAX": g["DAYS_TERMINATION"].max(),
        f"{PREFIX}DAYS_LAST_DUE_MAX": g["DAYS_LAST_DUE"].max(),
        f"{PREFIX}RECENT_COUNT": g["IS_RECENT"].sum(),
    })

    recent = prev[prev["IS_RECENT"] == 1]
    if not recent.empty:
        rg = recent.groupby("SK_ID_CURR", observed=True)
        features = features.join(pd.DataFrame({
            f"{PREFIX}RECENT_REFUSAL_RATIO": rg["IS_REFUSED"].mean(),
            f"{PREFIX}RECENT_APPROVAL_RATIO": rg["IS_APPROVED"].mean(),
            f"{PREFIX}RECENT_AMT_CREDIT_SUM": rg["AMT_CREDIT"].sum(),
        }), how="left")
        # Rising refusal rate is the lender's own view of the applicant getting worse.
        features[f"{PREFIX}REFUSAL_DETERIORATION"] = safe_ratio(
            features[f"{PREFIX}RECENT_REFUSAL_RATIO"], features[f"{PREFIX}REFUSAL_RATIO"]
        )
    del recent
    gc.collect()

    for column in ("NAME_CONTRACT_STATUS", "NAME_CONTRACT_TYPE", "NAME_YIELD_GROUP",
                   "CODE_REJECT_REASON", "NAME_CLIENT_TYPE", "NAME_PRODUCT_TYPE"):
        features = features.join(
            categorical_share(prev, "SK_ID_CURR", column, PREFIX, min_share=0.005),
            how="left",
        )

    del prev, g
    gc.collect()

    features.index.name = "SK_ID_CURR"
    features = downcast(features)
    stats["applicants"] = int(len(features))
    stats["features"] = int(features.shape[1])
    logger.info("previous_application: %s applicants, %d features",
                f"{len(features):,}", features.shape[1])
    return features, stats
