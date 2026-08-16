"""Point-of-sale and cash-loan monthly balances - POS_ features.

One row per contract per month, describing how a prior POS or cash loan was
running down: instalments remaining, and days past due at that snapshot.

Aggregated directly on ``SK_ID_CURR``. Routing through ``previous_application``
would silently discard 4.00% of this table's ``SK_ID_PREV`` values, which the
verification step showed are absent from that table in the original release.

``MONTHS_BALANCE`` is negative and measured backwards from the current
application; the audit found 0.0000% positive values, so no snapshot postdates
the application.

Streamed by applicant partition rather than by row: ``SK_DPD`` and
``SK_DPD_DEF`` need per-contract reasoning, and partitioning guarantees whole
applicants arrive together.
"""

from __future__ import annotations

import gc

import pandas as pd

from src.features.aggregation import (
    categorical_share,
    downcast,
    iter_id_partitions,
    safe_ratio,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

PREFIX = "POS_"
RECENT_MONTHS = -12

USECOLS = [
    "SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "CNT_INSTALMENT",
    "CNT_INSTALMENT_FUTURE", "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF",
]


def _aggregate_partition(pos: pd.DataFrame) -> pd.DataFrame:
    pos["IS_DPD"] = (pos["SK_DPD"] > 0).astype("int8")
    # SK_DPD_DEF excludes tolerated short delays, so it is the stricter signal.
    pos["IS_DPD_DEF"] = (pos["SK_DPD_DEF"] > 0).astype("int8")
    pos["IS_ACTIVE"] = (pos["NAME_CONTRACT_STATUS"] == "Active").astype("int8")
    pos["IS_COMPLETED"] = (pos["NAME_CONTRACT_STATUS"] == "Completed").astype("int8")
    pos["PROGRESS"] = 1.0 - safe_ratio(pos["CNT_INSTALMENT_FUTURE"], pos["CNT_INSTALMENT"])

    g = pos.groupby("SK_ID_CURR", observed=True)
    out = pd.DataFrame({
        f"{PREFIX}COUNT": g.size(),
        f"{PREFIX}N_CONTRACTS": g["SK_ID_PREV"].nunique(),
        f"{PREFIX}MONTHS_MIN": g["MONTHS_BALANCE"].min(),
        f"{PREFIX}MONTHS_MAX": g["MONTHS_BALANCE"].max(),
        f"{PREFIX}HISTORY_LENGTH_MONTHS": g["MONTHS_BALANCE"].max() - g["MONTHS_BALANCE"].min(),

        f"{PREFIX}DPD_MAX": g["SK_DPD"].max(),
        f"{PREFIX}DPD_MEAN": g["SK_DPD"].mean(),
        f"{PREFIX}DPD_SUM": g["SK_DPD"].sum(),
        f"{PREFIX}DPD_RATE": g["IS_DPD"].mean(),
        f"{PREFIX}DPD_DEF_MAX": g["SK_DPD_DEF"].max(),
        f"{PREFIX}DPD_DEF_MEAN": g["SK_DPD_DEF"].mean(),
        f"{PREFIX}DPD_DEF_RATE": g["IS_DPD_DEF"].mean(),

        f"{PREFIX}ACTIVE_RATE": g["IS_ACTIVE"].mean(),
        f"{PREFIX}COMPLETED_RATE": g["IS_COMPLETED"].mean(),
        f"{PREFIX}CNT_INSTALMENT_MEAN": g["CNT_INSTALMENT"].mean(),
        f"{PREFIX}CNT_INSTALMENT_FUTURE_MEAN": g["CNT_INSTALMENT_FUTURE"].mean(),
        f"{PREFIX}PROGRESS_MEAN": g["PROGRESS"].mean(),
        f"{PREFIX}PROGRESS_MAX": g["PROGRESS"].max(),
    })

    recent = pos[pos["MONTHS_BALANCE"] >= RECENT_MONTHS]
    if not recent.empty:
        rg = recent.groupby("SK_ID_CURR", observed=True)
        out = out.join(pd.DataFrame({
            f"{PREFIX}RECENT_COUNT": rg.size(),
            f"{PREFIX}RECENT_DPD_MAX": rg["SK_DPD"].max(),
            f"{PREFIX}RECENT_DPD_RATE": rg["IS_DPD"].mean(),
            f"{PREFIX}RECENT_ACTIVE_RATE": rg["IS_ACTIVE"].mean(),
        }), how="left")
    del recent

    out = out.join(
        categorical_share(pos, "SK_ID_CURR", "NAME_CONTRACT_STATUS", PREFIX, min_share=0.005),
        how="left",
    )
    out.index.name = "SK_ID_CURR"
    return out


def build_pos_cash_features(
    path, *, n_partitions: int = 4, chunk_size: int = 2_000_000
) -> tuple[pd.DataFrame, dict]:
    frames, stats = [], {"rows": 0}
    for partition in iter_id_partitions(
        path, "SK_ID_CURR", n_partitions, usecols=USECOLS, chunk_size=chunk_size
    ):
        stats["rows"] += len(partition)
        frames.append(_aggregate_partition(partition))
        del partition
        gc.collect()

    if not frames:
        return pd.DataFrame(), stats

    features = downcast(pd.concat(frames, axis=0))
    del frames
    gc.collect()
    stats["applicants"] = int(len(features))
    stats["features"] = int(features.shape[1])
    logger.info("pos_cash: %s applicants, %d features", f"{len(features):,}", features.shape[1])
    return features, stats
