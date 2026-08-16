"""Credit-card monthly balances - CC_ features.

The thinnest coverage of any relational table: only 103,558 of 356,255
applicants (29.1%) have any credit-card history at all. Absence is therefore
itself a feature, and the pipeline emits an explicit ``HAS_CC_HISTORY``
indicator rather than letting the model infer it from a wall of NaNs.

Utilisation is the feature family that matters. It is computed as balance over
credit limit and clipped at 2.0: values above 1 are real (over-limit
positions), but the long tail produced by tiny or stale limits is noise, and
the clip point is stated here rather than hidden.

Aggregated directly on ``SK_ID_CURR``; routing through ``previous_application``
would drop 10.90% of this table's ``SK_ID_PREV`` values.
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from src.features.aggregation import (
    categorical_share,
    downcast,
    iter_id_partitions,
    safe_ratio,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

PREFIX = "CC_"
RECENT_MONTHS = -12
UTILISATION_CLIP = 2.0
MIN_OBS_FOR_TREND = 6

USECOLS = [
    "SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "AMT_BALANCE",
    "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT",
    "AMT_PAYMENT_CURRENT", "AMT_PAYMENT_TOTAL_CURRENT", "AMT_RECEIVABLE_PRINCIPAL",
    "AMT_TOTAL_RECEIVABLE", "CNT_DRAWINGS_ATM_CURRENT", "CNT_DRAWINGS_CURRENT",
    "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF",
]


def _slope(y: np.ndarray, x: np.ndarray) -> float:
    mask = ~(np.isnan(y) | np.isnan(x))
    if mask.sum() < MIN_OBS_FOR_TREND:
        return np.nan
    y, x = y[mask], x[mask]
    xc = x - x.mean()
    denom = float((xc**2).sum())
    return float((xc * (y - y.mean())).sum() / denom) if denom > 0 else np.nan


def _aggregate_partition(cc: pd.DataFrame) -> pd.DataFrame:
    cc["UTILISATION"] = safe_ratio(
        cc["AMT_BALANCE"], cc["AMT_CREDIT_LIMIT_ACTUAL"]
    ).clip(upper=UTILISATION_CLIP)
    cc["IS_DPD"] = (cc["SK_DPD"] > 0).astype("int8")
    cc["IS_DPD_DEF"] = (cc["SK_DPD_DEF"] > 0).astype("int8")
    cc["IS_ACTIVE"] = (cc["NAME_CONTRACT_STATUS"] == "Active").astype("int8")
    # Cash advances are priced worse than purchases and are a classic distress
    # signal, so ATM drawing share is tracked separately from total drawings.
    cc["ATM_SHARE"] = safe_ratio(cc["AMT_DRAWINGS_ATM_CURRENT"], cc["AMT_DRAWINGS_CURRENT"])
    cc["PAYMENT_TO_BALANCE"] = safe_ratio(cc["AMT_PAYMENT_CURRENT"], cc["AMT_BALANCE"])
    cc["HAS_DRAWING"] = (cc["AMT_DRAWINGS_CURRENT"].fillna(0) > 0).astype("int8")

    g = cc.groupby("SK_ID_CURR", observed=True)
    out = pd.DataFrame({
        f"{PREFIX}COUNT": g.size(),
        f"{PREFIX}N_CARDS": g["SK_ID_PREV"].nunique(),
        f"{PREFIX}MONTHS_MIN": g["MONTHS_BALANCE"].min(),
        f"{PREFIX}HISTORY_LENGTH_MONTHS": g["MONTHS_BALANCE"].max() - g["MONTHS_BALANCE"].min(),

        f"{PREFIX}BALANCE_MEAN": g["AMT_BALANCE"].mean(),
        f"{PREFIX}BALANCE_MAX": g["AMT_BALANCE"].max(),
        f"{PREFIX}BALANCE_STD": g["AMT_BALANCE"].std(),
        f"{PREFIX}LIMIT_MEAN": g["AMT_CREDIT_LIMIT_ACTUAL"].mean(),
        f"{PREFIX}LIMIT_MAX": g["AMT_CREDIT_LIMIT_ACTUAL"].max(),

        f"{PREFIX}UTILISATION_MEAN": g["UTILISATION"].mean(),
        f"{PREFIX}UTILISATION_MAX": g["UTILISATION"].max(),
        f"{PREFIX}UTILISATION_STD": g["UTILISATION"].std(),

        f"{PREFIX}DRAWINGS_TOTAL": g["AMT_DRAWINGS_CURRENT"].sum(),
        f"{PREFIX}DRAWINGS_MEAN": g["AMT_DRAWINGS_CURRENT"].mean(),
        f"{PREFIX}ATM_DRAWINGS_TOTAL": g["AMT_DRAWINGS_ATM_CURRENT"].sum(),
        f"{PREFIX}ATM_SHARE_MEAN": g["ATM_SHARE"].mean(),
        f"{PREFIX}CNT_DRAWINGS_MEAN": g["CNT_DRAWINGS_CURRENT"].mean(),
        f"{PREFIX}CNT_ATM_DRAWINGS_MEAN": g["CNT_DRAWINGS_ATM_CURRENT"].mean(),
        f"{PREFIX}DRAWING_MONTH_RATE": g["HAS_DRAWING"].mean(),

        f"{PREFIX}PAYMENT_MEAN": g["AMT_PAYMENT_CURRENT"].mean(),
        f"{PREFIX}PAYMENT_TOTAL": g["AMT_PAYMENT_TOTAL_CURRENT"].sum(),
        f"{PREFIX}PAYMENT_TO_BALANCE_MEAN": g["PAYMENT_TO_BALANCE"].mean(),
        f"{PREFIX}RECEIVABLE_PRINCIPAL_MEAN": g["AMT_RECEIVABLE_PRINCIPAL"].mean(),
        f"{PREFIX}TOTAL_RECEIVABLE_MAX": g["AMT_TOTAL_RECEIVABLE"].max(),

        f"{PREFIX}DPD_MAX": g["SK_DPD"].max(),
        f"{PREFIX}DPD_MEAN": g["SK_DPD"].mean(),
        f"{PREFIX}DPD_RATE": g["IS_DPD"].mean(),
        f"{PREFIX}DPD_DEF_MAX": g["SK_DPD_DEF"].max(),
        f"{PREFIX}DPD_DEF_RATE": g["IS_DPD_DEF"].mean(),
        f"{PREFIX}ACTIVE_RATE": g["IS_ACTIVE"].mean(),
    })

    recent = cc[cc["MONTHS_BALANCE"] >= RECENT_MONTHS]
    if not recent.empty:
        rg = recent.groupby("SK_ID_CURR", observed=True)
        out = out.join(pd.DataFrame({
            f"{PREFIX}RECENT_UTILISATION_MEAN": rg["UTILISATION"].mean(),
            f"{PREFIX}RECENT_UTILISATION_MAX": rg["UTILISATION"].max(),
            f"{PREFIX}RECENT_BALANCE_MEAN": rg["AMT_BALANCE"].mean(),
            f"{PREFIX}RECENT_DPD_RATE": rg["IS_DPD"].mean(),
            f"{PREFIX}RECENT_DRAWINGS_TOTAL": rg["AMT_DRAWINGS_CURRENT"].sum(),
        }), how="left")
        out[f"{PREFIX}UTILISATION_DETERIORATION"] = safe_ratio(
            out[f"{PREFIX}RECENT_UTILISATION_MEAN"], out[f"{PREFIX}UTILISATION_MEAN"]
        )
    del recent

    # Utilisation and balance trends, guarded by a minimum history length.
    trend_source = cc.dropna(subset=["MONTHS_BALANCE"])
    grouped = trend_source.groupby("SK_ID_CURR", observed=True)
    out[f"{PREFIX}UTILISATION_TREND"] = grouped.apply(
        lambda d: _slope(d["UTILISATION"].to_numpy(dtype="float64"),
                         d["MONTHS_BALANCE"].to_numpy(dtype="float64")),
        include_groups=False,
    )
    out[f"{PREFIX}BALANCE_TREND"] = grouped.apply(
        lambda d: _slope(d["AMT_BALANCE"].to_numpy(dtype="float64"),
                         d["MONTHS_BALANCE"].to_numpy(dtype="float64")),
        include_groups=False,
    )
    del trend_source, grouped

    out = out.join(
        categorical_share(cc, "SK_ID_CURR", "NAME_CONTRACT_STATUS", PREFIX, min_share=0.005),
        how="left",
    )
    out.index.name = "SK_ID_CURR"
    return out


def build_credit_card_features(
    path, *, n_partitions: int = 4, chunk_size: int = 1_500_000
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
    logger.info("credit_card: %s applicants, %d features",
                f"{len(features):,}", features.shape[1])
    return features, stats
