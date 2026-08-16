"""Installment payment behaviour - INST_ features.

This is the highest-signal relational table and the one with the subtlest
correctness trap.

The split-payment trap
----------------------
``installments_payments`` has 743,407 duplicate rows on
``(SK_ID_PREV, NUM_INSTALMENT_NUMBER)``, covering 1,474,041 rows (10.83%). Those
are not corrupt data: one scheduled installment settled by several separate
payments. A measured example:

    SK_ID_PREV 1000005, installment 9, AMT_INSTALMENT 14,713.61
        payment 1:  14,710.82  on day -1445
        payment 2:       2.79  on day -1484

Computing ``AMT_PAYMENT / AMT_INSTALMENT`` row-wise reads the second row as a
99.98% shortfall on an installment that was in fact paid in full. Across
duplicated groups, 87.5% differ in payment amount and 87.7% share an identical
scheduled amount - the signature of split settlement, not of bad data.

So the pipeline collapses to one row per scheduled installment **first**:

    total_scheduled = first(AMT_INSTALMENT)   (identical within the group)
    total_paid      = sum(AMT_PAYMENT)
    days_paid       = max(DAYS_ENTRY_PAYMENT) (the settling payment)

and only then computes completion ratios, shortfalls and delays. Feature
definitions live in :func:`installment_level_frame`, which is unit-tested
against the real example above.

Sign convention
---------------
``DAYS_*`` are negative and measured backwards from the current application, so
"more recent" means **closer to zero**. Delay is therefore

    delay = DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT

with a positive delay meaning the payment landed after its due date. The
leakage audit measured 0.0000% of ``DAYS_ENTRY_PAYMENT`` values above zero, so
no payment in this dataset was recorded after the application date.
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from src.features.aggregation import downcast, iter_id_partitions, safe_ratio
from src.utils.logging import get_logger

logger = get_logger(__name__)

PREFIX = "INST_"

USECOLS = [
    "SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER", "NUM_INSTALMENT_VERSION",
    "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT",
]

DTYPES = {
    "SK_ID_CURR": "int32", "SK_ID_PREV": "int32",
    "NUM_INSTALMENT_NUMBER": "int16", "NUM_INSTALMENT_VERSION": "float32",
    "DAYS_INSTALMENT": "float32", "DAYS_ENTRY_PAYMENT": "float32",
    "AMT_INSTALMENT": "float32", "AMT_PAYMENT": "float32",
}

# "Recent" is defined as the last two years before the application. The window
# is stated here rather than buried in the code so the choice is reviewable.
RECENT_DAYS = -365 * 2
# A trend slope fitted on a handful of points is noise. Applicants below this
# are given NaN rather than an unstable slope.
MIN_OBS_FOR_TREND = 6


def installment_level_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Collapse raw payment rows to one row per scheduled installment.

    This is the function that fixes the split-payment trap; everything
    downstream consumes its output rather than the raw rows.
    """
    collapsed = rows.groupby(
        ["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER"], observed=True, sort=False
    ).agg(
        scheduled=("AMT_INSTALMENT", "first"),
        paid=("AMT_PAYMENT", "sum"),
        days_due=("DAYS_INSTALMENT", "first"),
        days_paid=("DAYS_ENTRY_PAYMENT", "max"),
        n_payments=("AMT_PAYMENT", "size"),
    ).reset_index()

    collapsed["completion_ratio"] = safe_ratio(collapsed["paid"], collapsed["scheduled"])
    diff = collapsed["scheduled"] - collapsed["paid"]
    # Shortfall and excess are kept as separate non-negative columns. A single
    # signed difference would let overpayments cancel underpayments when summed
    # across an applicant, hiding exactly the behaviour we care about.
    collapsed["shortfall"] = diff.clip(lower=0)
    collapsed["excess"] = (-diff).clip(lower=0)

    delay = collapsed["days_paid"] - collapsed["days_due"]
    collapsed["delay"] = delay
    collapsed["days_late"] = delay.clip(lower=0)
    collapsed["days_early"] = (-delay).clip(lower=0)
    collapsed["is_late"] = (delay > 0).astype("int8")
    collapsed["is_early"] = (delay < 0).astype("int8")
    # A missing payment date means the installment was never settled.
    collapsed["is_missed"] = collapsed["days_paid"].isna().astype("int8")
    collapsed["is_underpaid"] = (collapsed["shortfall"] > 1.0).astype("int8")
    collapsed["is_split"] = (collapsed["n_payments"] > 1).astype("int8")
    return collapsed


def _slope(y: np.ndarray, x: np.ndarray) -> float:
    """Least-squares slope, or NaN when it would be unstable."""
    mask = ~(np.isnan(y) | np.isnan(x))
    if mask.sum() < MIN_OBS_FOR_TREND:
        return np.nan
    y, x = y[mask], x[mask]
    x_centred = x - x.mean()
    denom = float((x_centred**2).sum())
    if denom <= 0:
        return np.nan
    return float((x_centred * (y - y.mean())).sum() / denom)


def _aggregate_partition(inst: pd.DataFrame) -> pd.DataFrame:
    """Applicant-level features from one partition of installment-level rows."""
    g = inst.groupby("SK_ID_CURR", observed=True)

    out = pd.DataFrame({
        f"{PREFIX}COUNT": g.size(),
        f"{PREFIX}N_LOANS": g["SK_ID_PREV"].nunique(),
        f"{PREFIX}LATE_COUNT": g["is_late"].sum(),
        f"{PREFIX}LATE_RATE": g["is_late"].mean(),
        f"{PREFIX}EARLY_RATE": g["is_early"].mean(),
        f"{PREFIX}MISSED_COUNT": g["is_missed"].sum(),
        f"{PREFIX}MISSED_RATE": g["is_missed"].mean(),
        f"{PREFIX}UNDERPAID_RATE": g["is_underpaid"].mean(),
        f"{PREFIX}SPLIT_PAYMENT_RATE": g["is_split"].mean(),

        f"{PREFIX}DELAY_MEAN": g["delay"].mean(),
        f"{PREFIX}DELAY_MEDIAN": g["delay"].median(),
        f"{PREFIX}DELAY_MAX": g["delay"].max(),
        f"{PREFIX}DELAY_STD": g["delay"].std(),
        f"{PREFIX}DAYS_LATE_MEAN": g["days_late"].mean(),
        f"{PREFIX}DAYS_LATE_MAX": g["days_late"].max(),
        f"{PREFIX}DAYS_EARLY_MEAN": g["days_early"].mean(),

        f"{PREFIX}COMPLETION_MEAN": g["completion_ratio"].mean(),
        f"{PREFIX}COMPLETION_MIN": g["completion_ratio"].min(),
        f"{PREFIX}COMPLETION_STD": g["completion_ratio"].std(),
        f"{PREFIX}SHORTFALL_SUM": g["shortfall"].sum(),
        f"{PREFIX}SHORTFALL_MAX": g["shortfall"].max(),
        f"{PREFIX}EXCESS_SUM": g["excess"].sum(),
        f"{PREFIX}SCHEDULED_SUM": g["scheduled"].sum(),
        f"{PREFIX}PAID_SUM": g["paid"].sum(),
        f"{PREFIX}SCHEDULED_MEAN": g["scheduled"].mean(),
        f"{PREFIX}PAID_MAX": g["paid"].max(),

        f"{PREFIX}DAYS_LAST_PAYMENT": g["days_paid"].max(),
        f"{PREFIX}DAYS_FIRST_PAYMENT": g["days_paid"].min(),
        f"{PREFIX}HISTORY_LENGTH_DAYS": g["days_due"].max() - g["days_due"].min(),
    })

    # Overall completion across the whole history, which is more stable than
    # the mean of per-installment ratios when installments differ in size.
    out[f"{PREFIX}OVERALL_COMPLETION"] = safe_ratio(
        out[f"{PREFIX}PAID_SUM"], out[f"{PREFIX}SCHEDULED_SUM"]
    )
    out[f"{PREFIX}SHORTFALL_TO_SCHEDULED"] = safe_ratio(
        out[f"{PREFIX}SHORTFALL_SUM"], out[f"{PREFIX}SCHEDULED_SUM"]
    )

    # --- recency: the same behaviour restricted to the last two years -------
    recent = inst[inst["days_due"] >= RECENT_DAYS]
    if not recent.empty:
        rg = recent.groupby("SK_ID_CURR", observed=True)
        recent_frame = pd.DataFrame({
            f"{PREFIX}RECENT_COUNT": rg.size(),
            f"{PREFIX}RECENT_LATE_RATE": rg["is_late"].mean(),
            f"{PREFIX}RECENT_DELAY_MEAN": rg["delay"].mean(),
            f"{PREFIX}RECENT_DELAY_MAX": rg["delay"].max(),
            f"{PREFIX}RECENT_COMPLETION_MEAN": rg["completion_ratio"].mean(),
            f"{PREFIX}RECENT_SHORTFALL_SUM": rg["shortfall"].sum(),
        })
        out = out.join(recent_frame, how="left")
        # Deterioration: recent lateness against lifetime lateness. Above 1
        # means the applicant is getting worse.
        out[f"{PREFIX}LATE_RATE_DETERIORATION"] = safe_ratio(
            out[f"{PREFIX}RECENT_LATE_RATE"], out[f"{PREFIX}LATE_RATE"]
        )

    # --- trend: slope of delay against due date, min 6 observations ---------
    trend = inst.dropna(subset=["delay", "days_due"]).groupby("SK_ID_CURR", observed=True)
    out[f"{PREFIX}DELAY_TREND"] = trend.apply(
        lambda d: _slope(d["delay"].to_numpy(), d["days_due"].to_numpy()),
        include_groups=False,
    )

    out.index.name = "SK_ID_CURR"
    return out


def build_installment_features(
    path,
    *,
    n_partitions: int = 8,
    chunk_size: int = 2_000_000,
) -> tuple[pd.DataFrame, dict]:
    """Applicant-level installment features.

    Partitions by ``SK_ID_CURR`` so that every payment of every installment of
    an applicant is present together, which is required for the split-payment
    collapse to be correct.
    """
    frames: list[pd.DataFrame] = []
    stats = {"raw_rows": 0, "installment_rows": 0, "split_installments": 0}

    for partition in iter_id_partitions(
        path, "SK_ID_CURR", n_partitions, usecols=USECOLS, chunk_size=chunk_size
    ):
        for col, dtype in DTYPES.items():
            partition[col] = partition[col].astype(dtype)

        stats["raw_rows"] += len(partition)
        inst = installment_level_frame(partition)
        del partition
        gc.collect()

        stats["installment_rows"] += len(inst)
        stats["split_installments"] += int(inst["is_split"].sum())

        frames.append(_aggregate_partition(inst))
        del inst
        gc.collect()

    if not frames:
        return pd.DataFrame(), stats

    features = pd.concat(frames, axis=0)
    del frames
    gc.collect()

    features = downcast(features)
    stats["applicants"] = int(len(features))
    stats["features"] = int(features.shape[1])
    logger.info(
        "installments: %s raw rows -> %s installments (%s split) -> %s applicants, %d features",
        f"{stats['raw_rows']:,}", f"{stats['installment_rows']:,}",
        f"{stats['split_installments']:,}", f"{stats['applicants']:,}", stats["features"],
    )
    return features, stats
