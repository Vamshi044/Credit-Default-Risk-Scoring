"""Application-form features - APP_ features.

The base table. Every applicant has exactly one row, so this is the frame the
relational aggregates are joined onto.

Ratios
------
Four ratios were validated against the target during EDA on the training split
before being committed to here, with Cohen's d measured for each:

    CREDIT_TO_GOODS      d = +0.242   strongest
    CREDIT_TO_ANNUITY    d = -0.126
    ANNUITY_TO_INCOME    d = +0.051
    CREDIT_TO_INCOME     d = -0.033   weakest

Zero denominators map to NaN rather than infinity - see
:func:`src.features.aggregation.safe_ratio`. Infinities break LightGBM's
histogram binning and silently corrupt the logistic baseline's scaler.

Outlier treatment
-----------------
None. Income has a genuine 18,000,090 maximum, 38.8x the 99th percentile, but
it is not clipped or winsorised here. Gradient-boosted trees split on rank and
are indifferent to it; the logistic baseline handles it with a quantile
transform inside its own pipeline, where the transform is fitted on training
data only. Clipping in the feature matrix would push a modelling decision into
shared state and would apply it to models that do not want it.

Sentinel
--------
``DAYS_EMPLOYED == 365243`` becomes NaN. EDA established it marks a group that
is 99.98% pensioners (30,831 of 30,834), mean age 59.7 against 40.4.

No separate indicator is created for it: ``FLAG_EMP_PHONE`` already encodes the
same split, disagreeing on only 9 of 172,205 training rows. Adding a redundant
column would inflate the feature count without adding information.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import read_table
from src.features.aggregation import downcast, safe_ratio
from src.utils.logging import get_logger

logger = get_logger(__name__)

PREFIX = "APP_"
SENTINEL = 365243

# Missingness indicators are created only where absence has a defensible
# meaning, not for every column with a NaN.
MISSING_INDICATOR_COLUMNS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
                             "AMT_ANNUITY", "AMT_GOODS_PRICE", "OWN_CAR_AGE"]

# The building-characteristics block is 50-70% missing and arrives in three
# near-identical flavours (_AVG, _MODE, _MEDI) correlated above 0.98. Keeping
# _AVG alone drops ~2/3 of those columns at negligible information cost.
REDUNDANT_SUFFIXES = ("_MODE", "_MEDI")
BUILDING_STEMS = (
    "APARTMENTS", "BASEMENTAREA", "YEARS_BEGINEXPLUATATION", "YEARS_BUILD",
    "COMMONAREA", "ELEVATORS", "ENTRANCES", "FLOORSMAX", "FLOORSMIN", "LANDAREA",
    "LIVINGAPARTMENTS", "LIVINGAREA", "NONLIVINGAPARTMENTS", "NONLIVINGAREA",
)


def _is_redundant_building_column(column: str) -> bool:
    return (
        column.endswith(REDUNDANT_SUFFIXES)
        and any(column.startswith(stem) for stem in BUILDING_STEMS)
    )


def build_application_features(
    path,
    *,
    target: str | None = "TARGET",
    drop_redundant_building: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load an application table and derive its engineered columns."""
    app = read_table(Path(path))
    stats: dict[str, object] = {"rows": int(len(app)), "raw_columns": int(app.shape[1])}

    sentinel_mask = app["DAYS_EMPLOYED"] == SENTINEL
    stats["days_employed_sentinel_nulled"] = int(sentinel_mask.sum())
    app.loc[sentinel_mask, "DAYS_EMPLOYED"] = np.nan

    if drop_redundant_building:
        dropped = [c for c in app.columns if _is_redundant_building_column(c)]
        app = app.drop(columns=dropped)
        stats["redundant_building_columns_dropped"] = len(dropped)
        logger.info("dropped %d redundant building columns (_MODE/_MEDI)", len(dropped))

    # --- validated ratios --------------------------------------------------
    app[f"{PREFIX}CREDIT_TO_GOODS"] = safe_ratio(app["AMT_CREDIT"], app["AMT_GOODS_PRICE"])
    app[f"{PREFIX}CREDIT_TO_ANNUITY"] = safe_ratio(app["AMT_CREDIT"], app["AMT_ANNUITY"])
    app[f"{PREFIX}ANNUITY_TO_INCOME"] = safe_ratio(app["AMT_ANNUITY"], app["AMT_INCOME_TOTAL"])
    app[f"{PREFIX}CREDIT_TO_INCOME"] = safe_ratio(app["AMT_CREDIT"], app["AMT_INCOME_TOTAL"])
    app[f"{PREFIX}GOODS_TO_INCOME"] = safe_ratio(app["AMT_GOODS_PRICE"], app["AMT_INCOME_TOTAL"])
    # Credit above the goods price means the applicant borrowed beyond the
    # purchase; EDA measured 8.77% default there against 6.80% below.
    app[f"{PREFIX}CREDIT_OVER_GOODS"] = (
        app["AMT_CREDIT"] > app["AMT_GOODS_PRICE"]
    ).astype("int8")

    # --- per-capita income -------------------------------------------------
    family = app["CNT_FAM_MEMBERS"].replace(0, np.nan)
    app[f"{PREFIX}INCOME_PER_MEMBER"] = safe_ratio(app["AMT_INCOME_TOTAL"], family)
    app[f"{PREFIX}CHILDREN_RATIO"] = safe_ratio(app["CNT_CHILDREN"], family)

    # --- time features, all negative and knowable at application -----------
    app[f"{PREFIX}AGE_YEARS"] = -app["DAYS_BIRTH"] / 365.25
    app[f"{PREFIX}EMPLOYED_YEARS"] = -app["DAYS_EMPLOYED"] / 365.25
    app[f"{PREFIX}EMPLOYED_TO_AGE"] = safe_ratio(
        -app["DAYS_EMPLOYED"], -app["DAYS_BIRTH"]
    )
    app[f"{PREFIX}INCOME_PER_EMPLOYED_YEAR"] = safe_ratio(
        app["AMT_INCOME_TOTAL"], -app["DAYS_EMPLOYED"] / 365.25
    )

    # --- external scores ---------------------------------------------------
    ext_columns = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in app]
    if ext_columns:
        ext = app[ext_columns]
        app[f"{PREFIX}EXT_SOURCE_MEAN"] = ext.mean(axis=1)
        app[f"{PREFIX}EXT_SOURCE_MIN"] = ext.min(axis=1)
        app[f"{PREFIX}EXT_SOURCE_MAX"] = ext.max(axis=1)
        app[f"{PREFIX}EXT_SOURCE_STD"] = ext.std(axis=1)
        app[f"{PREFIX}EXT_SOURCE_COUNT"] = ext.notna().sum(axis=1).astype("int8")
        # Product of the available scores: a cheap interaction that behaves
        # differently from the mean when one score is much lower than the rest.
        app[f"{PREFIX}EXT_SOURCE_PROD"] = ext.fillna(1.0).prod(axis=1)

    # --- document and contact flags ----------------------------------------
    document_flags = [c for c in app.columns if c.startswith("FLAG_DOCUMENT_")]
    if document_flags:
        app[f"{PREFIX}DOCUMENT_COUNT"] = app[document_flags].sum(axis=1).astype("int8")

    contact_flags = [c for c in ("FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE",
                                 "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL")
                     if c in app]
    if contact_flags:
        app[f"{PREFIX}CONTACT_COUNT"] = app[contact_flags].sum(axis=1).astype("int8")

    # --- targeted missingness indicators -----------------------------------
    created = []
    for column in MISSING_INDICATOR_COLUMNS:
        if column in app:
            app[f"{PREFIX}{column}_ISNA"] = app[column].isna().astype("int8")
            created.append(column)
    stats["missing_indicators_created"] = created

    stats["engineered_columns"] = int(sum(c.startswith(PREFIX) for c in app.columns))
    if target and target in app.columns:
        stats["has_target"] = True

    app = downcast(app)
    logger.info("application: %s rows, %d columns (%d engineered)",
                f"{len(app):,}", app.shape[1], stats["engineered_columns"])
    return app, stats
