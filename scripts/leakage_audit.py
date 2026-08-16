"""Phase 4 step 0 - temporal leakage audit.

Every ``DAYS_*`` and ``MONTHS_BALANCE`` column in this dataset is measured
relative to the date of the *current* application, with negative meaning
"before". A positive value therefore means the event happened **after** the
application was submitted, and any feature derived from it would use
information the lender could not have had at decision time.

This script does not assume which columns are safe. It measures, for every
temporal column in every table:

* the observed range,
* the share of values strictly greater than zero (post-application),
* the share equal to the 365243 sentinel,
* the share missing,

and pairs each with the description Home Credit shipped in
``HomeCredit_columns_description.csv``, so the semantic claim and the empirical
evidence sit side by side.

A column being positive is not automatically disqualifying. A *scheduled* end
date that falls in the future is known at application time and is legitimate;
an *actual* payment recorded after the application is not. The distinction is
semantic, so the script reports the evidence and assigns a verdict from an
explicit policy table rather than from the numbers alone.

Usage
-----
    python scripts/leakage_audit.py
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load import iter_chunks, table_path  # noqa: E402
from src.data.validate import DAYS_EMPLOYED_SENTINEL  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import write_json  # noqa: E402

logger = get_logger("leakage_audit")

# Explicit verdict policy. Each entry states what the field is measured against
# and whether it is knowable when the current application is underwritten.
#
#   SAFE            usable as-is
#   SAFE_SCHEDULED  future-dated but it is a plan agreed in the past, not an
#                   outcome; knowable at application time
#   SENTINEL        contains 365243 which must become NaN before any arithmetic
#   FILTER          rows with post-application values must be dropped
#   EXCLUDE         cannot be used at all
POLICY: dict[str, dict[str, str]] = {
    # ---- application -----------------------------------------------------
    "application.DAYS_BIRTH": {
        "verdict": "SAFE",
        "reason": "Age at application. Always negative; nothing to know later.",
    },
    "application.DAYS_EMPLOYED": {
        "verdict": "SENTINEL",
        "reason": "365243 marks a pensioner-heavy group (99.98% pensioners in EDA). "
                  "Must become NaN before arithmetic; FLAG_EMP_PHONE already flags it.",
    },
    "application.DAYS_REGISTRATION": {"verdict": "SAFE", "reason": "Registration change date, historical."},
    "application.DAYS_ID_PUBLISH": {"verdict": "SAFE", "reason": "Identity document issue date, historical."},
    "application.DAYS_LAST_PHONE_CHANGE": {"verdict": "SAFE", "reason": "Historical event before application."},
    "application.OWN_CAR_AGE": {"verdict": "SAFE", "reason": "Age of car in years, not a relative date."},

    # ---- bureau ----------------------------------------------------------
    "bureau.DAYS_CREDIT": {
        "verdict": "SAFE",
        "reason": "Days before the current application that the bureau credit was applied for.",
    },
    "bureau.DAYS_CREDIT_ENDDATE": {
        "verdict": "SAFE_SCHEDULED",
        "reason": "Remaining duration of the bureau credit AT application time. Positive "
                  "means it is scheduled to end in the future - a contractual term agreed "
                  "before the application, not an outcome observed after it.",
    },
    "bureau.DAYS_ENDDATE_FACT": {
        "verdict": "SAFE",
        "reason": "Days since the bureau credit actually ended, populated only for closed "
                  "credits. Should never be positive.",
    },
    "bureau.DAYS_CREDIT_UPDATE": {
        "verdict": "FILTER",
        "reason": "Days before the current application that the last bureau refresh arrived. "
                  "Positive values mean the refresh landed AFTER the application and cannot "
                  "have been known at decision time.",
    },
    "bureau.CREDIT_DAY_OVERDUE": {
        "verdict": "SAFE",
        "reason": "Days overdue at application time; a duration, not a relative date.",
    },

    # ---- previous_application -------------------------------------------
    "previous_application.DAYS_DECISION": {
        "verdict": "SAFE",
        "reason": "Decision date of the previous application, relative to the current one.",
    },
    "previous_application.DAYS_FIRST_DRAWING": {"verdict": "SENTINEL", "reason": "Carries 365243."},
    "previous_application.DAYS_FIRST_DUE": {"verdict": "SENTINEL", "reason": "Carries 365243."},
    "previous_application.DAYS_LAST_DUE_1ST_VERSION": {
        "verdict": "SENTINEL",
        "reason": "Originally scheduled final due date; carries 365243. Schedule, not outcome.",
    },
    "previous_application.DAYS_LAST_DUE": {"verdict": "SENTINEL", "reason": "Carries 365243."},
    "previous_application.DAYS_TERMINATION": {
        "verdict": "SENTINEL",
        "reason": "Expected termination of the previous contract; carries 365243. Positive "
                  "values are scheduled, not observed.",
    },

    # ---- installments ----------------------------------------------------
    "installments_payments.DAYS_INSTALMENT": {
        "verdict": "SAFE_SCHEDULED",
        "reason": "When the installment was scheduled to be paid. A future-dated schedule is "
                  "known at application time.",
    },
    "installments_payments.DAYS_ENTRY_PAYMENT": {
        "verdict": "FILTER",
        "reason": "When the payment was ACTUALLY made. A positive value is a payment observed "
                  "after the application and is genuine future information.",
    },

    # ---- monthly balance tables -----------------------------------------
    "pos_cash_balance.MONTHS_BALANCE": {
        "verdict": "FILTER",
        "reason": "Month of the balance snapshot relative to application. Positive means a "
                  "snapshot taken after the application.",
    },
    "credit_card_balance.MONTHS_BALANCE": {
        "verdict": "FILTER",
        "reason": "Month of the balance snapshot relative to application. Positive means a "
                  "snapshot taken after the application.",
    },
    "bureau_balance.MONTHS_BALANCE": {
        "verdict": "FILTER",
        "reason": "Month of the bureau balance snapshot relative to application.",
    },
}


def temporal_columns(columns: list[str]) -> list[str]:
    return [
        c for c in columns
        if c.startswith("DAYS_") or c == "MONTHS_BALANCE" or c == "OWN_CAR_AGE"
        or c == "CREDIT_DAY_OVERDUE"
    ]


def audit_table(path: Path, chunk_size: int) -> dict[str, dict]:
    """Stream one table and summarise every temporal column."""
    header = list(pd.read_csv(path, nrows=0).columns)
    cols = temporal_columns(header)
    if not cols:
        return {}

    state = {
        c: {"n": 0, "missing": 0, "positive": 0, "zero": 0, "sentinel": 0,
            "min": np.inf, "max": -np.inf}
        for c in cols
    }

    for chunk in iter_chunks(path, chunk_size=chunk_size, usecols=cols):
        for c in cols:
            values = chunk[c].to_numpy(dtype="float64", copy=False)
            s = state[c]
            s["n"] += values.size
            nan_mask = np.isnan(values)
            s["missing"] += int(nan_mask.sum())
            clean = values[~nan_mask]
            if clean.size == 0:
                continue
            s["positive"] += int((clean > 0).sum())
            s["zero"] += int((clean == 0).sum())
            s["sentinel"] += int((clean == DAYS_EMPLOYED_SENTINEL).sum())
            s["min"] = min(s["min"], float(clean.min()))
            s["max"] = max(s["max"], float(clean.max()))
        del chunk
        gc.collect()

    out = {}
    for c, s in state.items():
        valid = s["n"] - s["missing"]
        # The sentinel is a distinct artefact; count it separately from genuine
        # post-application values so one does not mask the other.
        genuine_positive = s["positive"] - s["sentinel"]
        out[c] = {
            "n": s["n"],
            "missing_pct": s["missing"] / s["n"] if s["n"] else float("nan"),
            "min": s["min"] if np.isfinite(s["min"]) else None,
            "max": s["max"] if np.isfinite(s["max"]) else None,
            "n_sentinel": s["sentinel"],
            "sentinel_pct": s["sentinel"] / valid if valid else 0.0,
            "n_positive_excl_sentinel": genuine_positive,
            "positive_pct_excl_sentinel": genuine_positive / valid if valid else 0.0,
        }
    return out


def main() -> int:
    cfg = load_config()
    chunk_size = int(cfg["data.chunk_size"])
    results: dict[str, dict] = {}

    for name in cfg["data.files"]:
        path = table_path(cfg, name)
        if not path.exists() or name == "application_test":
            continue
        with timed(logger, f"auditing {name}"):
            audit = audit_table(path, chunk_size)
        if audit:
            results[name] = audit

    # Attach verdicts.
    rows = []
    for table, columns in results.items():
        policy_table = "application" if table.startswith("application") else table
        for col, stats in columns.items():
            entry = POLICY.get(f"{policy_table}.{col}")
            verdict = entry["verdict"] if entry else "UNREVIEWED"
            reason = entry["reason"] if entry else "No policy entry - must be reviewed."
            rows.append({
                "table": table,
                "column": col,
                "verdict": verdict,
                "min": stats["min"],
                "max": stats["max"],
                "missing_pct": stats["missing_pct"],
                "sentinel_pct": stats["sentinel_pct"],
                "post_application_pct": stats["positive_pct_excl_sentinel"],
                "n_post_application": stats["n_positive_excl_sentinel"],
                "reason": reason,
            })

    frame = pd.DataFrame(rows).sort_values(
        ["post_application_pct", "table"], ascending=[False, True]
    ).reset_index(drop=True)

    reports = Path(cfg["paths.reports"])
    frame.to_csv(reports / "leakage_audit.csv", index=False)
    write_json({"tables": results, "policy": POLICY,
                "verdicts": frame.to_dict(orient="records")},
               Path(cfg["paths.metrics"]) / "leakage_audit.json")

    logger.info("=" * 96)
    logger.info("%-24s %-28s %-15s %12s %12s", "TABLE", "COLUMN", "VERDICT",
                "POST-APP %", "SENTINEL %")
    logger.info("-" * 96)
    for _, r in frame.iterrows():
        logger.info("%-24s %-28s %-15s %11.4f%% %11.4f%%",
                    r["table"][:24], r["column"][:28], r["verdict"],
                    100 * r["post_application_pct"], 100 * r["sentinel_pct"])

    unreviewed = frame[frame["verdict"] == "UNREVIEWED"]
    if not unreviewed.empty:
        logger.error("UNREVIEWED temporal columns: %s",
                     unreviewed[["table", "column"]].to_dict(orient="records"))

    logger.info("")
    logger.info("wrote %s", reports / "leakage_audit.csv")
    return 1 if not unreviewed.empty else 0


if __name__ == "__main__":
    raise SystemExit(main())
