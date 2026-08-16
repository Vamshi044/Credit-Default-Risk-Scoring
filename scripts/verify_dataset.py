"""Verify that the downloaded files really are the original raw Home Credit data.

Why this script exists
----------------------
The original competition is archived and its data endpoints return 403, so the
raw tables are acquired from a Kaggle-hosted re-upload. A re-upload is
untrusted by default: it could be truncated, re-encoded, silently modified, or
- the failure mode that would quietly destroy this project's value - already
aggregated to applicant level with feature engineering applied.

Nothing is accepted on the strength of a filename. Every claim is checked
against the data itself.

The authority for "what columns should exist" is
``HomeCredit_columns_description.csv``, the data dictionary Home Credit shipped
with the competition. Using it beats hard-coding a schema from memory: if the
dictionary and the CSVs agree, both came from the same release.

Memory
------
The machine has ~7.7 GB RAM with ~1 GB free and the tables total 2.56 GB, so
nothing is loaded whole. Row counts stream a single column, schema checks read
five rows, and key-integrity checks read only the ID columns.

Usage
-----
    python scripts/verify_dataset.py
    python scripts/verify_dataset.py --strict   # exit non-zero on any warning
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load import table_path  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import write_json  # noqa: E402

logger = get_logger("verify_dataset")

# Structural expectations. These describe the *shape* of the original release -
# which table is keyed by what, and which are one-to-many - rather than a
# column list, which comes from the shipped data dictionary instead.
EXPECTED_STRUCTURE = {
    "application_train": {
        "keys": ["SK_ID_CURR"],
        "unique_key": "SK_ID_CURR",
        "one_to_many": False,
        "expected_rows": 307_511,
        "must_have": ["TARGET", "SK_ID_CURR", "AMT_CREDIT", "AMT_INCOME_TOTAL", "DAYS_BIRTH"],
    },
    "application_test": {
        "keys": ["SK_ID_CURR"],
        "unique_key": "SK_ID_CURR",
        "one_to_many": False,
        "expected_rows": 48_744,
        "must_have": ["SK_ID_CURR", "AMT_CREDIT"],
    },
    "bureau": {
        "keys": ["SK_ID_CURR", "SK_ID_BUREAU"],
        "unique_key": "SK_ID_BUREAU",
        "one_to_many": True,
        "expected_rows": 1_716_428,
        "must_have": ["SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "AMT_CREDIT_SUM"],
    },
    "bureau_balance": {
        # Distinctive: keyed by SK_ID_BUREAU, NOT SK_ID_CURR. It reaches the
        # applicant only through bureau.csv. Any copy that has bolted an
        # SK_ID_CURR column on has been modified.
        "keys": ["SK_ID_BUREAU"],
        "unique_key": None,
        "one_to_many": True,
        "expected_rows": 27_299_925,
        "must_have": ["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
    },
    "previous_application": {
        "keys": ["SK_ID_CURR", "SK_ID_PREV"],
        "unique_key": "SK_ID_PREV",
        "one_to_many": True,
        "expected_rows": 1_670_214,
        "must_have": ["SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION"],
    },
    "installments_payments": {
        "keys": ["SK_ID_CURR", "SK_ID_PREV"],
        "unique_key": None,
        "one_to_many": True,
        "expected_rows": 13_605_401,
        "must_have": ["SK_ID_PREV", "SK_ID_CURR", "DAYS_INSTALMENT", "AMT_PAYMENT"],
    },
    "pos_cash_balance": {
        "keys": ["SK_ID_CURR", "SK_ID_PREV"],
        "unique_key": None,
        "one_to_many": True,
        "expected_rows": 10_001_358,
        "must_have": ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "CNT_INSTALMENT"],
    },
    "credit_card_balance": {
        "keys": ["SK_ID_CURR", "SK_ID_PREV"],
        "unique_key": None,
        "one_to_many": True,
        "expected_rows": 3_840_312,
        "must_have": ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE"],
    },
}

# Substrings typical of aggregated/engineered column names.
#
# This heuristic ALONE is unreliable and must never be the sole authority. The
# original schema genuinely contains AMT_REQ_CREDIT_BUREAU_DAY, APARTMENTS_AVG
# and AMT_CREDIT_MAX_OVERDUE, all of which trip naive substring matching. An
# earlier version of this script flagged 20 legitimate columns in
# application_train for exactly that reason.
#
# So the shipped data dictionary is authoritative: a column Home Credit
# documented is original by definition. These markers are applied only to
# columns the dictionary does NOT declare, and as a fallback when the
# dictionary is missing entirely.
ENGINEERED_MARKERS = (
    "_MEAN", "_SUM_SUM", "_STD", "_COUNT_",
    "BUREAU_MEAN", "PREV_", "INSTAL_", "REFUSED_", "APPROVED_",
    "_RATIO", "_TREND", "_RECENCY", "_AGG", "_NUNIQUE",
)

# Row-count tolerance. Exact match is expected; anything else is reported.
ROW_COUNT_TOLERANCE = 0


class Findings:
    """Collects pass/warn/fail results so the whole check runs before exiting."""

    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, name: str, status: str, detail: str, **extra) -> None:
        self.checks.append({"check": name, "status": status, "detail": detail, **extra})
        level = {"PASS": logger.info, "WARN": logger.warning, "FAIL": logger.error}[status]
        level("%-7s %-42s %s", status, name, detail)

    @property
    def failed(self) -> list[dict]:
        return [c for c in self.checks if c["status"] == "FAIL"]

    @property
    def warned(self) -> list[dict]:
        return [c for c in self.checks if c["status"] == "WARN"]


def count_rows(path: Path, chunk_size: int = 2_000_000) -> int:
    """Count data rows by streaming one column. Never materialises the table."""
    first_col = pd.read_csv(path, nrows=0).columns[0]
    total = 0
    for chunk in pd.read_csv(path, usecols=[first_col], chunksize=chunk_size):
        total += len(chunk)
    return total


def read_header(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def load_data_dictionary(raw: Path) -> pd.DataFrame | None:
    """Load the shipped column dictionary, if present."""
    path = raw / "HomeCredit_columns_description.csv"
    if not path.exists():
        return None
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            df = pd.read_csv(path, encoding=encoding, index_col=0)
            return df
        except (UnicodeDecodeError, ValueError):
            continue
    return None


def dictionary_columns_for(dictionary: pd.DataFrame, table_file: str) -> set[str]:
    """Column names the data dictionary declares for one table file.

    The shipped dictionary covers the two application tables with a single
    combined entry, ``application_{train|test}.csv``, so an exact match on the
    filename finds nothing for either of them. That brace form is expanded
    here rather than special-cased at the call site.
    """
    table_col = next((c for c in dictionary.columns if c.strip().lower() == "table"), None)
    row_col = next((c for c in dictionary.columns if c.strip().lower() == "row"), None)
    if table_col is None or row_col is None:
        return set()

    stem = table_file.replace(".csv", "").strip()
    declared_tables = (
        dictionary[table_col].astype(str).str.replace(".csv", "", regex=False).str.strip()
    )

    def matches(declared: str) -> bool:
        if declared == stem:
            return True
        # Expand "application_{train|test}" -> {"application_train", "application_test"}
        if "{" in declared and "}" in declared:
            prefix, rest = declared.split("{", 1)
            options, suffix = rest.split("}", 1)
            return any(f"{prefix}{opt}{suffix}" == stem for opt in options.split("|"))
        return False

    mask = declared_tables.map(matches)
    return set(dictionary.loc[mask, row_col].astype(str).str.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="exit non-zero on warnings too")
    args = parser.parse_args()

    cfg = load_config()
    raw = Path(cfg["paths.raw"])
    f = Findings()

    logger.info("verifying raw data in %s", raw)

    # -- 1. expected filenames ------------------------------------------------
    present, missing = {}, []
    for name in cfg["data.files"]:
        path = table_path(cfg, name)
        if path.exists():
            present[name] = path
        else:
            missing.append(cfg[f"data.files.{name}"])

    if missing:
        f.add("filenames.all_present", "FAIL", f"missing: {sorted(missing)}")
    else:
        f.add("filenames.all_present", "PASS", f"all {len(present)} expected tables found")

    if not present:
        logger.error("no tables found - run scripts/download_data.py first")
        return 2

    for name, path in present.items():
        f.add(f"filesize.{name}", "PASS", f"{path.stat().st_size / 1024**2:.1f} MB")

    # -- 10. provenance / data dictionary ------------------------------------
    dictionary = load_data_dictionary(raw)
    if dictionary is None:
        f.add("provenance.data_dictionary", "WARN",
              "HomeCredit_columns_description.csv absent; schema cross-check unavailable")
    else:
        f.add("provenance.data_dictionary", "PASS",
              f"shipped dictionary loaded, {len(dictionary)} column definitions")

    # -- per-table structural checks -----------------------------------------
    row_counts: dict[str, int] = {}
    headers: dict[str, list[str]] = {}

    for name, path in present.items():
        spec = EXPECTED_STRUCTURE.get(name)
        if spec is None:
            continue

        headers[name] = read_header(path)
        cols = set(headers[name])

        # -- 2 / 5. required columns -----------------------------------------
        absent = [c for c in spec["must_have"] if c not in cols]
        if absent:
            f.add(f"schema.{name}.required_columns", "FAIL", f"missing {absent}")
        else:
            f.add(f"schema.{name}.required_columns", "PASS",
                  f"{len(cols)} columns, all required present")

        # -- 8 / 9. engineered-feature detection, dictionary-driven ----------
        # A column documented by Home Credit is original by definition, so the
        # dictionary decides first and the name heuristic only judges whatever
        # the dictionary does not cover.
        declared = (
            dictionary_columns_for(dictionary, cfg[f"data.files.{name}"])
            if dictionary is not None
            else set()
        )
        id_columns = {"SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU", "TARGET"}

        if declared:
            undeclared = sorted(cols - declared - id_columns)
            suspicious = sorted(
                c for c in undeclared
                if any(marker in c.upper() for marker in ENGINEERED_MARKERS)
            )
            if suspicious:
                f.add(f"raw.{name}.no_engineered_columns", "FAIL",
                      f"{len(suspicious)} undocumented aggregate-style columns: {suspicious[:8]}",
                      suspicious_columns=suspicious)
            elif undeclared:
                f.add(f"raw.{name}.no_engineered_columns", "WARN",
                      f"{len(undeclared)} columns absent from the dictionary "
                      f"but not aggregate-shaped: {undeclared[:8]}")
            else:
                f.add(f"raw.{name}.no_engineered_columns", "PASS",
                      f"all {len(cols)} columns documented in the shipped dictionary")

            f.add(f"dictionary.{name}.coverage", "PASS",
                  f"{len(declared)} columns declared, {len(cols & declared)} matched")
        else:
            # Fallback: no dictionary entry for this table.
            suspicious = sorted(
                c for c in cols
                if any(marker in c.upper() for marker in ENGINEERED_MARKERS)
            )
            status = "FAIL" if suspicious else "WARN"
            detail = (
                f"{len(suspicious)} aggregate-style columns: {suspicious[:8]}"
                if suspicious
                else "no dictionary entry; heuristic found no aggregate-style names"
            )
            f.add(f"raw.{name}.no_engineered_columns", status, detail)

        # -- 4. row counts ----------------------------------------------------
        with timed(logger, f"counting rows in {path.name}"):
            row_counts[name] = count_rows(path)
        expected = spec["expected_rows"]
        delta = row_counts[name] - expected
        if abs(delta) <= ROW_COUNT_TOLERANCE:
            f.add(f"rows.{name}", "PASS", f"{row_counts[name]:,} rows (matches original)")
        else:
            f.add(f"rows.{name}", "FAIL",
                  f"{row_counts[name]:,} rows, original has {expected:,} (delta {delta:+,})")

    # -- 3 / 7. relational structure: one-to-many must survive ---------------
    for name, path in present.items():
        spec = EXPECTED_STRUCTURE.get(name)
        if spec is None or not spec["one_to_many"]:
            continue
        key = "SK_ID_BUREAU" if name == "bureau_balance" else "SK_ID_CURR"
        if key not in headers.get(name, []):
            f.add(f"relational.{name}.one_to_many", "FAIL", f"{key} column absent")
            continue

        ids = pd.read_csv(path, usecols=[key])[key]
        n_rows, n_unique = len(ids), ids.nunique()
        ratio = n_rows / max(n_unique, 1)
        del ids

        if ratio <= 1.0001:
            f.add(f"relational.{name}.one_to_many", "FAIL",
                  f"exactly one row per {key} - this table has been AGGREGATED to "
                  f"applicant level ({n_rows:,} rows, {n_unique:,} unique)")
        else:
            f.add(f"relational.{name}.one_to_many", "PASS",
                  f"{ratio:.1f} rows per {key} ({n_rows:,} rows, {n_unique:,} unique)")

    # -- 2. primary key uniqueness -------------------------------------------
    for name in ("application_train", "application_test", "bureau", "previous_application"):
        if name not in present:
            continue
        spec = EXPECTED_STRUCTURE[name]
        key = spec["unique_key"]
        if key is None or key not in headers.get(name, []):
            continue
        ids = pd.read_csv(present[name], usecols=[key])[key]
        dupes = len(ids) - ids.nunique()
        del ids
        if dupes:
            f.add(f"key.{name}.{key}_unique", "FAIL", f"{dupes:,} duplicate ids")
        else:
            f.add(f"key.{name}.{key}_unique", "PASS", f"{key} is unique")

    # -- 5. target ------------------------------------------------------------
    if "application_train" in present:
        target = cfg["data.target"]
        tgt = pd.read_csv(present["application_train"], usecols=[target])[target]
        rate = float(tgt.mean())
        values = sorted(tgt.dropna().unique().tolist())
        n_missing = int(tgt.isna().sum())
        del tgt
        if values != [0, 1]:
            f.add("target.binary", "FAIL", f"unexpected values {values}")
        elif n_missing:
            f.add("target.binary", "FAIL", f"{n_missing:,} missing target values")
        else:
            f.add("target.binary", "PASS", "TARGET is binary 0/1 with no missing values")
        # The published positive rate for this dataset is ~8.07%.
        if 0.07 <= rate <= 0.09:
            f.add("target.positive_rate", "PASS", f"{rate:.4%} defaults (expected ~8.07%)")
        else:
            f.add("target.positive_rate", "FAIL", f"{rate:.4%} defaults, expected ~8.07%")

    # -- 6. relational key integrity -----------------------------------------
    # Uses sorted numpy arrays and np.setdiff1d rather than Python sets. A set
    # of 1.7M Python ints costs ~100 MB in object overhead alone; an int32
    # array of the same ids costs under 7 MB, which matters when only ~1 GB is
    # free.
    def unique_ids(name: str, col: str) -> np.ndarray:
        values = pd.read_csv(present[name], usecols=[col], dtype={col: "int32"})[col].to_numpy()
        return np.unique(values)

    if {"application_train", "application_test"} <= set(present):
        app_ids = np.union1d(
            unique_ids("application_train", "SK_ID_CURR"),
            unique_ids("application_test", "SK_ID_CURR"),
        )
        f.add("integrity.application_ids", "PASS",
              f"{len(app_ids):,} distinct applicants (train+test)")

        for child in ("bureau", "previous_application", "installments_payments",
                      "pos_cash_balance", "credit_card_balance"):
            if child not in present or "SK_ID_CURR" not in headers.get(child, []):
                continue
            child_ids = unique_ids(child, "SK_ID_CURR")
            orphans = np.setdiff1d(child_ids, app_ids, assume_unique=True)
            coverage = np.intersect1d(child_ids, app_ids, assume_unique=True).size / max(len(app_ids), 1)
            if orphans.size:
                f.add(f"integrity.{child}.fk_application", "FAIL",
                      f"{orphans.size:,} SK_ID_CURR values not in application tables")
            else:
                f.add(f"integrity.{child}.fk_application", "PASS",
                      f"all {len(child_ids):,} ids resolve; covers {coverage:.1%} of applicants")
            del child_ids, orphans

        del app_ids

    if {"bureau", "bureau_balance"} <= set(present):
        bureau_ids = unique_ids("bureau", "SK_ID_BUREAU")
        bb_ids = unique_ids("bureau_balance", "SK_ID_BUREAU")
        orphans = np.setdiff1d(bb_ids, bureau_ids, assume_unique=True)
        no_history = np.setdiff1d(bureau_ids, bb_ids, assume_unique=True)
        # Incomplete coverage in BOTH directions is characteristic of the
        # original release: Home Credit supplied monthly balance history for
        # only a subset of bureau credits. The reverse gap is an order of
        # magnitude larger than the orphan gap, which is the signature of
        # sampling rather than of a truncated file.
        f.add("integrity.bureau_balance.fk_bureau",
              "WARN" if orphans.size else "PASS",
              f"{orphans.size:,} of {len(bb_ids):,} bureau_balance ids "
              f"({orphans.size / max(len(bb_ids), 1):.2%}) absent from bureau; "
              f"conversely {no_history.size:,} of {len(bureau_ids):,} bureau credits "
              f"({no_history.size / max(len(bureau_ids), 1):.2%}) have no balance history",
              orphan_ids=int(orphans.size), bureau_without_history=int(no_history.size))
        del bureau_ids, bb_ids, orphans, no_history

    # SK_ID_PREV orphans across the three previous-contract child tables.
    #
    # These are a property of the original release, not damage to this copy.
    # The evidence is internal and was measured, not assumed:
    #
    #   * the orphan id sets OVERLAP heavily across three independently stored
    #     tables (28,647 shared between installments and POS_CASH), which
    #     mutual corruption cannot plausibly produce;
    #   * every orphan row still belongs to an applicant present in the
    #     application tables - zero unknown applicants;
    #   * all seven row counts equal the published originals exactly, so no
    #     rows were dropped from previous_application to create the gap.
    #
    # So an orphan SK_ID_PREV is expected. What would be genuine corruption is
    # an orphan row belonging to an UNKNOWN APPLICANT, and that is what fails.
    if "previous_application" in present:
        prev_ids = unique_ids("previous_application", "SK_ID_PREV")
        for child in ("installments_payments", "pos_cash_balance", "credit_card_balance"):
            if child not in present or "SK_ID_PREV" not in headers.get(child, []):
                continue
            child_ids = unique_ids(child, "SK_ID_PREV")
            orphans = np.setdiff1d(child_ids, prev_ids, assume_unique=True)
            f.add(f"integrity.{child}.fk_previous",
                  "WARN" if orphans.size else "PASS",
                  f"{orphans.size:,} of {len(child_ids):,} SK_ID_PREV "
                  f"({orphans.size / max(len(child_ids), 1):.2%}) absent from "
                  f"previous_application - expected in the original release",
                  orphan_ids=int(orphans.size))

            # The check that would actually catch a corrupted file.
            if orphans.size and "SK_ID_CURR" in headers.get(child, []):
                pairs = pd.read_csv(
                    present[child], usecols=["SK_ID_PREV", "SK_ID_CURR"],
                    dtype={"SK_ID_PREV": "int32", "SK_ID_CURR": "int32"},
                )
                mask = np.isin(pairs["SK_ID_PREV"].to_numpy(), orphans)
                orphan_applicants = np.unique(pairs.loc[mask, "SK_ID_CURR"].to_numpy())
                del pairs
                app_all = np.union1d(
                    unique_ids("application_train", "SK_ID_CURR"),
                    unique_ids("application_test", "SK_ID_CURR"),
                )
                unknown = np.setdiff1d(orphan_applicants, app_all, assume_unique=True)
                if unknown.size:
                    f.add(f"integrity.{child}.orphans_have_known_applicants", "FAIL",
                          f"{unknown.size:,} orphan rows belong to applicants absent from "
                          f"the application tables - indicates a corrupted copy")
                else:
                    f.add(f"integrity.{child}.orphans_have_known_applicants", "PASS",
                          f"all {len(orphan_applicants):,} applicants owning orphan rows "
                          f"are present in the application tables")
                del orphan_applicants, app_all, unknown
            del child_ids, orphans
        del prev_ids

    # -- report ---------------------------------------------------------------
    report = {
        "source": {
            "kaggle_dataset": cfg.get("data.kaggle_dataset"),
            "acquisition_mode": cfg.get("data.source"),
            "raw_dir": str(raw),
        },
        "row_counts": row_counts,
        "column_counts": {k: len(v) for k, v in headers.items()},
        "checks": f.checks,
        "summary": {
            "total": len(f.checks),
            "passed": len(f.checks) - len(f.failed) - len(f.warned),
            "warnings": len(f.warned),
            "failures": len(f.failed),
        },
    }
    out = Path(cfg["paths.metrics"]) / "dataset_verification.json"
    write_json(report, out)

    logger.info("=" * 70)
    logger.info("VERIFICATION: %d checks, %d passed, %d warnings, %d failures",
                report["summary"]["total"], report["summary"]["passed"],
                report["summary"]["warnings"], report["summary"]["failures"])
    logger.info("report -> %s", out)

    if f.failed:
        logger.error("DATASET REJECTED - do not proceed to feature engineering")
        for c in f.failed:
            logger.error("  %s: %s", c["check"], c["detail"])
        return 1
    if f.warned and args.strict:
        logger.error("warnings present and --strict was requested")
        return 1

    logger.info("DATASET ACCEPTED as raw, original-structure Home Credit data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
