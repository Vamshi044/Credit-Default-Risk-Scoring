"""Phase 2 - data validation.

Streams every table, profiles it, checks keys and ranges, and writes
reproducible reports to ``reports/`` rather than only printing.

The raw directory is treated as read-only. Nothing in this script writes to it.

Usage
-----
    python scripts/validate_data.py
    python scripts/validate_data.py --tables application_train bureau
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load import available_memory_mb, table_path  # noqa: E402
from src.data.validate import (  # noqa: E402
    DAYS_EMPLOYED_SENTINEL,
    cardinality_report,
    duplicate_key_analysis,
    missing_value_report,
    profile_table,
    range_check,
)
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import write_json  # noqa: E402

logger = get_logger("validate_data")

# Key columns per table, used for duplicate analysis. Chosen from the verified
# structure, not guessed: bureau_balance is keyed by SK_ID_BUREAU + month,
# never by applicant.
KEY_COLUMNS = {
    "application_train": ["SK_ID_CURR"],
    "application_test": ["SK_ID_CURR"],
    "bureau": ["SK_ID_BUREAU"],
    "bureau_balance": ["SK_ID_BUREAU", "MONTHS_BALANCE"],
    "previous_application": ["SK_ID_PREV"],
    "installments_payments": ["SK_ID_PREV", "NUM_INSTALMENT_NUMBER"],
    "pos_cash_balance": ["SK_ID_PREV", "MONTHS_BALANCE"],
    "credit_card_balance": ["SK_ID_PREV", "MONTHS_BALANCE"],
}


def load_dictionary(raw: Path) -> pd.DataFrame | None:
    path = raw / "HomeCredit_columns_description.csv"
    if not path.exists():
        return None
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=encoding, index_col=0)
        except (UnicodeDecodeError, ValueError):
            continue
    return None


def describe(dictionary: pd.DataFrame | None, column: str) -> str | None:
    """Look up a column's documented description."""
    if dictionary is None:
        return None
    row_col = next((c for c in dictionary.columns if c.strip().lower() == "row"), None)
    desc_col = next((c for c in dictionary.columns if c.strip().lower() == "description"), None)
    if row_col is None or desc_col is None:
        return None
    hits = dictionary.loc[dictionary[row_col].astype(str).str.strip() == column, desc_col]
    return str(hits.iloc[0]).strip() if len(hits) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", nargs="*", default=None, help="subset of tables to validate")
    args = parser.parse_args()

    cfg = load_config()
    raw = Path(cfg["paths.raw"])
    target = cfg["data.target"]
    chunk_size = int(cfg["data.chunk_size"])

    table_names = args.tables or list(cfg["data.files"])
    table_names = [t for t in table_names if t in cfg["data.files"]]

    dictionary = load_dictionary(raw)
    logger.info("data dictionary: %s",
                f"{len(dictionary)} definitions" if dictionary is not None else "NOT FOUND")

    inventory: dict[str, dict] = {}
    profiles: dict[str, dict] = {}
    duplicates: dict[str, dict] = {}
    ranges: dict[str, list] = {}
    timings: dict[str, float] = {}
    memory_notes: list[dict] = []

    for name in table_names:
        path = table_path(cfg, name)
        if not path.exists():
            logger.warning("skipping %s: file not found", name)
            continue

        before = available_memory_mb()
        start = time.perf_counter()
        with timed(logger, f"profiling {name}"):
            profile = profile_table(path, chunk_size=chunk_size)
        elapsed = time.perf_counter() - start
        after = available_memory_mb()

        profiles[name] = profile
        timings[f"{name}.profile_seconds"] = elapsed
        memory_notes.append({
            "table": name,
            "rows": profile["n_rows"],
            "file_size_mb": round(profile["file_size_mb"], 1),
            "chunks_read": profile["n_chunks_read"],
            "free_mb_before": round(before) if before else None,
            "free_mb_after": round(after) if after else None,
            "seconds": round(elapsed, 1),
        })

        inventory[name] = {
            "file": path.name,
            "size_mb": round(profile["file_size_mb"], 1),
            "rows": profile["n_rows"],
            "columns": profile["n_columns"],
            "chunks_read": profile["n_chunks_read"],
            "numeric_columns": sum(
                1 for s in profile["columns"].values() if s["kind"] == "numeric"
            ),
            "categorical_columns": sum(
                1 for s in profile["columns"].values() if s["kind"] == "categorical"
            ),
        }

        ranges[name] = range_check(profile)

        keys = KEY_COLUMNS.get(name)
        if keys and all(k in profile["columns"] for k in keys):
            with timed(logger, f"duplicate analysis {name} on {keys}"):
                duplicates[name] = duplicate_key_analysis(path, keys, chunk_size=chunk_size)
        logger.info("")

    # -- target distribution --------------------------------------------------
    target_report = {}
    if "application_train" in profiles and target in profiles["application_train"]["columns"]:
        stats = profiles["application_train"]["columns"][target]
        n = stats["count"]
        positives = int(round(stats["mean"] * (n - stats["missing"])))
        target_report = {
            "n": n,
            "n_positive": positives,
            "n_negative": n - stats["missing"] - positives,
            "positive_rate": stats["mean"],
            "missing": stats["missing"],
            "imbalance_ratio": (n - stats["missing"] - positives) / max(positives, 1),
        }
        logger.info("TARGET: %s of %s applicants defaulted (%.4f%%), ratio 1:%.1f",
                    f"{positives:,}", f"{n:,}", 100 * stats["mean"],
                    target_report["imbalance_ratio"])

    # -- write reports --------------------------------------------------------
    metrics_dir = Path(cfg["paths.metrics"])
    reports_dir = Path(cfg["paths.reports"])

    write_json({
        "inventory": inventory,
        "target": target_report,
        "duplicates": duplicates,
        "range_findings": ranges,
        "timings_seconds": timings,
        "memory": memory_notes,
    }, metrics_dir / "validation_summary.json")

    write_json(profiles, metrics_dir / "column_profiles.json")

    # Per-table CSVs are easier to read than nested JSON when investigating.
    tables_dir = reports_dir / "validation"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, profile in profiles.items():
        missing = missing_value_report(profile)
        if dictionary is not None:
            missing["description"] = missing["column"].map(lambda c: describe(dictionary, c))
        missing.to_csv(tables_dir / f"{name}__missing.csv", index=False)

        cards = cardinality_report(profile)
        if not cards.empty:
            cards.to_csv(tables_dir / f"{name}__cardinality.csv", index=False)

    # -- markdown summary -----------------------------------------------------
    lines: list[str] = [
        "# Phase 2 - Data validation report",
        "",
        "Generated by `scripts/validate_data.py`. Every number below was produced by",
        "streaming the raw files; none is hard-coded. Machine-readable versions are in",
        "`reports/metrics/validation_summary.json` and `column_profiles.json`.",
        "",
        "## Dataset inventory",
        "",
        "| Table | Rows | Cols | Numeric | Categorical | Size (MB) | Chunks |",
        "|---|---|---|---|---|---|---|",
    ]
    for info in inventory.values():
        lines.append(
            f"| `{info['file']}` | {info['rows']:,} | {info['columns']} | "
            f"{info['numeric_columns']} | {info['categorical_columns']} | "
            f"{info['size_mb']:,.1f} | {info['chunks_read']} |"
        )

    if target_report:
        lines += [
            "",
            "## Target distribution",
            "",
            f"- Applicants: **{target_report['n']:,}**",
            f"- Defaults (TARGET=1): **{target_report['n_positive']:,}**",
            f"- Non-defaults (TARGET=0): **{target_report['n_negative']:,}**",
            f"- Positive rate: **{target_report['positive_rate']:.4%}**",
            f"- Imbalance ratio: **1:{target_report['imbalance_ratio']:.1f}**",
            f"- Missing target values: **{target_report['missing']}**",
        ]

    lines += ["", "## Duplicate key analysis", "",
              "| Table | Key | Rows | Unique | Duplicate rows | Unique? |",
              "|---|---|---|---|---|---|"]
    for name, dup in duplicates.items():
        lines.append(
            f"| `{name}` | {' + '.join(dup['key'])} | {dup['n_rows']:,} | "
            f"{dup['n_unique']:,} | {dup['n_duplicate_rows']:,} | "
            f"{'yes' if dup['is_unique'] else '**no**'} |"
        )

    lines += ["", "## Missingness - columns above 40% missing", "",
              "| Table | Column | Missing % |", "|---|---|---|"]
    for name, profile in profiles.items():
        miss = missing_value_report(profile, threshold=0.40)
        for _, row in miss.iterrows():
            lines.append(f"| `{name}` | `{row['column']}` | {row['missing_pct']:.1%} |")

    lines += ["", "## Range findings", ""]
    any_findings = False
    for name, findings in ranges.items():
        if not findings:
            continue
        any_findings = True
        lines.append(f"**`{name}`**")
        lines.append("")
        lines.append("| Column | Issue | Severity | Extremum |")
        lines.append("|---|---|---|---|")
        for f in findings:
            extremum = f.get("min", f.get("max"))
            lines.append(f"| `{f['column']}` | {f['issue']} | {f['severity']} | {extremum:,.0f} |")
        lines.append("")
    if not any_findings:
        lines.append("No range violations detected.")

    lines += [
        "",
        "## Notes",
        "",
        f"- `DAYS_EMPLOYED` uses **{DAYS_EMPLOYED_SENTINEL}** as a sentinel for "
        "'not employed'. It is reported, not corrected; handling it is a Phase 4 decision.",
        "- Medians and quantiles are absent from the streaming profile because they cannot be",
        "  combined across chunks. They are computed separately where needed rather than",
        "  approximated silently.",
        "- The raw directory was opened read-only. No file under it was modified.",
    ]

    out_md = reports_dir / "validation_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")

    logger.info("=" * 70)
    logger.info("wrote %s", out_md)
    logger.info("wrote %s", metrics_dir / "validation_summary.json")
    logger.info("wrote %s", metrics_dir / "column_profiles.json")
    logger.info("wrote per-table CSVs -> %s", tables_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
