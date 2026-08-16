"""Create and persist the train/valid/calib/test assignment.

Run this before EDA. Everything downstream reads the persisted file, so the
splits are identical across scripts and across runs.

Usage
-----
    python scripts/make_splits.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load import table_path  # noqa: E402
from src.data.split import make_splits, save_splits, split_summary  # noqa: E402
from src.utils.config import ensure_dirs, load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("make_splits")


def main() -> int:
    cfg = load_config()
    ensure_dirs(cfg)
    seed = int(cfg["seed"])
    set_seed(seed)

    target = cfg["data.target"]
    key = cfg["data.primary_key"]

    # Only two columns are needed, so this costs a few MB rather than 150.
    frame = pd.read_csv(
        table_path(cfg, "application_train"),
        usecols=[key, target],
        dtype={key: "int32", target: "int8"},
    )
    logger.info("loaded %s applicants", f"{len(frame):,}")

    splits = make_splits(
        frame[key], frame[target],
        test_size=float(cfg["split.test_size"]),
        calib_size=float(cfg["split.calib_size"]),
        valid_size=float(cfg["split.valid_size"]),
        seed=seed,
        stratify=bool(cfg["split.stratify_on_target"]),
    )

    out = Path(cfg["paths.processed"]) / "splits.parquet"
    save_splits(splits, out)

    summary = split_summary(splits)
    logger.info("\n%s", summary.to_string())

    # Stratification should hold the default rate near-constant everywhere.
    spread = summary["default_rate"].max() - summary["default_rate"].min()
    logger.info("default-rate spread across splits: %.4f percentage points", 100 * spread)
    if spread > 0.005:
        logger.warning("default rate varies by more than 0.5pp across splits")

    write_json({
        "seed": seed,
        "sizes": {
            "test_size": cfg["split.test_size"],
            "calib_size": cfg["split.calib_size"],
            "valid_size": cfg["split.valid_size"],
        },
        "stratified": bool(cfg["split.stratify_on_target"]),
        "summary": summary.reset_index().to_dict(orient="records"),
        "default_rate_spread": float(spread),
        "output": str(out),
    }, Path(cfg["paths.metrics"]) / "splits.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
