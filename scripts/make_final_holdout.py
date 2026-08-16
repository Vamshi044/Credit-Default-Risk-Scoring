"""Phase 10 step 1 - carve and freeze a NEW final holdout.

Why a new holdout is needed
---------------------------
The original ``test`` split was read once in Phase 8 and is spent. Any model
selected after seeing it - including a fairness-mitigated one - cannot be
evaluated against it without the selection contaminating the estimate.

Where it comes from
-------------------
The 246,008 rows of the original ``train``/``calib``/``valid`` splits. The
Phase 8 ``test`` split is deliberately **excluded**: reusing it is exactly what
this exercise is avoiding.

    original train + calib + valid  (246,008)
            |
            +-- dev_train  (70%)   model fitting
            +-- dev_calib  (15%)   calibration fitting
            +-- dev_valid  (15%)   candidate selection
            |
            +-- final_holdout (20% of the total, carved first)

An honest caveat, recorded in the artifact
------------------------------------------
These rows were previously used to fit and select the Phase 8 system. The new
holdout is therefore **pristine only for models refitted from scratch on the
reduced development set**, which is what Phase 10 does for every candidate -
including a fresh Model A. The refitted Model A is NOT the Phase 8 model and
its holdout numbers are not comparable to Phase 8's test numbers.

A genuinely pristine holdout would require data never touched by any phase,
which this dataset does not have left.

Usage
-----
    python scripts/make_final_holdout.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.split import load_splits  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("make_final_holdout")

# A different seed from the original split (42), so the new partition cannot
# accidentally reproduce the old boundaries.
PHASE10_SEED = 2026
HOLDOUT_FRACTION = 0.20
DEV_CALIB_FRACTION = 0.15
DEV_VALID_FRACTION = 0.15


def main() -> int:
    cfg = load_config()
    set_seed(PHASE10_SEED)
    key, target = cfg["data.primary_key"], cfg["data.target"]
    processed = Path(cfg["paths.processed"])

    splits = load_splits(processed / "splits.parquet")
    out_path = processed / "final_holdout_splits.parquet"
    if out_path.exists():
        logger.warning("%s already exists - refusing to regenerate. "
                       "Delete it deliberately if you really intend to re-carve.", out_path)
        return 1

    # The Phase 8 test split is excluded outright.
    available = splits[splits["split"].isin(["train", "calib", "valid"])].reset_index(drop=True)
    spent = splits[splits["split"] == "test"]
    logger.info("available for re-partition: %s | Phase 8 test excluded: %s",
                f"{len(available):,}", f"{len(spent):,}")

    ids = available[key].to_numpy()
    y = available[target].to_numpy()

    dev_idx, holdout_idx = train_test_split(
        np.arange(len(ids)), test_size=HOLDOUT_FRACTION,
        random_state=PHASE10_SEED, stratify=y, shuffle=True,
    )
    rest_idx, calib_valid_idx = train_test_split(
        dev_idx, test_size=DEV_CALIB_FRACTION + DEV_VALID_FRACTION,
        random_state=PHASE10_SEED, stratify=y[dev_idx], shuffle=True,
    )
    calib_idx, valid_idx = train_test_split(
        calib_valid_idx,
        test_size=DEV_VALID_FRACTION / (DEV_CALIB_FRACTION + DEV_VALID_FRACTION),
        random_state=PHASE10_SEED, stratify=y[calib_valid_idx], shuffle=True,
    )

    assignment = pd.Series(index=np.arange(len(ids)), dtype="object")
    assignment.iloc[rest_idx] = "dev_train"
    assignment.iloc[calib_idx] = "dev_calib"
    assignment.iloc[valid_idx] = "dev_valid"
    assignment.iloc[holdout_idx] = "final_holdout"
    if assignment.isna().any():
        raise RuntimeError("partition left gaps")

    frame = pd.DataFrame({
        key: ids.astype("int32"),
        "phase10_split": assignment.astype("category"),
        target: y.astype("int8"),
    })

    # Disjointness, asserted rather than assumed.
    groups = {name: set(frame.loc[frame["phase10_split"] == name, key])
              for name in ("dev_train", "dev_calib", "dev_valid", "final_holdout")}
    for a in groups:
        for b in groups:
            if a != b and groups[a] & groups[b]:
                raise RuntimeError(f"overlap between {a} and {b}")
    if groups["final_holdout"] & set(spent[key]):
        raise RuntimeError("new holdout overlaps the spent Phase 8 test split")

    frame.to_parquet(out_path, index=False)

    holdout_ids = sorted(groups["final_holdout"])
    # Hash of the membership, so any later change to the holdout is detectable.
    membership_hash = hashlib.sha256(
        ",".join(str(i) for i in holdout_ids).encode()).hexdigest()

    summary = frame.groupby("phase10_split", observed=True)[target].agg(
        n="size", n_defaults="sum", default_rate="mean")
    summary["share"] = summary["n"] / len(frame)
    logger.info("\n%s", summary.to_string())

    spread = float(summary["default_rate"].max() - summary["default_rate"].min())
    logger.info("default-rate spread across partitions: %.5f", spread)

    write_json({
        "seed": PHASE10_SEED,
        "source": "original train + calib + valid splits (Phase 8 test EXCLUDED)",
        "n_source_rows": int(len(available)),
        "n_phase8_test_excluded": int(len(spent)),
        "fractions": {"final_holdout": HOLDOUT_FRACTION,
                      "dev_calib": DEV_CALIB_FRACTION, "dev_valid": DEV_VALID_FRACTION},
        "partition_summary": summary.reset_index().to_dict("records"),
        "default_rate_spread": spread,
        "final_holdout_n": len(holdout_ids),
        "final_holdout_membership_sha256": membership_hash,
        "disjoint_verified": True,
        "overlaps_phase8_test": False,
        "caveat": (
            "These rows were previously used to fit and select the Phase 8 system. "
            "The holdout is pristine only for models refitted from scratch on the "
            "reduced development set, which Phase 10 does for every candidate. "
            "Holdout results are NOT comparable to Phase 8 test results."
        ),
        "output": str(out_path),
    }, Path(cfg["paths.metrics"]) / "final_holdout_definition.json")

    logger.info("=" * 70)
    logger.info("FINAL HOLDOUT FROZEN: %s applicants", f"{len(holdout_ids):,}")
    logger.info("membership sha256: %s", membership_hash)
    logger.info("written to %s", out_path)
    logger.info("NOT read by any modelling step until the final model is frozen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
