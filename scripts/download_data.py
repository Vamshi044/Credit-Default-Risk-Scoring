"""Download and unpack the raw Home Credit Default Risk tables.

Acquisition path
----------------
The original 2018 competition is archived. Accounts that never entered it
cannot join now, and its data endpoints return HTTP 403 as a result:

    POST /v1/competitions.CompetitionApiService/DownloadDataFiles  -> 403
    POST /v1/competitions.CompetitionApiService/DownloadDataFile   -> 403

Metadata endpoints still return 200 for the same credentials, which is what
makes verification possible: the official file listing (names and exact byte
counts) is readable even though the bytes themselves are not.

So the default source is a Kaggle-hosted **dataset** re-upload of the raw
tables, selected only after its file listing was cross-checked against that
official listing. ``scripts/verify_dataset.py`` then checks the contents
themselves - schemas, keys, row counts, relational integrity, and that no
feature engineering has been applied. Nothing is trusted on the strength of a
filename.

Set ``data.source: competition`` in the config to use the competition endpoint
instead, for anyone whose account did enter the original competition.

Prerequisites
-------------
A Kaggle API token at ``~/.kaggle/kaggle.json``
(kaggle.com -> Settings -> API -> Create New Token).

Usage
-----
    python scripts/download_data.py
    python scripts/download_data.py --force              # overwrite existing
    python scripts/download_data.py --source competition # original endpoint
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402

logger = get_logger("download_data")

CREDENTIALS_HELP = """
Kaggle credentials were not found.

  1. Go to https://www.kaggle.com/settings
  2. Under 'API', click 'Create New Token'. This downloads kaggle.json.
  3. Move it to:  {target}
  4. Accept the competition rules at:
     https://www.kaggle.com/c/home-credit-default-risk/rules
"""


RULES_HELP = """
Kaggle returned 403 Forbidden.

Your API token authenticated correctly - invalid credentials return 401, not
403. This means the Kaggle account has not accepted the competition rules,
which is a separate step from creating an API token.

  1. Sign in at https://www.kaggle.com
  2. Open https://www.kaggle.com/c/{competition}/rules
  3. Click 'I Understand and Accept' at the bottom of the page
  4. Re-run: python scripts/download_data.py

If you have already accepted the rules, confirm that the kaggle.json you
installed belongs to the same account that accepted them.
"""


def check_credentials() -> Path:
    """Verify a Kaggle token is reachable before importing the client."""
    target = Path.home() / ".kaggle" / "kaggle.json"
    if target.exists():
        return target
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return Path("<environment>")
    raise SystemExit(CREDENTIALS_HELP.format(target=target))


def download_dataset(dataset_ref: str, dest: Path, *, force: bool) -> list[Path]:
    """Download a Kaggle *dataset* (not a competition) and unzip it.

    Datasets are not rules-gated, which is the whole reason this path exists.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    dest.mkdir(parents=True, exist_ok=True)
    expected_present = list(dest.glob("*.csv"))
    if expected_present and not force:
        logger.info("%d CSVs already present in %s; use --force to re-download",
                    len(expected_present), dest)
        return sorted(expected_present)

    with timed(logger, f"downloading dataset {dataset_ref}"):
        # unzip=True streams straight to CSV and removes the archive, which
        # matters on a machine where the compressed and uncompressed copies
        # together would be ~3.2 GB.
        api.dataset_download_files(dataset_ref, path=str(dest), unzip=True, quiet=False)

    # Some re-uploads nest files inside a folder; flatten so downstream code
    # can rely on a single directory regardless of how the uploader packed it.
    for nested in list(dest.rglob("*.csv")):
        if nested.parent != dest:
            target = dest / nested.name
            if target.exists():
                logger.info("duplicate ignored: %s", nested.relative_to(dest))
                nested.unlink()
            else:
                logger.info("flattening %s -> %s", nested.relative_to(dest), nested.name)
                nested.rename(target)

    for leftover in sorted(dest.glob("*/"), reverse=True):
        if leftover.is_dir() and not any(leftover.iterdir()):
            leftover.rmdir()

    return sorted(dest.glob("*.csv"))


def download(competition: str, dest: Path, *, force: bool) -> Path:
    # Imported lazily: the kaggle package reads credentials at import time and
    # raises before our own, more helpful, error message can be shown.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / f"{competition}.zip"

    if archive.exists() and not force:
        logger.info("archive already present, skipping download: %s", archive)
        return archive

    try:
        with timed(logger, f"downloading {competition} (~2.7 GB)"):
            api.competition_download_files(competition, path=str(dest), quiet=False, force=force)
    except Exception as exc:  # noqa: BLE001 - re-raised as a readable message
        # A 403 here almost never means bad credentials (that returns 401). It
        # means the Kaggle account has not accepted this competition's rules,
        # which is a separate click-through from creating an API token and is
        # the single most common setup failure for this dataset.
        if "403" in str(exc):
            raise SystemExit(RULES_HELP.format(competition=competition)) from exc
        raise

    if not archive.exists():
        candidates = list(dest.glob("*.zip"))
        if not candidates:
            raise SystemExit(f"Download reported success but no zip appeared in {dest}")
        archive = candidates[0]
    return archive


def extract(archive: Path, dest: Path, *, force: bool) -> list[Path]:
    """Extract the outer archive, then any nested per-table zips."""
    extracted: list[Path] = []

    with zipfile.ZipFile(archive) as zf:
        members = zf.namelist()
        logger.info("archive contains %d members", len(members))
        for member in members:
            out = dest / Path(member).name
            if out.exists() and not force:
                logger.info("exists, skipping: %s", out.name)
                extracted.append(out)
                continue
            # Streamed in 8 MB blocks rather than zf.extract() so that a
            # 400 MB member never has to be held in memory at once.
            with (
                timed(logger, f"extracting {member}"),
                zf.open(member) as src,
                open(out, "wb") as dst,
            ):
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            extracted.append(out)

    # Kaggle sometimes ships each table as its own nested zip.
    for path in list(extracted):
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                zf.extractall(dest)
            extracted.extend(dest / n for n in zf.namelist())
            path.unlink()

    return [p for p in extracted if p.suffix == ".csv"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download and overwrite")
    parser.add_argument("--source", choices=("dataset", "competition"), default=None,
                        help="override data.source from the config")
    parser.add_argument("--keep-archive", action="store_true",
                        help="keep the .zip after extraction (competition source only)")
    args = parser.parse_args()

    cfg = load_config()
    raw = Path(cfg["paths.raw"])
    source = args.source or cfg.get("data.source", "dataset")

    logger.info("target directory: %s", raw)
    logger.info("acquisition source: %s", source)
    check_credentials()

    if source == "dataset":
        dataset_ref = cfg["data.kaggle_dataset"]
        logger.info("dataset: %s", dataset_ref)
        csvs = download_dataset(dataset_ref, raw, force=args.force)
    else:
        competition = cfg["data.kaggle_competition"]
        archive = download(competition, raw, force=args.force)
        csvs = extract(archive, raw, force=args.force)
        if not args.keep_archive and archive.exists():
            archive.unlink()
            logger.info("removed archive to reclaim disk space")

    logger.info("--- downloaded tables ---")
    total = 0.0
    for path in sorted(csvs):
        size_mb = path.stat().st_size / 1024**2
        total += size_mb
        logger.info("  %-32s %8.1f MB", path.name, size_mb)
    logger.info("  %-32s %8.1f MB", "TOTAL", total)

    expected = set(cfg["data.files"].values())
    missing = expected - {p.name for p in csvs}
    if missing:
        logger.warning("expected but not found: %s", sorted(missing))
        return 1

    logger.info("all expected tables present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
