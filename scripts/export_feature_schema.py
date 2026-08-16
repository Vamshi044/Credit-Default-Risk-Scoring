"""Export the serving-side feature schema.

Why this exists
---------------
LightGBM consumes pandas ``category`` columns natively, and at prediction time
it requires the *same* categorical columns with the *same* category ordering it
saw during training. A request arriving as JSON has none of that: a string
becomes an object column, and the category codes would not line up.

The schema below records, for each of the 349 contract features, its dtype and
- for categoricals - the exact ordered category list from the training matrix.
``api/inference.py`` uses it to rebuild a request into the frame the model
expects.

This is **serving metadata derived from the training data**, not a change to
the model. The frozen artifact and its hash are untouched.

Usage
-----
    python scripts/export_feature_schema.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.dataset import as_category  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402
from src.utils.reproducibility import write_json  # noqa: E402

logger = get_logger("export_feature_schema")


def main() -> int:
    cfg = load_config()
    models_dir = Path(cfg["paths.models"])
    manifest = json.loads((models_dir / "final_manifest.json").read_text(encoding="utf-8"))
    columns = manifest["features"]["columns"]

    frame = pd.read_parquet(Path(cfg["paths.processed"]) / "features_train.parquet",
                            columns=columns)
    typed = as_category(frame, columns)
    del frame

    schema = {}
    n_categorical = 0
    for column in columns:
        series = typed[column]
        if isinstance(series.dtype, pd.CategoricalDtype):
            n_categorical += 1
            schema[column] = {
                "kind": "categorical",
                # Order matters: LightGBM maps categories to codes positionally.
                "categories": [str(c) for c in series.cat.categories],
            }
        else:
            schema[column] = {"kind": "numeric", "dtype": str(series.dtype)}

    payload = {
        "manifest_hash": manifest["manifest_hash"],
        "n_features": len(columns),
        "n_categorical": n_categorical,
        "n_numeric": len(columns) - n_categorical,
        "source": "features_train.parquet, restricted to the frozen contract",
        "note": ("Serving metadata only. Derived from training data; the model "
                 "artifact and its hash are unchanged."),
        "features": schema,
    }
    out = models_dir / "feature_schema.json"
    write_json(payload, out, with_provenance=False)

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    logger.info("wrote %s: %d features (%d categorical, %d numeric), sha256 %s",
                out.name, len(columns), n_categorical, len(columns) - n_categorical,
                digest[:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
