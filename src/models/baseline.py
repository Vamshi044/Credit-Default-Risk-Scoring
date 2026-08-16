"""Regularised logistic regression baseline.

Why a linear baseline at all
----------------------------
Credit scorecards have been logistic regressions for forty years, and the
regulatory machinery around lending - adverse-action reasons, model
documentation, challenger models - is built around coefficients you can read.
A gradient-boosted model that beats it must beat it by enough to justify the
loss of that transparency, and you cannot make that argument without measuring
the baseline properly.

It also serves as a leakage tripwire. A linear model on 355 features should
land somewhere near 0.75-0.77 AUC on this dataset. If it suddenly scored 0.90,
the feature matrix would be wrong, not the model brilliant.

Preprocessing, and why it is inside a Pipeline
----------------------------------------------
Every transform is fitted on training data only, enforced structurally by
living inside a ``Pipeline`` rather than by remembering to call ``fit`` on the
right slice. The steps:

* **Median imputation** for numerics, with no missingness indicators. The
  indicators that matter were engineered explicitly in Phase 4
  (``APP_EXT_SOURCE_1_ISNA``, the ``HAS_*_HISTORY`` flags); adding 300 more
  here would triple the width for almost no signal.
* **Quantile transform to a normal output.** Not StandardScaler: income has a
  genuine 18,000,090 maximum, 38.8x the 99th percentile, and standardising
  that leaves essentially every other applicant in a narrow band near zero.
  The quantile transform is rank-based, so the outlier stops dominating without
  being deleted.
* **One-hot encoding** for categoricals, with rare levels grouped and unknown
  levels ignored at inference so an unseen category cannot crash scoring.

Redundant and near-constant columns are removed *before* the pipeline by
:func:`src.models.dataset.linear_feature_columns`, also fitted on train only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Levels rarer than this are folded into an "infrequent" bucket, which keeps
# the design matrix narrow and stops one-off categories getting a coefficient
# fitted on a handful of rows.
MIN_CATEGORY_FREQUENCY = 0.005


def build_logistic_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
    *,
    C: float = 0.05,
    class_weight: str | None = "balanced",
    max_iter: int = 2000,
    seed: int = 42,
    n_quantiles: int = 1000,
) -> Pipeline:
    """Assemble the preprocessing + logistic-regression pipeline."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("quantile", QuantileTransformer(
            output_distribution="normal",
            n_quantiles=n_quantiles,
            subsample=100_000,
            random_state=seed,
        )),
    ])

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=MIN_CATEGORY_FREQUENCY,
            sparse_output=False,
        )),
    ])

    transformers = []
    if numeric_columns:
        transformers.append(("num", numeric, numeric_columns))
    if categorical_columns:
        transformers.append(("cat", categorical, categorical_columns))

    return Pipeline([
        ("preprocess", ColumnTransformer(transformers, remainder="drop", n_jobs=1)),
        # scikit-learn 1.8 deprecated `penalty="l2"` (it is the default, now
        # expressed via l1_ratio) and made `n_jobs` a no-op for lbfgs, so
        # neither is passed.
        ("model", LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=seed,
        )),
    ])


def coefficient_table(pipeline: Pipeline, top_n: int = 30) -> pd.DataFrame:
    """Largest-magnitude coefficients, for the interpretability claim.

    Coefficients are on the quantile-transformed scale, so they are comparable
    to one another but are not "per unit of income" - they are per standard
    deviation of the transformed rank. Stated here because reading them as raw
    units is the usual mistake.
    """
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    names = preprocess.get_feature_names_out()
    coefficients = model.coef_[0]

    table = pd.DataFrame({
        "feature": [n.split("__", 1)[-1] for n in names],
        "coefficient": coefficients,
        "abs_coefficient": np.abs(coefficients),
    })
    return table.sort_values("abs_coefficient", ascending=False).head(top_n).reset_index(drop=True)
