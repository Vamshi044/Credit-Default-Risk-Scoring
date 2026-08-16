"""Probability calibration mappings and the calibrated inference pipeline.

Why calibration is a separate fitted stage
------------------------------------------
The decision engine prices every applicant as ``probability x exposure x LGD``.
That arithmetic is only meaningful if a predicted 0.08 really means an 8%
chance of default. Ranking quality - ROC-AUC, KS, Gini - says nothing about it:
dividing every prediction by ten leaves ranking untouched and makes the
expected-loss calculation wrong by a factor of ten.

So calibration is fitted, and because it is fitted it needs its own data.

The three mappings
------------------
* **Sigmoid (Platt).** Fits ``sigmoid(a * logit(p) + b)`` - two parameters. Very
  hard to overfit, but it can only apply a monotone logistic reshaping, so it
  cannot fix a mis-shaped curve, only shift and stretch it.
* **Isotonic.** Fits an arbitrary non-decreasing step function. Strictly more
  flexible, and correspondingly easy to overfit: with 36,901 calibration rows
  of which ~2,979 are positives, the high-risk tail is thin and isotonic will
  happily fit steps to noise there. That is precisely the region the lending
  threshold sits in, which is why the tail is measured separately.
* **Beta.** Fits ``sigmoid(a*log(p) - b*log(1-p) + c)`` - three parameters.
  Unlike Platt it is not forced to be symmetric about 0.5, which matters at 8%
  prevalence where essentially all the mass sits far below 0.5. Cheap enough to
  include and a genuine middle ground between the other two.

All three are monotone, so **none of them can change the ranking**. ROC-AUC, KS
and Gini are mathematically identical before and after calibration up to
floating-point and tie-handling. That is expected, not a disappointing result.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.utils.logging import get_logger

logger = get_logger(__name__)

EPS = 1e-12


def _clip(p) -> np.ndarray:
    """Keep probabilities strictly inside (0, 1) so logs and logits are finite."""
    return np.clip(np.asarray(p, dtype="float64").ravel(), EPS, 1 - EPS)


def logit(p) -> np.ndarray:
    p = _clip(p)
    return np.log(p / (1 - p))


class Calibrator(Protocol):
    name: str

    def fit(self, p_raw, y) -> Calibrator: ...
    def transform(self, p_raw) -> np.ndarray: ...


class IdentityCalibrator:
    """No-op, so raw probabilities move through the same code path as the rest."""

    name = "raw"

    def fit(self, p_raw, y) -> IdentityCalibrator:  # noqa: ARG002 - interface parity
        return self

    def transform(self, p_raw) -> np.ndarray:
        return _clip(p_raw)


class SigmoidCalibrator:
    """Platt scaling: a two-parameter logistic fit on the logit of the score."""

    name = "sigmoid"

    def __init__(self) -> None:
        self._model: LogisticRegression | None = None

    def fit(self, p_raw, y) -> SigmoidCalibrator:
        X = logit(p_raw).reshape(-1, 1)
        # Effectively unpenalised: with two parameters and tens of thousands of
        # rows, regularisation would only bias the mapping.
        self._model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
        self._model.fit(X, np.asarray(y).ravel())
        return self

    def transform(self, p_raw) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("SigmoidCalibrator is not fitted")
        return self._model.predict_proba(logit(p_raw).reshape(-1, 1))[:, 1]

    @property
    def parameters(self) -> dict[str, float]:
        if self._model is None:
            return {}
        return {"a": float(self._model.coef_[0][0]), "b": float(self._model.intercept_[0])}


class IsotonicCalibrator:
    """Non-decreasing step mapping.

    ``out_of_bounds="clip"`` matters at inference: a raw probability outside the
    range seen during calibration is clamped to the nearest fitted value rather
    than producing NaN.
    """

    name = "isotonic"

    def __init__(self) -> None:
        self._model: IsotonicRegression | None = None

    def fit(self, p_raw, y) -> IsotonicCalibrator:
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._model.fit(_clip(p_raw), np.asarray(y).ravel())
        return self

    def transform(self, p_raw) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("IsotonicCalibrator is not fitted")
        return np.clip(self._model.predict(_clip(p_raw)), 0.0, 1.0)

    @property
    def n_steps(self) -> int:
        """Distinct output levels in the fitted mapping.

        A count approaching the number of calibration rows means the mapping is
        memorising rather than smoothing.
        """
        if self._model is None:
            return 0
        return int(len(np.unique(self._model.y_thresholds_)))


class BetaCalibrator:
    """Beta calibration: ``sigmoid(a*log(p) - b*log(1-p) + c)``.

    Three parameters, and not constrained to be symmetric about 0.5 the way
    Platt is. At 8% prevalence almost every prediction lives below 0.2, so the
    ability to bend that region independently of the upper tail is worth one
    extra parameter.
    """

    name = "beta"

    def __init__(self) -> None:
        self._model: LogisticRegression | None = None

    @staticmethod
    def _design(p_raw) -> np.ndarray:
        p = _clip(p_raw)
        return np.column_stack([np.log(p), -np.log(1 - p)])

    def fit(self, p_raw, y) -> BetaCalibrator:
        self._model = LogisticRegression(C=1e10, solver="lbfgs", max_iter=2000)
        self._model.fit(self._design(p_raw), np.asarray(y).ravel())
        return self

    def transform(self, p_raw) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("BetaCalibrator is not fitted")
        return self._model.predict_proba(self._design(p_raw))[:, 1]

    @property
    def parameters(self) -> dict[str, float]:
        if self._model is None:
            return {}
        return {
            "a": float(self._model.coef_[0][0]),
            "b": float(self._model.coef_[0][1]),
            "c": float(self._model.intercept_[0]),
        }


CALIBRATORS: dict[str, type] = {
    "raw": IdentityCalibrator,
    "sigmoid": SigmoidCalibrator,
    "isotonic": IsotonicCalibrator,
    "beta": BetaCalibrator,
}


def build_calibrator(name: str) -> Calibrator:
    if name not in CALIBRATORS:
        raise ValueError(f"unknown calibrator {name!r}; have {sorted(CALIBRATORS)}")
    return CALIBRATORS[name]()


# ---------------------------------------------------------------------------
# the served pipeline
# ---------------------------------------------------------------------------

class CalibratedModel:
    """features -> model -> raw P(default) -> calibrator -> calibrated P(default).

    One object so that the served probability cannot drift from the evaluated
    one. ``feature_columns`` is carried along and enforced on every call, because
    a silently reordered frame is the classic way a served model starts
    returning confident nonsense.
    """

    def __init__(self, model, calibrator: Calibrator, feature_columns: list[str],
                 metadata: dict | None = None) -> None:
        self.model = model
        self.calibrator = calibrator
        self.feature_columns = list(feature_columns)
        self.metadata = metadata or {}

    def _align(self, X):
        missing = [c for c in self.feature_columns if c not in X.columns]
        if missing:
            raise ValueError(
                f"{len(missing)} required feature(s) absent, first few: {missing[:5]}"
            )
        return X[self.feature_columns]

    def predict_raw(self, X) -> np.ndarray:
        return self.model.predict_proba(self._align(X))[:, 1]

    def predict_proba(self, X) -> np.ndarray:
        """Calibrated probability of default."""
        return self.calibrator.transform(self.predict_raw(X))

    def __repr__(self) -> str:
        return (f"CalibratedModel(calibrator={self.calibrator.name!r}, "
                f"n_features={len(self.feature_columns)})")


# ---------------------------------------------------------------------------
# tail diagnostics
# ---------------------------------------------------------------------------

def tail_calibration(y_true, p, fractions=(0.01, 0.05, 0.10, 0.20)) -> list[dict]:
    """Predicted versus observed default rate in the riskiest slices.

    This is the diagnostic that matters for lending. Aggregate Brier is
    dominated by the ~92% of applicants who are obviously fine; the decision
    boundary lives in the tail, and a mapping can improve the aggregate while
    getting the tail worse.
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(p, dtype="float64").ravel()
    order = np.argsort(-p, kind="mergesort")

    rows = []
    for fraction in fractions:
        n = max(1, int(round(fraction * len(p))))
        idx = order[:n]
        predicted = float(p[idx].mean())
        observed = float(y_true[idx].mean())
        rows.append({
            "fraction": fraction,
            "n": int(n),
            "mean_predicted": predicted,
            "observed_rate": observed,
            "difference": predicted - observed,
            # Ratio is the readable form: 1.20 means the model over-predicts
            # risk in this slice by 20%.
            "predicted_over_observed": predicted / observed if observed > 0 else float("nan"),
            "n_defaults": int(y_true[idx].sum()),
        })
    return rows
