# Architecture

This document explains *why* the system is shaped the way it is. For what each
module does, read the module docstrings; they are written to be the primary
reference.

---

## The pipeline

```
Kaggle  ──►  data/raw/*.csv
                  │
                  ▼
          scripts/validate_data.py ──►  reports/metrics/validation.json
                  │
                  ▼
          scripts/build_features.py
             one table at a time
             ├─ bureau + bureau_balance ──┐
             ├─ previous_application ─────┤
             ├─ installments_payments ────┼──►  data/interim/*.parquet
             ├─ POS_CASH_balance ─────────┤       (per-applicant aggregates)
             └─ credit_card_balance ──────┘
                  │
                  ▼
          application features + joins  ──►  data/processed/features.parquet
                  │
                  ▼
          split: train / valid / calib / test
                  │
       ┌──────────┼──────────┐
       ▼          ▼          ▼
   baseline   LightGBM   XGBoost          scripts/train.py
       └──────────┼──────────┘
                  ▼
            calibration (fit on CALIB only)   scripts/calibrate.py
                  ▼
            threshold optimisation (fit on VALID only)
                  ▼                            scripts/optimize_threshold.py
            decision engine artifact  ──►  models/decision_engine.joblib
                  │
       ┌──────────┴──────────┐
       ▼                     ▼
   final test evaluation   FastAPI service
   (test touched ONCE)     + SHAP reason codes
```

---

## Why a four-way split

Most projects use train/valid/test. This one carves out a fourth slice.

The calibrator is a *fitted model*. Fitting it on data the classifier was
trained on gives a reliability curve that looks flat because the classifier's
in-sample predictions are already over-confident in a way the calibrator
memorises. Fitting it on the validation split contaminates the split used for
early stopping and hyperparameters. So calibration gets its own slice.

The threshold is *also* a fitted parameter, and it is fitted on validation.
Choosing the threshold on test and then reporting test profit would report the
profit of a policy selected to look good on exactly that sample. The test split
is touched once, at the very end, by `scripts/evaluate.py`.

| Split | Fits | Used by |
|---|---|---|
| train | model parameters | `train.py` |
| valid | early stopping, hyperparameters, **decision threshold** | `train.py`, `optimize_threshold.py` |
| calib | **calibrator** only | `calibrate.py` |
| test  | nothing | `evaluate.py`, once |

---

## Why the feature pipeline is table-at-a-time

This was developed on a machine with 7.7 GB of RAM and roughly 1.1 GB free.
The raw tables are large relative to that:

| Table | Size on disk |
|---|---|
| `installments_payments.csv` | 690 MB |
| `credit_card_balance.csv` | 405 MB |
| `previous_application.csv` | 386 MB |
| `POS_CASH_balance.csv` | 375 MB |
| `bureau_balance.csv` | 358 MB |
| `bureau.csv` | 162 MB |
| `application_train.csv` | 158 MB |

The naive approach — load all seven, join, aggregate — needs several times the
available memory once pandas materialises int64/float64/object columns.

Three decisions follow:

1. **Dtypes are inferred, not assumed.** `src/data/load.py` samples the head of
   each file and builds a narrow dtype map (int8..int32, float32, category).
   Inference rather than a hard-coded schema means the code survives a
   re-released dataset, which the project brief explicitly required.
2. **One table at a time.** Each relational table is reduced to a compact
   per-applicant aggregate — roughly 300k rows by a few dozen columns — written
   to Parquet, and the source table is freed before the next one is opened.
   Only the small aggregates are joined at the end.
3. **A streaming path exists for tables that still do not fit.**
   `aggregate_in_chunks` combines chunk-level partial aggregates. Counts, sums,
   minima, maxima and sums of squares combine exactly across chunks, so means
   and variances reconstruct exactly. Medians and quantiles do **not** combine
   and are only available on the full-table path — that limitation is stated in
   the function's docstring rather than silently producing wrong numbers.

`float32` gives about seven significant digits. Monetary amounts here stay
below 1e8, so relative error is under 1e-5 — far beneath the noise floor of the
underlying data, and not a source of modelling error.

---

## Configuration

Three layers, lowest precedence first:

1. `configs/config.yaml` — committed defaults, the single source of truth
2. `configs/local.yaml` — machine-specific, gitignored
3. `CREDIT_RISK_SECTION__KEY` environment variables — CI and containers

`local.yaml` exists here for one concrete reason: the repository lives inside a
OneDrive-synced folder, and writing gigabytes of CSV and Parquet there causes
OneDrive to lock files mid-write. Raw and derived data therefore live on a
different drive. A fresh clone with no `local.yaml` works out of the box using
repo-relative paths.

Paths are resolved to absolute at load time, so a script behaves identically
regardless of the directory it is invoked from.

---

## Provenance

Every metrics file carries a `_provenance` block: UTC timestamp, git revision,
Python version, platform, and the versions of eleven tracked packages. A number
found in `reports/` months later can be traced to the code and environment that
produced it.

Serving pins are exact and must match `requirements.txt`. A model pickled under
one scikit-learn or LightGBM version and unpickled under another either fails
to load or, worse, loads and predicts differently.

---

## What is deliberately absent

The brief warned against building a fake enterprise platform, and that warning
is taken seriously here. This project has no orchestrator, no feature store
service, no message queue, no Kubernetes manifests, and no model registry
beyond a versioned artifact on disk.

A single-model batch-trained scorer served behind one endpoint does not need
any of them. Each would add operational surface area and reviewer scepticism
without improving a single prediction. The engineering effort went into the
things that change the answer: leakage control, calibration, and the decision
economics.
