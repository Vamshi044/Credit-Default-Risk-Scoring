# Credit Default Risk Scoring

> ## ⚠️ Research and technical demonstration only
>
> This is **not** a validated credit underwriting system and must not be used to
> make lending decisions about real people.
>
> The final fairness audit found a **20.7 percentage-point approval-rate gap
> across age bands** (four-fifths ratio 0.79) that **no mitigation attempted here
> reduced** — removing the age features made it *worse*. Deployment as a lending
> system would require further fairness, legal, compliance and model-risk
> review, and jurisdiction-specific handling of protected attributes.
>
> No claim of regulatory compliance is made. The adverse-action reason codes are
> a technical demonstration, not legally sufficient notices.

An end-to-end credit decision pipeline on the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
dataset: relational feature engineering over six one-to-many tables, gradient
boosting, probability calibration, an explicit economic decision policy, SHAP
explanations, adverse-action reason codes, a two-attribute fairness audit, and a
FastAPI service.

---

## What this project actually argues

**The deliverable is not a model with a high AUC. It is a decision policy.**

Three results carry that argument, and all three are measured rather than
asserted:

1. **The economics move the operating point far more than the ML does.** Across
   plausible margin and recovery assumptions the profit-maximising threshold
   ranges from **0.070 to 0.405** — nearly 6×. Every modelling decision across
   four phases moved PR-AUC by less than 0.01.
2. **A generic classification threshold is actively harmful here.** At 8%
   prevalence, threshold 0.5 approves 99.5% of applicants. The Youden-optimal
   cutoff — statistically "correct" — earns *less* than 0.5, because it prices a
   missed default and a turned-away good customer equally when the real ratio is
   about 5:1.
3. **Fairness mitigation is not free and not monotone.** Removing gender helped.
   Removing age made the age disparity *worse* by 3.9pp. That result is reported,
   not buried.

---

## Headline results

Two separate evaluations on two separate holdouts. **They are not comparable** —
different models, different training data, different holdouts.

| | Model A (Phase 8) | Model B — final (Phase 10) |
|---|---|---|
| Features | 350, includes `CODE_GENDER` | **349, gender removed** |
| Holdout | Phase 8 test, 61,503 | Phase 10 holdout, 49,202 |
| ROC-AUC | 0.79225 | 0.78732 |
| PR-AUC | 0.29678 | 0.27164 |
| Brier | 0.065180 | 0.066119 |
| Calibration slope | 1.00074 | 1.00629 |
| Approval rate | 88.48% | 88.52% |
| Approved bad rate | 5.26% | **5.39%** (vs 8.07% population) |
| Gender approval gap | 6.68pp | **5.16pp** |
| Age approval gap | 20.66pp | **20.72pp** ← unresolved |

**Final model: `B_no_gender`.** LightGBM → beta calibration → APPROVE if
calibrated PD < **0.1850**.

Business outcome on the final holdout, under the documented (assumed) economics:
**+9.6% profit** versus approving everyone, cutting the book's default rate from
8.07% to 5.39%.

---

## Architecture

```
Kaggle raw CSVs (2.5 GB, 7 tables, 56.7M rows — never committed)
      │
      ├─ validate ──────────► reports/validation_report.md
      ├─ split (train/valid/calib/test, stratified)
      ├─ leakage audit ─────► docs/leakage_audit.md
      │
      ▼
relational feature engineering (one table at a time, streamed)
      │  bureau_balance 27.3M ─► SK_ID_BUREAU ─► bureau ─► applicant
      │  installments 13.6M ──► split-payment collapse ─► applicant
      ▼
350 applicant-level features ──► reports/feature_dictionary.csv
      │
      ▼
LightGBM ──► beta calibration ──► calibrated P(default)
      │
      ▼
economic threshold (configs/economics.yaml) ──► APPROVE / REJECT
      │
      ├─ SHAP ──► adverse-action reason codes
      ├─ fairness audit (gender, age)
      └─ FastAPI + Docker + PSI monitoring
```

---

## Three findings worth reading the code for

**Split payments.** `installments_payments` has 743,407 duplicate rows on
`(SK_ID_PREV, NUM_INSTALMENT_NUMBER)` — one scheduled instalment settled by
several payments. A real example: instalment 9 of loan 1000005, scheduled
14,713.61, paid as **14,710.82 + 2.79 on two different days**. Computing
`AMT_PAYMENT / AMT_INSTALMENT` row-wise reads that second row as a 99.98%
shortfall on an instalment that was paid in full. The pipeline collapses to one
row per scheduled instalment first; nine tests pin it.

**File order cannot be trusted.** That collapse needs every payment of an
instalment together, and the file is *not* grouped by `SK_ID_PREV` — 13,457,849
runs for 997,752 distinct values. Chunking by row position would silently
corrupt it. The pipeline partitions by `SK_ID_CURR` instead.

**Never route through `previous_application`.** The obvious schema reading sends
instalments and balances to the applicant via `SK_ID_PREV`. That silently drops
3.9% / 4.0% / 10.9% of rows, because those keys are absent from that table in the
original release. All three tables carry `SK_ID_CURR` directly.

---

## Repository layout

```
configs/          config.yaml, economics.yaml (all assumptions, no code changes needed)
src/
  data/           loading with inferred narrow dtypes, validation, splitting
  features/       six feature modules + streaming aggregation + join safety
  models/         baseline, LightGBM/XGBoost, dataset handling, registry
  calibration/    sigmoid, isotonic, beta + the calibrated pipeline
  business/       cost model, profit curve, threshold optimiser, policies
  evaluation/     classification and calibration metrics, plots
  explainability/ reason codes
  fairness/       group metrics, disparities, bootstrap
  monitoring/     PSI
api/              FastAPI service, Pydantic schemas, inference
scripts/          one script per pipeline stage
tests/            273 tests (272 passed, 1 skipped)
docs/             architecture, leakage, features, calibration, business, fairness
reports/          measured metrics, figures, final reports
models/           frozen artifacts + manifests (gitignored)
```

---

## How to run

```bash
pip install -r requirements.txt && pip install -e . --no-deps
```

The dataset is **not** in this repository. Obtain it from Kaggle (a token at
`~/.kaggle/kaggle.json` is required and is never committed):

```bash
python scripts/download_data.py
```

Then the pipeline, in order:

```bash
python scripts/validate_data.py
python scripts/make_splits.py
python scripts/build_features.py
python scripts/train.py
python scripts/calibrate.py
python scripts/optimize_threshold.py
python scripts/freeze_manifest.py
python scripts/evaluate.py
python scripts/make_final_holdout.py
python scripts/select_final_model.py
python scripts/final_holdout_evaluation.py
python scripts/export_feature_schema.py
python scripts/monitor.py
```

Tests and linting:

```bash
python -m pytest -q
python -m ruff check src api tests scripts
```

---

## API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | score one applicant |
| `POST /predict/batch` | up to 1,000 applicants |
| `GET /health` | liveness + artifact hash verification |
| `GET /model-info` | frozen model card |
| `POST /monitoring/drift` | PSI against the stored baseline |

**The service scores engineered feature vectors, not raw application forms.**
349 of the features are aggregates over six relational tables and cannot be
computed from an HTTP body; feature engineering is an upstream batch process.
Missing features are permitted — 20% of the training matrix is missing and
LightGBM routes NaN natively.

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "applicant_id": 100002,
  "features": {
    "AMT_CREDIT": 406597.5, "AMT_INCOME_TOTAL": 202500.0,
    "AMT_ANNUITY": 24700.5, "NAME_CONTRACT_TYPE": "Cash loans",
    "EXT_SOURCE_2": 0.2629, "EXT_SOURCE_3": 0.1394
  }
}'
```

```json
{
  "probability_of_default": 0.234151,
  "decision": "REJECT",
  "threshold": 0.185,
  "reason_codes": [
    {"rank": 1, "category": "LOAN_SIZE",
     "explanation": "Requested credit amount is large relative to the applicant profile"},
    {"rank": 2, "category": "BORROWING_ABOVE_PURCHASE",
     "explanation": "Requested credit exceeds the value of the goods being financed"},
    {"rank": 3, "category": "WEAK_EXTERNAL_SCORE",
     "explanation": "External credit score below the level typical of approved applicants"}
  ],
  "disclaimer": "RESEARCH AND TECHNICAL DEMONSTRATION ONLY..."
}
```

The service verifies the artifact's SHA-256 against the frozen manifest at
startup and **refuses to serve** a model whose bytes do not match.

## Docker

```bash
docker build -t credit-risk-api:latest .
docker run --rm -p 8000:8000 credit-risk-api:latest
```

Requires the frozen artifacts to exist locally first. The image contains no
data, no credentials, and no training code.

---

## Limitations

- **Economic assumptions are assumptions.** Home Credit publishes neither its
  margin nor its recovery rate. Every profit figure is conditional on
  `configs/economics.yaml`; the sensitivity analysis is the honest headline.
- **The age disparity is unresolved** and was worsened by every mitigation tried.
- **Both evaluation holdouts are spent.** Further model changes would need new
  untouched data this dataset no longer has in reserve.
- **Removing a protected column does not remove the information** — a 5.16pp
  gender gap persists after removing `CODE_GENDER`.
- **SHAP is not causal.** Attributions explain the model, not the world.
- **Single dataset snapshot**, no time dimension, so no out-of-time validation
  and no concept-drift analysis.
- Developed on a 7.7 GB RAM machine, which shaped the streaming architecture.

## Documentation

[architecture](docs/architecture.md) ·
[data provenance](docs/data_provenance.md) ·
[leakage audit](docs/leakage_audit.md) ·
[feature engineering](docs/feature_engineering.md) ·
[business decision](docs/business_decision.md) ·
[explainability](docs/explainability.md) ·
[fairness](docs/fairness.md) ·
[deployment](docs/deployment.md) ·
[monitoring](docs/monitoring.md)

Final reports: [model selection](reports/final_model_selection.md) ·
[holdout evaluation](reports/final_holdout_evaluation.md) ·
[final fairness](reports/fairness_final.md)

## License

MIT for the code. The Home Credit dataset is **not** redistributed here and
remains subject to the competition's own terms.
