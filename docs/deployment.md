# Deployment

> **Research demonstration.** Deploying this as a lending system requires
> further fairness, legal, compliance and model-risk review — see
> `reports/fairness_final.md`.

## What is served

The **Phase 10 final model**: `B_no_gender`, 349 features, LightGBM →
beta calibration → APPROVE if calibrated PD < 0.1850. Manifest
`53971e6e4ed5a059…`.

## Artifacts the service needs

| File | Purpose |
|---|---|
| `models/final_model.joblib` | the calibrated pipeline |
| `models/final_manifest.json` | contract: features, threshold, economics, hashes |
| `models/feature_schema.json` | categorical dtypes and category ordering |

None are committed to git — they are reproduced by the pipeline.

## Integrity gate

At startup the service hashes `final_model.joblib` and compares it to the
manifest. **A mismatch raises and the service refuses to start.** A scoring
service that silently serves a model other than the one that was evaluated is
worse than one that will not start, so this is deliberately fatal rather than a
warning.

`GET /health` reports `artifact_integrity` as `verified`, `mismatch` or
`unverified`, and the Docker healthcheck requires `"status":"ok"`.

## Why `feature_schema.json` exists

LightGBM consumes pandas `category` columns, and at prediction time it needs the
same categorical columns with the same category *ordering* it saw in training —
category codes are positional. A JSON request has none of that: a string arrives
as an object column and the codes would not line up. LightGBM raises
`train and valid dataset categorical_feature do not match`.

The schema records, for each of the 349 contract features, its kind and — for
the 15 categoricals — the exact ordered category list from the training matrix.
It is **serving metadata derived from training data**, not a model change; the
frozen artifact and its hash are untouched. It carries the manifest hash and the
service refuses a schema built for a different model.

## Request contract

The API scores **engineered feature vectors**. 349 features are aggregates over
six relational tables and cannot be computed from an HTTP body. Feature
engineering is an upstream batch process.

Four features are required (`AMT_CREDIT`, `AMT_INCOME_TOTAL`, `AMT_ANNUITY`,
`NAME_CONTRACT_TYPE`) — the near-never-missing application fields the decision
economics depend on. Everything else is optional: 20% of the training matrix is
missing, the credit-card family is 74% missing because only 28% of applicants
hold a card, and absence is information. Unknown keys are ignored; unseen
categories become NaN rather than raising.

`feature_coverage` in the response reports what share of the contract the caller
supplied, so a degraded prediction is visible rather than silent.

## Verified behaviour

- **API/offline parity**: over 200 holdout applicants, max |difference| between
  the API and the offline pipeline is **4.98e-07** — response rounding only —
  and every decision is identical.
- **Latency**: ~163 ms per request *including* SHAP reason codes, measured
  through `TestClient` on the development machine. Suppressing reason codes
  (`return_reason_codes: false`) removes most of it. This is not a tuned
  benchmark.
- Reason codes are produced for **rejections only**.

## Docker

```bash
docker build -t credit-risk-api:latest .
docker run --rm -p 8000:8000 credit-risk-api:latest
```

Multi-stage, non-root (uid 10001), `requirements-api.txt` only — no xgboost,
matplotlib, seaborn, pytest or Kaggle client. No data, no credentials, no
training code in the image.

**Not verified locally**: Docker was not installed on the development machine,
so the build has only been exercised by the CI workflow. Treat the image as
untested until it has been built and its healthcheck observed.

## Not implemented

Deliberately absent, because a single-model batch-trained scorer does not need
them and each would add reviewer scepticism without improving a prediction:
authentication, rate limiting, a model registry service, orchestration,
autoscaling, request persistence, A/B routing.

Any real deployment would need authentication and audit logging of every
decision at minimum, plus the governance items in `reports/fairness_final.md`.
