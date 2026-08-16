# Monitoring

## PSI

Population Stability Index compares a reference distribution against a new one:

```
PSI = Σ (actual% − expected%) · ln(actual% / expected%)
```

Conventional bank thresholds, adopted and stated rather than derived:
**< 0.10** stable · **0.10–0.25** investigate · **> 0.25** action required.

## PSI is a drift indicator, not proof of degradation

This distinction is the whole point of the metric and is routinely lost.

- A **large PSI with stable performance** is common and often benign: the lender
  opened a branch in a new city, so the income distribution moved, but the
  relationship between income and default did not.
- A **near-zero PSI does not certify the model is fine.** Concept drift — the
  relationship between features and target changing while the marginals stay put
  — is invisible to PSI. A recession changes what a given debt-to-income ratio
  means without changing how many applicants have it.

So PSI is a cheap trigger for a human to look. It is never an automatic
retraining signal on its own.

## Baseline

`scripts/monitor.py` scores the Phase 10 `dev_valid` split — the population the
model was calibrated against — and writes the score distribution to
`reports/metrics/monitoring_baseline.json`. 29,521 applicants, mean PD 0.08119.

`POST /monitoring/drift` compares a new score population against it, or against
a caller-supplied reference.

## Worked example: `application_test`

Scoring the unlabelled Kaggle test file against the baseline:

| | |
|---|---|
| **Score PSI** | **0.00497 — stable** |
| Reference mean PD | 0.08119 |
| Current mean PD | 0.07551 |
| Feature PSI | 331 stable, 4 warning, **14 critical** |

**Score PSI and feature PSI disagree, and the score PSI is the one to trust
here.** The aggregate the business actually experiences — the approval rate at a
fixed threshold — is stable.

### The 14 "critical" features are a binning artefact, not a finding

They are almost all `BUREAU_BB_*` aggregates derived from `bureau_balance`, with
PSI values of 1.4–1.8. Those features are sparse and heavily tied: most
applicants share a small number of repeated values, and many are missing
entirely.

`psi_numeric` bins the reference by quantile. When a column is dominated by ties,
the quantile edges collapse onto each other, the resulting bins are degenerate,
and small population differences produce enormous PSI values. A PSI of 1.78 on a
feature whose score-level effect is invisible is a property of the estimator, not
of the data.

**This is a known limitation of the current implementation**, reported rather
than filtered out. Fixing it properly would mean falling back to uniform or
frequency-aware binning for low-cardinality columns and treating the
missing-value bin separately — worth doing before anyone acts on feature-level
PSI from this pipeline.

## What is not monitored

- **Model performance over time.** The dataset is a single snapshot with no
  calendar dimension, so there is no out-of-time evaluation and no way to observe
  genuine drift.
- **Fairness metrics over time.** The audit is point-in-time. A production system
  should re-run the group metrics on each new scoring population, because
  disparities can widen as the applicant mix changes.
- **Outcome feedback.** Real monitoring needs realised defaults, which arrive
  months later and only for approved applicants — a censoring problem this
  project does not address.
