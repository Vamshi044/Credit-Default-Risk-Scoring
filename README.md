# Credit Default Risk Scoring

![Python](https://img.shields.io/badge/python-3.13-blue)
![Tests](https://img.shields.io/badge/tests-272%20passed%20%7C%201%20skipped-brightgreen)
![Lint](https://img.shields.io/badge/lint-ruff-261230)
![License](https://img.shields.io/badge/license-MIT-green)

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

## Contents

| | | |
|---|---|---|
| [1. Overview](#1-overview) | [9. Probability calibration](#9-probability-calibration) | [17. Monitoring](#17-monitoring) |
| [2. Problem statement](#2-problem-statement) | [10. Business threshold optimisation](#10-business-threshold-optimisation) | [18. Docker](#18-docker) |
| [3. Business objective](#3-business-objective) | [11. Fairness audit and mitigation](#11-fairness-audit-and-mitigation) | [19. Testing and CI](#19-testing-and-ci) |
| [4. What this project argues](#4-what-this-project-argues) | [12. Explainability and reason codes](#12-explainability-and-reason-codes) | [20. Repository structure](#20-repository-structure) |
| [5. Dataset](#5-dataset) | [13. Final model](#13-final-model) | [21. Reproducibility](#21-reproducibility) |
| [6. Pipeline and architecture](#6-pipeline-and-architecture) | [14. Final holdout results](#14-final-holdout-results) | [22. Limitations](#22-limitations) |
| [7. Feature engineering](#7-feature-engineering) | [15. Model A vs Model B](#15-model-a-vs-model-b) | [23. Responsible use](#23-responsible-use) |
| [8. Model development](#8-model-development) | [16. API](#16-api) | [Documentation](#documentation) · [License](#license) |

---

## 1. Overview

A consumer lender receives a loan application and must decide **approve or
reject**. This repository builds that decision end to end: it assembles 58.4
million rows across seven relational tables into one applicant-level feature
matrix, trains and calibrates a gradient-boosted classifier, converts calibrated
probabilities into an approve/reject rule using an explicit cost model, audits
the resulting decisions for disparate impact across two protected attributes,
explains individual rejections with SHAP-derived reason codes, and serves the
frozen model behind a FastAPI application with drift monitoring.

Every number in this README was produced by a script in `scripts/` and is stored
as JSON under `reports/metrics/`. Nothing is quoted from a leaderboard or a paper.

**Technology stack** — Python 3.13, pandas, NumPy, SciPy, PyArrow, scikit-learn,
LightGBM, XGBoost, SHAP, FastAPI, Pydantic, Uvicorn, joblib, PyYAML, matplotlib,
seaborn, pytest, Ruff, Docker, GitHub Actions.

---

## 2. Problem statement

Predict whether an applicant will default on a consumer loan, given the
application form plus that applicant's prior credit history — internal
(previous Home Credit loans, instalment schedules, POS and credit-card balances)
and external (credit-bureau records and their monthly status history).

Three properties make this harder than a standard tabular classification task:

- **Class imbalance.** 8.07% of the 307,511 labelled applicants defaulted, so
  accuracy is meaningless and a naïve threshold of 0.5 approves almost everyone.
- **Relational structure.** The label lives on the applicant, but most of the
  signal lives in six one-to-many child tables. Collapsing them to one row per
  applicant is the bulk of the engineering work, and it is where the subtle
  correctness bugs live (see [§7](#7-feature-engineering)).
- **Memory pressure.** The raw data is 2.5 GB across 58.5 million rows; this was
  developed on a machine with 7.7 GB of RAM. Two tables can never be loaded whole.

---

## 3. Business objective

**The objective is not to maximise AUC. It is to maximise expected portfolio
profit under an explicit, stated cost model.**

Approving a good customer earns margin. Approving a defaulter loses
loss-given-default on the exposure at default, net of recovery. Rejecting anyone
costs a small processing amount and forgoes the margin they would have produced.
These four quantities are not symmetric, so the decision threshold is an
*economic* quantity, not a statistical one.

The assumptions live in `configs/economics.yaml` and are changeable without
touching code:

| Parameter | Value | Meaning |
|---|---:|---|
| `margin_rate` | 0.12 | margin earned on a performing loan |
| `ead_fraction` | 0.75 | exposure at default, as a fraction of credit |
| `recovery_rate` | 0.30 | fraction recovered after default |
| `lgd` | 0.70 | loss given default (1 − recovery) |
| `origination_cost` | 1,500 | cost to originate an approved loan |
| `rejection_cost` | 200 | cost to process a rejection |

> **These are project assumptions, not measured facts.** Home Credit publishes
> neither its margin nor its recovery rate. Every profit figure in this
> repository is conditional on the table above, which is why the sensitivity
> analysis in [§10](#10-business-threshold-optimisation) matters more than the
> headline profit number.

---

## 4. What this project argues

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

## 5. Dataset

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk).
The raw data is **not committed to this repository** and is obtained from Kaggle
by `scripts/download_data.py`. Integrity is verified against the shipped data
dictionary (219 documented column definitions) by `scripts/validate_data.py`,
which records the results in `reports/metrics/dataset_verification.json`.

| Table | Rows | Cols | Size | Grain |
|---|---:|---:|---:|---|
| `application_train` | 307,511 | 122 | 158.4 MB | one row per applicant **(labelled)** |
| `application_test` | 48,744 | 121 | 25.3 MB | unlabelled; **never used for supervised work** |
| `bureau` | 1,716,428 | 17 | 162.1 MB | one row per external credit |
| `bureau_balance` | 27,299,925 | 3 | 358.2 MB | monthly status per external credit |
| `previous_application` | 1,670,214 | 37 | 386.2 MB | one row per prior Home Credit application |
| `installments_payments` | 13,605,401 | 8 | 689.6 MB | one row per payment |
| `pos_cash_balance` | 10,001,358 | 8 | 374.5 MB | monthly POS/cash balance |
| `credit_card_balance` | 3,840,312 | 23 | 404.9 MB | monthly credit-card balance |

**58,441,149 rows across the seven labelled/relational tables** (58,489,893
including `application_test`); 2.5 GB on disk.

**Target.** `TARGET = 1` for 8.0729% of the 307,511 labelled applicants.

**History coverage** — the fraction of applicants who have any rows in each
child table. Credit-card history is the sparsest by a wide margin, which is why
the `CC_*` feature family averages 73.6% missing:

| bureau | previous_application | installments | pos_cash | credit_card |
|---:|---:|---:|---:|---:|
| 85.7% | 94.6% | 94.8% | 94.1% | **28.3%** |

---

## 6. Pipeline and architecture

```
Kaggle raw CSVs (2.5 GB, 8 tables, 58.5M rows — never committed)
      │
      ├─ 1  validate ─────────────► reports/validation_report.md
      ├─ 2  EDA ──────────────────► reports/figures/01..09
      ├─ 3  split (train / valid / calib / test, stratified, applicant-disjoint)
      ├─ 4  leakage audit ────────► docs/leakage_audit.md
      │
      ▼
 5  relational feature engineering (one table at a time, streamed)
      │  bureau_balance 27.3M ─► SK_ID_BUREAU ─► bureau ─► applicant
      │  installments  13.6M ─► split-payment collapse ─► applicant
      ▼
 6  355 applicant-level features ──► reports/feature_dictionary.csv
      │      └─ 5 cross-table XR features dropped (ablation: no gain)
      ▼
 7  350 features
      │
      ├─ 8  baseline: logistic regression (328 pruned features)
      ├─ 9  benchmark: 10 LightGBM/XGBoost configs × 3 seeds
      ▼
10  LightGBM (regularised)
      │
      ▼
11  probability calibration on a held-out calib split
      │      raw · sigmoid · isotonic · beta ──► beta selected
      ▼
12  calibrated P(default)
      │
      ▼
13  economic threshold from configs/economics.yaml ──► APPROVE / REJECT
      │
      ├─ 14  freeze manifest (SHA-256) ──► then read the test split, once
      ├─ 15  SHAP ──► adverse-action reason codes
      ├─ 16  fairness audit (gender, age) ──► Model A → Model B
      │
      ▼
17  fresh untouched holdout ──► final evaluation of Model B (349 features)
      │
      └─ 18  FastAPI + Docker + PSI drift monitoring
```

Each numbered stage corresponds to a script in `scripts/` (see
[§21](#21-reproducibility)) and writes a JSON record to `reports/metrics/`.

---

## 7. Feature engineering

`scripts/build_features.py` collapses the six one-to-many tables into **355
applicant-level features** for all 307,511 applicants. The five cross-table
`XR_*` features were then dropped after an ablation showed no gain, leaving the
**350** features that Model A was trained on.

| Family | Features | Mean missing | Source |
|---|---:|---:|---|
| raw application | 92 | 14.8% | `application_train` |
| `PREV_` | 60 | 7.8% | `previous_application` |
| `BUREAU_` | 59 | 25.8% | `bureau` + `bureau_balance` |
| `CC_` | 42 | 73.6% | `credit_card_balance` |
| `INST_` | 39 | 8.6% | `installments_payments` |
| `POS_` | 27 | 9.9% | `pos_cash_balance` |
| `APP_` | 26 | 2.6% | derived application ratios |
| `XR_` (cross-table) | 5 | 7.8% | **dropped after ablation** |
| `HAS_*_HISTORY` | 5 | 0.0% | explicit history-presence flags |

**20.1% of the matrix is missing overall**, and that missingness is
informative — `HAS_*_HISTORY` flags make "no credit-card history" a first-class
signal rather than something imputation quietly erases. No imputation is
performed; LightGBM routes NaN natively.

Memory discipline: `bureau_balance` (27.3M rows) and `installments_payments`
(13.6M rows) are **never loaded whole**. Aggregation streams in chunks
partitioned by applicant.

### Three findings worth reading the code for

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

**Leakage control.** All splitting happens *before* any target-dependent
transformation, and the temporal `DAYS_*` fields were audited individually —
see [docs/leakage_audit.md](docs/leakage_audit.md).

---

## 8. Model development

Trained on `train` (172,205 applicants), evaluated on `valid` (36,902). The
`calib` and `test` splits were **not read** during this stage. Ten
gradient-boosting configurations were benchmarked against a regularised logistic
baseline, all at a fixed development threshold of 0.10 — no threshold selection,
no profit computation, no calibration.

| Model | Features | ROC-AUC | PR-AUC | KS | Train (s) |
|---|---:|---:|---:|---:|---:|
| Logistic regression (baseline) | 328 | 0.77892 | 0.25795 | 0.4312 | 53.6 |
| Logistic regression (balanced) | 328 | 0.77874 | 0.25548 | 0.4300 | 113.8 |
| XGBoost regularised | 355 | **0.79043** | 0.27541 | 0.4475 | 337.5 |
| LightGBM slow | 355 | 0.79016 | 0.27491 | 0.4494 | 63.6 |
| **LightGBM regularised** ← selected | 355 | 0.78931 | 0.27553 | 0.4406 | **44.5** |
| XGBoost slow | 355 | 0.78895 | **0.27590** | 0.4484 | 360.5 |
| LightGBM default | 355 | 0.78795 | 0.27345 | 0.4403 | 31.2 |
| XGBoost default | 355 | 0.78638 | 0.27483 | 0.4412 | 179.9 |

Three observations drove the choice:

- **The baseline is not embarrassed.** Logistic regression reaches ROC-AUC
  0.77892 — within 0.012 of the best boosted model. The gradient boosting is
  worth having, but it is not where the value of this project lies.
- **The boosted models are statistically indistinguishable.** Across seeds 42,
  202 and 1337, LightGBM regularised scores ROC-AUC 0.78985 ± 0.00095. The
  0.0011 spread across the whole GBDT table is within seed noise, so the tie was
  broken on **training cost**: LightGBM regularised is 7.6× faster than the
  best-AUC XGBoost configuration for a difference smaller than the seed standard
  deviation.
- **Class weighting was rejected.** `scale_pos_weight` is not used. It distorts
  the predicted probabilities, and this pipeline needs calibrated probabilities
  downstream to compute expected profit — the imbalance is handled at the
  decision threshold instead, which is where it belongs.

**XR ablation.** The five cross-table `XR_*` features were tested over three
seeds: ROC-AUC 0.78985 *with* them versus 0.79046 *without*. They cost 0.0006
AUC, so they were dropped — 355 → **350 features**.

Selected configuration: `num_leaves=24`, `learning_rate=0.03`,
`min_child_samples=300`, `colsample_bytree=0.5`, `subsample=0.8`,
`reg_lambda=20.0`, `reg_alpha=1.0`, early-stopped at **1,367 trees**.

---

## 9. Probability calibration

Expected profit is computed from probabilities, so those probabilities must mean
what they say. A model whose scores rank well but sit systematically 15% high
will price every loan wrongly, whatever its AUC.

**The calibration mapping is fitted on a dedicated `calib` split (36,901
applicants) that the model never saw, and evaluated on `valid` (36,902).**
Fitting a calibrator on training predictions is the classic way to produce a
calibration curve that looks perfect and is worthless.

| Method | Brier | Log loss | ECE | MCE | Slope |
|---|---:|---:|---:|---:|---:|
| Raw LightGBM | 0.066071 | 0.236942 | 0.006168 | 0.035645 | 0.9477 |
| Sigmoid (Platt) | 0.066036 | 0.236839 | 0.005196 | 0.028515 | 0.9773 |
| Isotonic | 0.066054 | 0.237075 | 0.005110 | **0.011993** | 0.9572 |
| **Beta** ← selected | **0.065986** | **0.236712** | **0.003878** | 0.014148 | 0.9755 |

**Beta calibration wins on Brier, log loss and ECE simultaneously**, with a
calibration slope of 0.9755 against an ideal of 1.0. Isotonic achieves the best
worst-case error (MCE) but is a step function with no functional form, is prone
to overfitting in the sparse high-risk tail, and does not extrapolate — three
liabilities for a model that has to be frozen and served. Beta is a smooth
three-parameter family, so it is the choice that survives contact with
production.

Ranking metrics (ROC-AUC, PR-AUC, KS) are **identical** for raw, sigmoid and
beta, because all three are monotone transformations. Calibration changes what
the numbers mean, not who is ranked ahead of whom.

---

## 10. Business threshold optimisation

Given a calibrated probability of default *p*, approval is profitable when
expected margin exceeds expected loss. Solving for the break-even probability:

```
p* = (E·m − c_o + c_r) / (E·m + E·d·L)
```

where `E` = exposure at default, `m` = margin rate, `d` = LGD, `L` = credit
amount, `c_o` = origination cost, `c_r` = rejection cost. This is applicant-
specific: the break-even point across the validation set has median **0.1822**
and a p05–p95 spread of 0.171–0.185.

Policies compared on the validation split (36,902 applicants), profit in
monetary units per 1,000 applications:

| Policy | Approval | Bad rate approved | Realised profit / 1,000 |
|---|---:|---:|---:|
| Approve everyone | 100.00% | 8.07% | 40,560,165 |
| Threshold 0.5 | 99.54% | 7.85% | 41,092,001 |
| Youden J (statistically optimal) | 68.94% | 3.31% | 40,764,789 |
| Applicant-specific break-even | 87.88% | 5.32% | **44,517,270** |
| **Global economic threshold 0.185** ← frozen | 88.31% | 5.37% | 44,513,525 |

**The Youden-optimal threshold — the textbook answer — beats approving everyone
by 0.5%.** It rejects 31% of applicants to do it. The economic threshold rejects
12% and earns 9.7% more, because it knows that a rejected good customer is not
free.

The applicant-specific policy earns essentially the same as the single global
threshold (a 0.008% difference). **The frozen policy is the global threshold**:
a per-applicant threshold adds operational and explainability complexity for no
measurable return, and that is a finding, not an oversight.

**Sensitivity is the honest headline.** Over a 5 × 5 grid of margin rate
(0.06–0.20) × recovery rate (0.00–0.60), the profit-maximising threshold ranges
from **0.070 to 0.405** — a 5.8× spread. One-way sensitivity puts margin rate as
the dominant driver (0.090–0.260) and origination cost as the weakest
(0.155–0.185). *The economic assumptions move the operating point far more than
any modelling decision in this repository did.*

**Uncertainty.** A 1,000-resample percentile bootstrap on the validation set
gives realised profit per 1,000 of 44,539,396 with a 95% interval of
[43,479,798, 45,597,506], approval rate [87.98%, 88.64%], and approved bad rate
[5.13%, 5.61%].

---

## 11. Fairness audit and mitigation

The Phase 9 audit ran against the **frozen Model A**, on the test split, for
reporting only — no refitting, no modification of Phase 8 results. Two
attributes were examined: `CODE_GENDER` (primary) and age band (secondary),
across demographic parity, equal opportunity, equalised odds, predictive parity
and calibration-by-group.

**Finding 1 — gender.** Model A approved women at 90.75% versus men at a
6.68pp lower rate. SHAP ranked `CODE_GENDER` the **#2 feature in the model**
(2.32% of total attribution), with one-directional attribution, and a
counterfactual gender flip changed the decision for 3.17% of applicants. Using a
protected demographic attribute as a direct model input is broadly
impermissible in consumer lending in many jurisdictions regardless of its
predictive value, so this drove the mitigation work.

**Finding 2 — age.** The approval gap across age bands was **20.66pp**, three
times the gender gap, and it survived everything.

Four candidates were then trained on a Phase 10 development split, and evaluated
on `dev_valid` — with a **fresh, previously untouched holdout reserved** for the
winner:

| Candidate | Features | ROC-AUC | Gender gap | Age gap |
|---|---:|---:|---:|---:|
| A — all features | 350 | 0.79942 | 7.45pp | 23.34pp |
| **B — gender removed** ← selected | **349** | 0.79756 | **5.78pp** | **23.15pp** |
| C — gender + age removed | 347 | 0.79552 | 5.68pp | 27.20pp ⚠ |
| D — gender + age + proxies removed | 344 | 0.79450 | 5.69pp | 28.33pp ⚠ |

**Decision rule, fixed before the comparison was run:** *reduce the gender
disparity without worsening the age disparity; among qualifying candidates take
the largest gender-gap reduction, breaking ties on the smaller accuracy cost.*
Only B qualified.

**Removing the age features made age fairness worse — by 3.9pp for C and 5.0pp
for D.** The model reconstructs age from correlated behavioural history
(employment duration, credit-history length, instalment history) and does so
less accurately than it would from the actual variable, so removing the column
removed the auditability without removing the information. Adding proxy removal
on top of that made it worse still. **This is the central negative result of the
project and it is not fixable by dropping more columns.**

Group-specific thresholds were measured for diagnostic purposes and are
**deliberately not deployed** — they constitute disparate treatment. Demographic
parity and predictive parity cannot both be satisfied when base rates differ
across groups (Kleinberg et al.; Chouldechova), so this is a policy choice that
must be made explicitly by a human, not resolved by a metric.

Full detail: [docs/fairness.md](docs/fairness.md) ·
[reports/fairness_final.md](reports/fairness_final.md)

---

## 12. Explainability and reason codes

SHAP `TreeExplainer` in **raw LightGBM margin (log-odds) space**, on 5,000
applicants sampled uniformly without replacement. Additivity was checked
explicitly against the booster's own raw scores: maximum error **2.6 × 10⁻¹⁴**
against a tolerance of 10⁻³. Labels were not used.

The strongest single driver is `APP_EXT_SOURCE_MEAN` at 7.0% of total
attribution — the external credit scores dominate, which is both a useful sanity
check and a reminder that a large part of this model's skill is borrowed from
whatever produced those scores.

**Adverse-action reason codes** map SHAP attributions to a 58-entry catalogue of
plain-language explanations. The generator is deterministic, cites only features
that *increase* risk for that applicant, and **excludes protected attributes by
construction**. Validation over the audited sample confirmed all six invariants:
features exist, all increase risk, categories match, none protected,
deterministic, reproducible.

> These are a technical demonstration of the mechanism. They are **not** legally
> sufficient adverse-action notices, and SHAP attributions explain the model, not
> the world — they are not causal.

---

## 13. Final model

**`B_no_gender`** — LightGBM → beta calibration → **APPROVE if calibrated
PD < 0.1850**.

| Property | Value |
|---|---|
| Features | **349** (`CODE_GENDER` removed from the 350 Model A used) |
| Estimator | LightGBM, 1,367 trees, no class weighting |
| Calibration | Beta, fitted on `dev_calib` (out-of-sample) |
| Threshold | 0.1850, **inherited from Phase 7 — not re-optimised** |
| Categorical / numeric | 15 / 334 (`models/feature_schema.json`) |
| Manifest hash | `53971e6e…d81c35` (SHA-256) |

**Freeze protocol.** The manifest — feature contract, calibration parameters,
threshold, economics and artifact SHA-256 hashes — was written and hashed
**before the final holdout was read even once**. The threshold was carried over
from the validation-derived Phase 7 policy rather than re-tuned on the holdout,
which is what makes the holdout numbers in [§14](#14-final-holdout-results) an
honest estimate rather than a fitted one.

**Model artifacts are intentionally gitignored and are not stored on GitHub.**
`models/*` is excluded by `.gitignore`, so the `.joblib` estimator, the
calibrator and both manifests exist only locally and are reproduced by running
the pipeline. What *is* committed is everything needed to rebuild and verify
them: source code, configuration, all 100 report and metric files, the test
suite, the API, and the deployment infrastructure.

---

## 14. Final holdout results

Model B evaluated **once** on a fresh Phase 10 holdout of **49,202 applicants
(3,972 defaults, 8.0728%)** that was disjoint from every development partition
and from the already-spent Phase 8 test split. Holdout membership is pinned by a
SHA-256 hash of the sorted applicant IDs, and a test asserts it.

**Discrimination**

| ROC-AUC | PR-AUC | KS | Gini |
|---:|---:|---:|---:|
| 0.78732 | 0.27164 | 0.44621 | 0.57465 |

**Calibration**

| Brier | Log loss | ECE | Slope |
|---:|---:|---:|---:|
| 0.066119 | 0.237434 | 0.004125 | 1.006285 |

A calibration slope of 1.006 on data the model has never seen means the
predicted probabilities can be used directly in the profit calculation without
a correction factor.

**Business outcome** at threshold 0.1850, under the *assumed* economics of
[§3](#3-business-objective):

| | Policy | Approve everyone |
|---|---:|---:|
| Approval rate | 88.52% | 100% |
| Bad rate in the approved book | **5.39%** | 8.07% |
| Realised profit / 1,000 applications | **44,872,581** | 40,942,172 |

**+9.6% profit versus approving everyone**, cutting the book's default rate from
8.07% to 5.39%, with expected loss avoided of 8,999,900 per 1,000 applications.

**Fairness on the same holdout**

| Attribute | Approval-rate gap | Four-fifths ratio |
|---|---:|---:|
| Gender (not a model input) | 5.16pp | — |
| Age band | **20.72pp** | **0.791** |

`CODE_GENDER` is not a feature of this model, and a 5.16pp gender gap persists
anyway. **Removing a protected column does not remove the information.** The age
gap is unchanged from Model A and remains the project's unresolved finding.

---

## 15. Model A vs Model B

Two separate evaluations on two separate holdouts. **They are not comparable** —
different models, different training data, different holdouts. Model A is
retained as an immutable historical record of the Phase 8 system and as the
baseline the fairness mitigation was measured against; it is **not** a rejected
alternative that Model B beat on equal terms.

| | **Model A** — Phase 8 (historical) | **Model B** — Phase 10 (final) |
|---|---|---|
| Status | frozen historical record | **deployed candidate** |
| Features | 350, **includes `CODE_GENDER`** | **349, gender removed** |
| Holdout | Phase 8 test, 61,503 | Phase 10 holdout, 49,202 |
| ROC-AUC | 0.79225 | 0.78732 |
| PR-AUC | 0.29678 | 0.27164 |
| Brier | 0.065180 | 0.066119 |
| Calibration slope | 1.00074 | 1.00629 |
| Approval rate | 88.48% | 88.52% |
| Approved bad rate | 5.26% | **5.39%** |
| Gender approval gap | 6.68pp | **5.16pp** |
| Age approval gap | 20.66pp | **20.72pp** ← unresolved |

The lower AUC of Model B is **not** the price of removing gender in isolation —
the two rows are measured on different populations. The like-for-like comparison
is the candidate table in [§11](#11-fairness-audit-and-mitigation), where
removing gender cost 0.0019 ROC-AUC on a common development split.

---

## 16. API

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
Most of the 349 contract features are aggregates over six relational tables and
cannot be computed from an HTTP body; feature engineering is an upstream batch
process. Missing features are permitted — 20% of the training matrix is missing
and LightGBM routes NaN natively.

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
startup and **refuses to serve** a model whose bytes do not match. Requests are
validated against the frozen feature contract by Pydantic schemas, so a request
carrying an unknown or renamed feature is rejected rather than silently scored.

---

## 17. Monitoring

`POST /monitoring/drift` computes the **Population Stability Index** for the
score distribution and for individual features against a stored baseline
(Phase 10 `dev_valid`, 29,521 applicants, mean score 0.0812), using the
conventional bands: **PSI < 0.10 stable, 0.10–0.25 warning, > 0.25 critical**.

The worked example in `reports/metrics/monitoring_report.json` returns a score
PSI of **0.0050 — stable**.

> **PSI is a distribution-drift indicator, not proof of model degradation.** A
> high PSI with stable performance is common and often benign; a low PSI does
> not certify the model is still accurate, because concept drift is invisible to
> it. Feature-level PSI is additionally unreliable on sparse, heavily-tied
> columns, where it flagged 14 features "critical" purely from binning
> artefacts. Score PSI is the number to watch; feature PSI is a triage hint.

---

## 18. Docker

```bash
docker build -t credit-risk-api:latest .
docker run --rm -p 8000:8000 credit-risk-api:latest
```

Multi-stage build, non-root runtime user, serving dependencies only
(`requirements-api.txt`). Requires the frozen artifacts to exist locally first.
**The image contains no data, no credentials, and no training code.**

---

## 19. Testing and CI

```bash
python -m pytest -q
python -m ruff check src api tests scripts
```

**273 tests — 272 passed, 1 skipped** on the local Python 3.13 environment. The
suite pins the things that were actually got wrong during development: the
split-payment collapse, the composite-key encoder, the break-even algebra, the
calibration slope, the early-stopping metric configuration, the feature contract,
the holdout membership hash, the artifact hashes, and the exclusion of protected
attributes from reason codes.

GitHub Actions (`.github/workflows/ci.yml`) runs on `ubuntu-latest` against a
Python 3.11 / 3.13 matrix: Ruff lint → import validation → API-starts-without-
artifacts check → pytest. **CI never downloads the dataset** — it is 2.5 GB and
gated behind Kaggle competition rules — so tests requiring real data are marked
`requires_data` and skip automatically. Everything else (cost model, metrics,
calibration maths, PSI, API contract) runs on synthetic fixtures and is fully
exercised.

---

## 20. Repository structure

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
reports/          measured metrics, figures, final reports (committed)
models/           frozen artifacts + manifests (GITIGNORED — not on GitHub)
data/             raw, interim, processed (GITIGNORED — not on GitHub)
```

---

## 21. Reproducibility

```bash
pip install -r requirements.txt && pip install -e . --no-deps
```

Dependencies are **pinned exactly**. A model pickled under one scikit-learn or
LightGBM version and unpickled under another is a production incident, so the
pins are deliberate rather than incidental. Serving uses a much smaller set —
see `requirements-api.txt`.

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

Every script writes a `_provenance` block (git commit, timestamp, library
versions, seeds) into its JSON output. Seeds are fixed at 42 throughout, with
202 and 1337 used for the seed-stability study. `scripts/env_report.py` records
the execution environment to `reports/metrics/environment.json`, with local
paths redacted.

**Two caveats on exact reproduction.** LightGBM's histogram construction is
thread-count dependent, so metrics can move in the fifth decimal place on a
machine with a different core count. And the pipeline is chunked because it was
built under a 7.7 GB RAM constraint — a larger machine will produce identical
numbers by a different execution path.

---

## 22. Limitations

- **Economic assumptions are assumptions.** Home Credit publishes neither its
  margin nor its recovery rate. Every profit figure is conditional on
  `configs/economics.yaml`; the sensitivity analysis is the honest headline.
- **The age disparity is unresolved** and was worsened by every mitigation tried.
  Neither Model A nor Model B should be deployed as a lending system without
  further fairness, legal, compliance and model-risk review.
- **Both evaluation holdouts are spent.** Further model changes would need new
  untouched data this dataset no longer has in reserve.
- **Removing a protected column does not remove the information** — a 5.16pp
  gender gap persists after removing `CODE_GENDER`.
- **SHAP is not causal.** Attributions explain the model, not the world.
- **Counterfactual perturbations are not causal either.** Flipping a recorded
  attribute in a feature vector is not the same as changing an applicant's
  circumstances.
- **Single dataset snapshot**, no time dimension, so no out-of-time validation
  and no concept-drift analysis.
- **Feature-level PSI is unreliable on sparse tied columns** and produced 14
  spurious "critical" flags.
- **The reason codes are a demonstration**, not legally sufficient
  adverse-action notices.
- Developed on a 7.7 GB RAM machine, which shaped the streaming architecture.

---

## 23. Responsible use

This repository is a **research and technical demonstration**. It is not a
validated credit underwriting system, it carries **no claim of regulatory
compliance**, and it must not be used to make lending decisions about real
people.

The measured age disparity (20.72pp approval gap, four-fifths ratio 0.791) is
unmitigated. **Neither Model A nor Model B should be deployed as a lending
system without further fairness, legal, compliance and model-risk review**, and
jurisdiction-specific handling of protected attributes. The four-fifths ratio is
reported here as a widely-used descriptive disparity statistic; it is not cited
as a legal standard for lending, and no legal conclusion should be drawn from it.

Group-specific thresholds were measured for diagnostic purposes only and are
deliberately not deployed.

---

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
[final fairness](reports/fairness_final.md) ·
[validation](reports/validation_report.md)

## License

MIT for the code. The Home Credit dataset is **not** redistributed here and
remains subject to the competition's own terms.
