# Leakage audit

Every temporal field in the dataset was audited before a single feature was
generated. Produced by `scripts/leakage_audit.py`; machine-readable results in
`reports/metrics/leakage_audit.json` and `reports/leakage_audit.csv`.

---

## The convention

Every `DAYS_*` column and `MONTHS_BALANCE` is measured **relative to the date of
the current application**, with negative meaning "before". A positive value
means the event happened *after* the application was submitted, and a feature
built from it would use information the lender could not have had when
deciding.

Positive is not automatically disqualifying. A *scheduled* end date falling in
the future was agreed before the application and is knowable at decision time;
an *actual* payment recorded after the application is not. The distinction is
semantic, so each column carries an explicit verdict rather than being judged
by its sign alone.

---

## Verdicts

| Table | Column | Verdict | Post-app % | Sentinel % |
|---|---|---|---|---|
| application | `DAYS_BIRTH` | SAFE | 0.0000% | — |
| application | `DAYS_EMPLOYED` | **SENTINEL** | 0.0000% | **18.01%** |
| application | `DAYS_REGISTRATION` | SAFE | 0.0000% | — |
| application | `DAYS_ID_PUBLISH` | SAFE | 0.0000% | — |
| application | `DAYS_LAST_PHONE_CHANGE` | SAFE | 0.0000% | — |
| bureau | `DAYS_CREDIT` | SAFE | 0.0000% | — |
| bureau | `DAYS_ENDDATE_FACT` | SAFE | 0.0000% | — |
| bureau | `DAYS_CREDIT_ENDDATE` | SAFE_SCHEDULED | 37.41% | — |
| bureau | `CREDIT_DAY_OVERDUE` | SAFE | 0.2457% | — |
| bureau | `DAYS_CREDIT_UPDATE` | **FILTER** | **0.00099%** | — |
| previous_application | `DAYS_DECISION` | SAFE | 0.0000% | — |
| previous_application | `DAYS_FIRST_DRAWING` | SENTINEL | 0.0000% | 93.71% |
| previous_application | `DAYS_FIRST_DUE` | SENTINEL | 0.0000% | 4.08% |
| previous_application | `DAYS_LAST_DUE_1ST_VERSION` | SENTINEL | 22.50% | 9.41% |
| previous_application | `DAYS_LAST_DUE` | SENTINEL | 0.0000% | 21.18% |
| previous_application | `DAYS_TERMINATION` | SENTINEL | 0.0000% | 22.66% |
| installments_payments | `DAYS_INSTALMENT` | SAFE_SCHEDULED | 0.0000% | — |
| installments_payments | `DAYS_ENTRY_PAYMENT` | FILTER | **0.0000%** | — |
| pos_cash_balance | `MONTHS_BALANCE` | FILTER | **0.0000%** | — |
| credit_card_balance | `MONTHS_BALANCE` | FILTER | **0.0000%** | — |
| bureau_balance | `MONTHS_BALANCE` | FILTER | **0.0000%** | — |

---

## The headline result

**The dataset was constructed correctly as of the application date.** Every
column that would represent genuine future information — actual payment dates,
monthly balance snapshots, previous-application decisions — has **exactly zero**
post-application values across 56.7M rows.

That is a measured result, not an assumption, and it is worth stating because
it is the assumption most portfolio projects on this dataset make silently.

---

## The one real violation

`bureau.DAYS_CREDIT_UPDATE` records when the credit bureau last refreshed its
information about an existing credit. **17 rows** (0.00099%, affecting 17
distinct applicants) carry a positive value: refreshes that arrived between 10
and 372 days *after* the application.

**Treatment:** those 17 values are set to NaN. The rows are kept.

Dropping the whole bureau record would discard the credit amount, status and
history for those applicants, none of which is post-application. Nulling the
single offending value removes the leak while preserving everything legitimate
about the record. The pipeline logs the count each run, so the fix cannot
silently stop working.

---

## Fields that look like leakage and are not

**`bureau.DAYS_CREDIT_ENDDATE`, 37.41% positive.** The remaining duration of an
existing bureau credit at application time. A credit scheduled to run for
another two years has a positive value by construction. This is a contractual
term agreed *before* the application, not an outcome observed after it, so it
is retained.

**`previous_application.DAYS_LAST_DUE_1ST_VERSION`, 22.50% positive.** The
originally scheduled final due date of a prior loan. Same reasoning: a
schedule, not an observation.

**`bureau.CREDIT_DAY_OVERDUE`, 0.2457% positive.** Not a relative date at all —
it is a duration in days, measured at application time. Positive is the whole
point of the field.

**`OWN_CAR_AGE`, 97.96% "positive".** Flagged only because the audit's column
selector matches on name patterns. It is an age in years, not a relative date.
Kept, and noted here so the audit output is not mistaken for a real finding.

---

## Sentinels

`365243` appears in six columns, standing for "no such event". Left in place it
would drag every mean into the hundreds of thousands, so it is converted to
NaN before any arithmetic. The build logs the count: **1,506,087** sentinel
values were nulled across the five `previous_application` columns.

`DAYS_EMPLOYED` is the important case. EDA established that its sentinel group
is **99.98% pensioners** (30,831 of 30,834 rows), mean age 59.7 against 40.4,
and that this group defaults *less* (5.37% vs 8.66%) — an age effect, not an
employment effect.

**No separate indicator was created for it.** `FLAG_EMP_PHONE` already encodes
the same split, disagreeing on only **9 of 172,205** training rows. A redundant
column would add a feature and no information.

---

## Leakage controls beyond temporal fields

**Splits before EDA.** The train/valid/calib/test assignment is created by
`scripts/make_splits.py` and every exploratory statistic was computed on the
training split alone. Exploratory analysis is model fitting performed by a
human; filtering first makes "the test set was never inspected" literally true.

**No target-derived encoding exists.** Nothing in the feature matrix is a
function of the target. Category handling is one-hot shares and LightGBM's
native categorical support, both unsupervised.

**Aggregation-join leakage avoided structurally.** `installments_payments`,
`POS_CASH_balance` and `credit_card_balance` are aggregated on `SK_ID_CURR`
directly. Routing them through `previous_application` — the obvious schema
reading — would silently discard 3.89%, 4.00% and 10.90% of their rows
respectively, because those `SK_ID_PREV` values are absent from that table in
the original release.

**Split-payment collapse is order-independent.** The installments table is
*not* grouped by `SK_ID_PREV`: measurement found 13,457,849 runs of equal
`SK_ID_PREV` for only 997,752 distinct values, so a loan's rows are scattered
throughout the file. Chunking by row position would split installment groups
across chunk boundaries and corrupt the collapse. The pipeline partitions by
`SK_ID_CURR` instead, which guarantees every payment of every installment of an
applicant arrives together regardless of file order.

**`application_test` is never used for model selection.** It carries no labels
and is built only for drift monitoring.

---

## What this audit does not cover

- **Cell-level tampering** in the source data. Nothing here would detect an
  edited value that preserved row counts and schema.
- **Concept drift.** The dataset is a single snapshot with no calendar dates,
  so there is no way to check whether the relationship between features and
  default changed over the collection period, or to do a time-based split.
- **Unmeasured collection artefacts.** If Home Credit's own extraction included
  information not reflected in these columns, this audit cannot see it.
