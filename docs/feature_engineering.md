# Feature engineering

The signal in this dataset lives in the joins. `application_train` alone is a
mediocre predictor — EDA measured no single application column correlating
above |r| = 0.18 with the target. What separates a working credit model here is
what you extract from six one-to-many relational tables.

Counts and measured results are in `reports/metrics/feature_build_report.json`,
`reports/feature_dictionary.csv` and `reports/feature_families.csv`.

---

## Architecture

```
bureau_balance (27.3M rows)
      │ streamed, combinable statistics only
      ▼
  SK_ID_BUREAU aggregates
      │ joined onto bureau
      ▼
bureau (1.7M rows) ──► SK_ID_CURR ──► BUREAU_ features
                                        │
previous_application (1.7M) ─────────► PREV_ features
installments_payments (13.6M) ───────► INST_ features
POS_CASH_balance (10.0M) ────────────► POS_  features
credit_card_balance (3.8M) ──────────► CC_   features
                                        │
application_train ──────────────────► APP_ + raw
                                        │
                                        ▼
                             joined, one row per applicant
                                        │
                                        ▼
                          XR_ cross-table ratios, HAS_ flags
```

Each relational aggregate is built, persisted to Parquet, and freed before the
next table is opened. Only one large table is resident at a time — a hard
requirement at ~1.2 GB of free RAM.

---

## The three decisions that matter

### 1. Never route through `previous_application`

The obvious reading of the schema sends installments, POS and credit-card rows
to the applicant via `previous_application.SK_ID_PREV`. That silently discards
data, because those `SK_ID_PREV` values are not all present in that table:

| Table | `SK_ID_PREV` absent from `previous_application` |
|---|---|
| `installments_payments` | 38,847 of 997,752 — **3.89%** |
| `POS_CASH_balance` | 37,422 of 936,325 — **4.00%** |
| `credit_card_balance` | 11,372 of 104,307 — **10.90%** |

All three tables carry `SK_ID_CURR` directly, so the pipeline aggregates on
that and never joins through `previous_application`. The loss is avoided by
construction rather than by remembering to avoid it.

(This is a property of the original release, not of our copy — see
`docs/data_provenance.md` for the evidence.)

### 2. Collapse split payments before computing any ratio

`installments_payments` has 743,407 duplicate rows on
`(SK_ID_PREV, NUM_INSTALMENT_NUMBER)`, covering 1,474,041 rows (10.83%). These
are single scheduled installments settled by multiple payments. A real example:

```
SK_ID_PREV 1000005, installment 9, scheduled 14,713.61
    payment 1:  14,710.82  on day -1445
    payment 2:       2.79  on day -1484
```

Computing `AMT_PAYMENT / AMT_INSTALMENT` row-wise reads the second row as a
99.98% shortfall on an installment that was paid in full. Across duplicated
groups, 87.5% differ in payment amount and 87.7% share an identical scheduled
amount — the signature of split settlement.

So `installment_level_frame()` collapses first:

```
total_scheduled = first(AMT_INSTALMENT)    # identical within the group
total_paid      = sum(AMT_PAYMENT)
days_paid       = max(DAYS_ENTRY_PAYMENT)  # when the debt was cleared
```

and only then derives completion ratio, shortfall, excess and delay. Nine tests
in `tests/test_features.py` pin this, including one asserting that the naive
row-level ratio *would* be wrong — so the failure is loud if anyone simplifies
the collapse away.

**Shortfall and excess are separate non-negative columns**, not one signed
difference. A signed difference lets overpayments cancel underpayments when
summed across an applicant, hiding exactly the behaviour worth measuring.

### 3. Partition by applicant, not by row position

The collapse needs every payment of an installment present together. Chunking
by row position cannot guarantee that, because **the file is not grouped by
`SK_ID_PREV`**: measurement found 13,457,849 runs of equal `SK_ID_PREV` for only
997,752 distinct values, so a loan's rows are scattered throughout the file.

Partitioning by `SK_ID_CURR % n` instead guarantees every row belonging to an
applicant lands in the same partition, whatever the file order. The cost is
`n` passes over the file; the benefit is that correctness does not depend on an
assumption about file ordering that happens to be false here.

Note the contrast with `bureau_balance`, which *is* streamed by row chunk. That
is safe because every statistic taken from it is combinable (counts, sums,
min/max), so chunk boundaries cannot affect the result.

---

## Feature families

### `APP_` — application form

Four ratios validated against the target on the training split before being
committed to, with Cohen's d measured:

| Feature | Cohen's d |
|---|---|
| `APP_CREDIT_TO_GOODS` | **+0.242** |
| `APP_CREDIT_TO_ANNUITY` | −0.126 |
| `APP_ANNUITY_TO_INCOME` | +0.051 |
| `APP_CREDIT_TO_INCOME` | −0.033 |

Plus external-score summaries (mean/min/max/std/count/product over
`EXT_SOURCE_1..3` — the strongest predictors in the data), age and employment
derivations, per-capita income, document and contact counts, and targeted
missingness indicators.

### `BUREAU_` — credit bureau

Record counts, active/closed split, overdue counts and ratios, total credit and
debt, debt-to-credit at both credit and portfolio level, delinquency amounts and
days, history length, recency-windowed versions, and monthly status summaries
carried up from `bureau_balance` (delinquency rate, severe-delinquency rate,
maximum DPD).

`bureau_balance.STATUS` maps `0`–`5` to a numeric DPD bucket; `C` (closed) and
`X` (unknown) become NaN rather than zero, so "closed" is not silently treated
as "never late".

### `PREV_` — prior applications to Home Credit

Approval, refusal and cancellation counts and ratios; requested-versus-granted
ratios; amounts; recency; and categorical shares over contract status, contract
type, yield group, rejection reason and client type.

The refusal rate is the highest-value family here: a prior refusal is the
lender's own earlier risk assessment, which no bureau record contains.

### `INST_` — installment payments

Built on the collapsed installment-level frame: counts, late/early/missed rates,
delay statistics (mean, median, max, std), completion ratios, shortfall and
excess, recency-windowed versions, a lifetime-versus-recent deterioration
ratio, and a delay trend.

### `POS_` — point-of-sale and cash loans

Contract counts, DPD statistics in both tolerant (`SK_DPD`) and strict
(`SK_DPD_DEF`) forms, active/completed rates, contract progress, history length
and a recent 12-month window.

### `CC_` — credit cards

Utilisation (balance over limit, clipped at 2.0), balance statistics, payment
behaviour, cash-advance behaviour (ATM drawing share — priced worse than
purchases and a classic distress signal), delinquency, and utilisation and
balance trends.

Thinnest coverage of any table: only 29.1% of applicants have any credit-card
history.

### `XR_` — cross-table ratios

Quantities that need columns from more than one source, most importantly
`XR_TOTAL_ANNUITY_TO_INCOME`: total debt service across the bureau book *plus*
the loan being applied for, over income — the closest thing here to a true
debt-to-income ratio.

### `HAS_*_HISTORY` — presence flags

Absence of history is information, not just missingness. EDA measured
thin-file applicants (no bureau record) defaulting at **10.13%** against 7.73%
for those with one. Rather than leaving the model to infer this from a block of
NaNs, each relational family contributes an explicit flag.

---

## Conventions

**Recency.** "Recent" means the last two years before the application
(`DAYS >= -730`) for day-indexed tables and the last 12 months
(`MONTHS_BALANCE >= -12`) for the monthly tables. Values are negative and
measured backwards from the application date, so *more recent means closer to
zero*.

**Trends.** Least-squares slope against the time index, and **NaN below 6
observations**. A slope fitted on three points is noise, and emitting it would
give the model a feature that is confident and wrong on short histories.

**Zero denominators.** Every ratio goes through `safe_ratio()`, which maps
division by zero to NaN, never to infinity. Infinities break LightGBM's
histogram binning and silently corrupt the logistic baseline's scaler.

**Missingness indicators.** Created only where absence has a defensible
meaning — the external scores, annuity, goods price, car age, and the six
history-presence flags. Not one per column.

**Naming.** Every feature carries a family prefix, so SHAP output and debugging
sessions are readable without a lookup table.

---

## Deliberate omissions

**No outlier clipping.** Income has a genuine 18,000,090 maximum, 38.8× the
99th percentile. It is left alone: gradient-boosted trees split on rank and are
indifferent, and the logistic baseline applies a quantile transform inside its
own pipeline, fitted on training data only. Clipping in the shared feature
matrix would push a model-specific decision into shared state.

**No aggressive feature selection.** Redundant `_MODE`/`_MEDI` building columns
are dropped (correlated above 0.98 with their `_AVG` counterparts, and 50–70%
missing), but nothing else is removed before a baseline exists. Selection
without a measured baseline is guesswork.

**No target encoding.** Nothing in the matrix is a function of the target.
Categoricals are handled by one-hot shares and LightGBM's native support, both
unsupervised — so the whole matrix can be built once, globally, without
train/test contamination.
