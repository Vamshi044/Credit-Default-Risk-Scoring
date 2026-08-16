# Data provenance

How the raw data was obtained, why it came from where it did, what was checked
before it was trusted, and what remains uncertain.

---

## Why not the competition endpoint

The Home Credit Default Risk competition ran in 2018 and is archived. An
account that never entered it cannot enter now, and the API reflects that:

```
competitions.CompetitionApiService/DownloadDataFiles  ->  HTTP 403 Forbidden
competitions.CompetitionApiService/DownloadDataFile   ->  HTTP 403 Forbidden
competitions.CompetitionApiService/ListDataFiles      ->  HTTP 200 OK
competitions.CompetitionApiService/GetLeaderboard     ->  HTTP 200 OK
competitions.CompetitionApiService/ListCompetitions   ->  HTTP 200 OK
```

Diagnosis, from the competition object returned by the API:

```
_user_has_entered = False
_category         = 'Featured'
_deadline         = 2018-08-29
```

Credentials are not the problem — invalid credentials return 401, and the same
token succeeds on every non-data endpoint. There is also no programmatic
workaround: all 220 public methods on `KaggleApi` and all 38 endpoints on
`CompetitionApiClient` were enumerated, and none relates to joining a
competition or accepting rules. That is deliberate on Kaggle's part.

**A useful consequence:** the official *file listing* — names and exact byte
counts — stays readable even though the bytes do not. That listing became the
reference for verifying a substitute source.

---

## Candidate selection

Five Kaggle-hosted datasets containing at least one required raw table were
found across five search queries over 68 distinct datasets.

Two were excluded on sight as pre-engineered, which would have destroyed the
point of the project — the value here is in performing the relational feature
engineering, not in consuming someone else's:

- `willkoehrsen/home-credit-default-risk-feature-tools` (3.63 GB)
- `willkoehrsen/home-credit-manual-engineered-features` (1.30 GB)

Of the remainder:

| Dataset | Required tables | Structure | License | Votes |
|---|---|---|---|---|
| `rakeshnereduapalli/home-credit-default-risk` | **8/8** | flat, 10 files | Apache 2.0 | 0 |
| `dwiwahyuef/home-credit-indonesia-default-risk` | **8/8** | flat, 10 files | Unknown | 4 |
| `megancrenshaw/home-credit-default-risk` | 8/8 | nested, duplicated files | Unknown | 10 |
| `julianocosta/home-credit` | 7/8 (no `application_test`) | flat | Open Database | 15 |
| `adarshpathak2004/home-credit-default-risk` | 2/8 | flat | Apache 2.0 | 2 |

**Every file in all three 8/8 candidates matches the official competition
listing byte-for-byte at MB resolution.** That is the strongest available
evidence that these are unmodified copies rather than re-exports — a re-export
through pandas would almost certainly change float formatting, quoting, or line
endings and shift the byte count.

**Selected: `rakeshnereduapalli/home-credit-default-risk`** — a flat file
layout with no duplicated or nested copies, all ten files including the data
dictionary and sample submission, and a declared license. Vote count was not
used as a quality signal; content verification was.

---

## Licensing and its limits

The uploader declares Apache 2.0. **A re-uploader cannot grant a license to
data they do not own.** The underlying data belongs to Home Credit Group and
was released under the competition's own rules, which permit academic and
non-commercial use.

The honest position: this repository redistributes none of the data, the
download script fetches it from Kaggle at run time, and the use here is a
personal, non-commercial portfolio project. Anyone using this repository
commercially must obtain the data under terms agreed with Home Credit Group.
The declared Apache 2.0 does not change that and should not be relied upon.

---

## Verification

Filenames prove nothing, so the contents were checked directly by
`scripts/verify_dataset.py`, which writes
`reports/metrics/dataset_verification.json`.

The authority for "which columns should exist" is
`HomeCredit_columns_description.csv` — the data dictionary Home Credit shipped
with the competition, present in this download with **219 column definitions**.
If the dictionary and the CSVs agree, both came from the same release. That is
a far better test than a schema hard-coded from memory.

### A false positive worth recording

The first version of the script flagged 20 columns in `application_train` as
engineered, on a substring heuristic looking for `_AVG`, `_MAX_`, `BUREAU_` and
similar. All 20 were false positives: `AMT_REQ_CREDIT_BUREAU_DAY`,
`APARTMENTS_AVG` and `AMT_CREDIT_MAX_OVERDUE` are genuine original Home Credit
columns whose names happen to look aggregate-shaped.

The check was restructured so the dictionary decides first — a column Home
Credit documented is original by definition — and the name heuristic now judges
only columns the dictionary does not cover. This ordering is the correct one
regardless, and the incident is recorded because a heuristic that fails toward
"reject" is easy to mistake for a genuine data problem.

### Measured row counts

All seven tables match the published original **exactly**, at zero tolerance:

| Table | Rows | Columns |
|---|---|---|
| `application_train` | 307,511 | 122 |
| `application_test` | 48,744 | 121 |
| `bureau` | 1,716,428 | 17 |
| `bureau_balance` | 27,299,925 | 3 |
| `previous_application` | 1,670,214 | 37 |
| `installments_payments` | 13,605,401 | 8 |
| `POS_CASH_balance` | 10,001,358 | 8 |
| `credit_card_balance` | 3,840,312 | 23 |

`TARGET` is binary 0/1 with no missing values and a positive rate of
**8.0729%**. Every column in every table is documented in the shipped
dictionary.

One-to-many structure survives everywhere, which is what proves nothing was
aggregated:

| Table | Rows per key | Distinct keys |
|---|---|---|
| `bureau` | 5.6 per `SK_ID_CURR` | 305,811 |
| `bureau_balance` | 33.4 per `SK_ID_BUREAU` | 817,395 |
| `previous_application` | 4.9 per `SK_ID_CURR` | 338,857 |
| `installments_payments` | 40.1 per `SK_ID_CURR` | 339,587 |
| `POS_CASH_balance` | 29.7 per `SK_ID_CURR` | 337,252 |
| `credit_card_balance` | 37.1 per `SK_ID_CURR` | 103,558 |

All `SK_ID_CURR` foreign keys resolve with **zero orphans** across all five
applicant-linked tables, against 356,255 distinct applicants.

### The orphan foreign keys, investigated rather than excused

Two referential gaps appeared, and both initially looked like grounds to reject
the copy:

- 43,041 `SK_ID_BUREAU` in `bureau_balance` absent from `bureau` (5.27%)
- 38,847 `SK_ID_PREV` in `installments_payments` absent from
  `previous_application` (3.89%)

These are properties of the original release, not damage to this copy. The
evidence is internal and was measured:

1. **The orphan id sets overlap across independently stored tables.** Of
   installments' 38,847 orphans, **28,647 are also orphans in
   `POS_CASH_balance`**, and 10,195 of `credit_card_balance`'s 11,372 orphans
   overlap with installments. Three separate files would have had to be
   corrupted in mutually consistent ways.
2. **Every orphan row still belongs to a known applicant.** 35,227 applicants
   own orphan installment rows and **zero** of them are absent from
   `application_train`/`application_test`.
3. **Row counts are exact.** Rows cannot have been dropped from
   `previous_application` to create the gap while its count remains exactly
   1,670,214.
4. **The bureau gap is far larger in the opposite direction.** 942,074 of
   1,716,428 bureau credits (54.89%) have no balance history at all — an order
   of magnitude bigger than the 5.27% orphan rate. That asymmetry is the
   signature of partial sampling, not truncation.

The verification script was changed to reflect this. An orphan `SK_ID_PREV` is
now a warning with its rate reported. What now *fails* is the condition that
would indicate genuine corruption: **an orphan row belonging to an applicant
who does not exist in the application tables.**

### Consequence for feature engineering

This is not merely bookkeeping. Aggregating `installments_payments` by joining
through `previous_application` would silently discard about 3.9% of installment
records, 4.0% of POS_CASH records and 10.9% of credit-card records.

All three tables carry `SK_ID_CURR` directly, so the pipeline aggregates on
that column and never routes through `previous_application`. The loss is
avoided by construction rather than by remembering to avoid it.

### Reproducing

Run `python scripts/verify_dataset.py`. Results are written to
`reports/metrics/dataset_verification.json` with a full provenance block.

Summary of what is checked, against your ten requirements:

| # | Requirement | How it is checked |
|---|---|---|
| 1 | Expected filenames | all 8 configured tables plus both extras resolve on disk |
| 2 | Primary key `SK_ID_CURR` | present in every applicant-linked table; uniqueness asserted where the original is one-row-per-key |
| 3 | Relational structure | `bureau_balance` keyed by `SK_ID_BUREAU` not `SK_ID_CURR`; `previous_application` by `SK_ID_PREV` |
| 4 | ~307K training applicants | exact row count compared against 307,511, zero tolerance |
| 5 | `TARGET` in `application_train` | binary 0/1, no missing values, positive rate inside 7–9% |
| 6 | Historical relationships | foreign keys resolved with `np.setdiff1d`: children → applications, `bureau_balance` → `bureau`, `installments` → `previous_application` |
| 7 | Not aggregated | rows-per-key ratio must exceed 1.0 for every one-to-many table; a ratio of exactly 1.0 means the table was collapsed to applicant level |
| 8 | No feature engineering | every column cross-checked against the shipped dictionary |
| 9 | Original structure | column counts, key layout and row counts all compared to the original release |
| 10 | License / provenance | this document |

Check 7 is the one that matters most for this project's value, and it is
deliberately structural rather than name-based: a table that has been
aggregated to applicant level has exactly one row per `SK_ID_CURR`, and no
amount of column renaming hides that.

---

## Residual uncertainties

Stated plainly rather than glossed over.

1. **No official checksums exist.** Kaggle publishes no hashes for the
   competition files, so byte-for-byte equality with the original cannot be
   proven. Size equality across all nine files plus full schema, row-count and
   referential-integrity agreement is strong circumstantial evidence, not
   proof.
2. **Sizes were compared at MB resolution**, which is what the API reports. A
   modification that preserved file size to within 0.05 MB would not be caught
   by that check alone — though it would still have to survive the row-count
   and schema checks.
3. **Cell-level tampering is not detectable.** Nothing here would catch an
   edit to individual values that preserved row counts, schema and key
   integrity. There is no defence against that short of an official checksum.
4. **The uploader's declared license is not authoritative**, as discussed
   above.
5. **`application_test` has no labels**, exactly as in the original
   competition. All supervised evaluation in this project therefore uses splits
   carved from `application_train`; `application_test` is used only for drift
   monitoring, where a label is not required.
