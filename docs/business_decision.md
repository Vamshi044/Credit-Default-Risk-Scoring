# The business decision — Phase 7 (Model A lineage)

> **This document records Phase 7 and describes Model A, which is NOT the final
> model.**
>
> Results below are measured on the Phase 7 validation split (36,902
> applicants) with the then-current model: LightGBM `lgb_regularised`, the
> **350-feature** no-XR set (which still included `CODE_GENDER`), beta
> calibration. The Phase 8 test split had not been read at the time.
>
> **The final system is Model B** — **349 features, `CODE_GENDER` removed**,
> selected in Phase 10 and evaluated once on the Phase 10 holdout. Its
> authoritative description is `models/final_manifest.json`; its results are in
> [`reports/final_holdout_evaluation.md`](../reports/final_holdout_evaluation.md)
> and [`reports/final_model_selection.md`](../reports/final_model_selection.md).
>
> **What carries forward unchanged:** the economic model, the derivation of the
> break-even probability, and the operating threshold of **0.1850**. Phase 10
> inherited the threshold rather than re-optimising it. The historical Phase 7
> numbers below are preserved as measured and are not restated for Model B.
>
> Assumptions live in `configs/economics.yaml`; full Phase 7 results in
> `reports/metrics/decision_policy.json`.

---

## The problem, stated properly

A lender approving a loan faces two errors with wildly different prices.

Reject a creditworthy applicant and you forgo the margin on that loan. Approve
an applicant who defaults and you lose a large fraction of the principal. At
the configured assumptions the second error is roughly **five times** the size
of the first, and it is not symmetric in any threshold-free metric.

ROC-AUC cannot see this. Two models with identical AUC can differ enormously in
profit, because AUC measures ranking and says nothing about where to cut the
ranking or what each side of the cut is worth. So the deliverable is not a
model, it is a **decision policy**: a calibrated probability plus an explicit
rule for turning it into APPROVE or REJECT.

---

## The cost model

For one application with principal `E`:

| Decision | Truth | Cash outcome |
|---|---|---|
| APPROVE | repays | `+E·m − c_o` |
| APPROVE | defaults | `−E·d·L − c_o` |
| REJECT | either | `−c_r` |

where

- `m` — net interest margin over the life of a repaid loan, as a fraction of principal
- `d` — exposure at default, as a fraction of original principal
- `L` — loss given default, `= 1 − recovery_rate`
- `c_o` — fixed cost to originate and service an approved loan
- `c_r` — cost of underwriting an application that is then declined

### Rejection is not free

Modelling `c_r > 0` matters. Without it the optimiser sees declining as
costless and drifts toward approving nobody under adverse parameter settings.
Underwriting effort is spent whether or not the loan is written.

### These are assumptions, not facts

Home Credit publishes neither its margin, nor its collections recovery rate,
nor its origination cost. The defaults in `configs/config.yaml` are plausible
consumer-lending values:

| Parameter | Default | Basis |
|---|---|---|
| `margin_rate` | 0.12 | plausible net margin over loan life |
| `ead_fraction` | 0.75 | defaults occur after some principal is repaid |
| `recovery_rate` | 0.30 | ⇒ LGD 0.70 |
| `origination_cost` | 1500 MU | fixed per approved loan |
| `rejection_cost` | 200 MU | fixed per declined application |

Amounts are in the dataset's native **monetary units (MU)**. Home Credit does
not disclose the currency and this project does not pretend to know it.

Because the parameters are guessed, `sensitivity_analysis()` re-optimises the
threshold across ranges of each one. The conclusion that gets reported is
either "the operating point is stable across these ranges" or "the operating
point is sensitive to this assumption, and here is how much" — not a single
threshold presented as though it were derived from measured economics.

---

## The break-even probability

Approving beats rejecting exactly when

```
(1−p)(E·m − c_o) − p(E·d·L + c_o)  >  −c_r
```

Solving for `p`:

```
p* = (E·m − c_o + c_r) / (E·m + E·d·L)
```

Worked example at the default parameters, `E = 100,000 MU`:

```
numerator   = 100000·0.12 − 1500 + 200  = 10,700
denominator = 100000·0.12 + 100000·0.75·0.70 = 64,500
p*          = 10700 / 64500 = 0.1659
```

So an applicant with a 16.6% chance of default is exactly break-even at this
loan size. Note how far this is from 0.5. **The naive threshold approves
applicants whose expected value is deeply negative** — that is the single
clearest argument in the project against threshold = 0.5, and it is arithmetic,
not opinion.

### The optimal threshold depends on loan size

`p*` is constant across applicants only when `c_o = c_r = 0`. With non-zero
fixed costs it varies:

- **Small loans** need a *stricter* cutoff. The fixed origination cost is a
  large fraction of a small loan's margin, so less risk can be tolerated.
- **Large loans** can absorb more risk before the fixed costs matter.

This is verified by `test_breakeven_varies_with_exposure` and its companion
`test_breakeven_collapses_to_constant_without_fixed_costs`.

The consequence: **a single global threshold is provably suboptimal on this
dataset**, because `AMT_CREDIT` varies by more than an order of magnitude.

---

## Two policies, compared honestly

| | Global threshold | Per-applicant break-even |
|---|---|---|
| Rule | approve if `p < t` | approve if `p < p*(E)` |
| Expected profit | lower | **provably maximal** |
| Explainability | one number, auditable | cutoff varies per applicant |
| Adverse-action defensibility | straightforward | harder — two applicants with the same probability can get different decisions |

Both are implemented. `compare_policies()` also benchmarks against the two
bounds that keep everyone honest: approve everyone, and reject everyone.
Rejecting everyone is not a profit of zero — it is `−n · c_r`.

The sophisticated option is not automatically the right one. A policy where
identical risk profiles receive different decisions because one applicant asked
for more money is harder to defend to a regulator, and that cost is real even
though it does not appear in the profit column. The report states the measured
profit gap and takes a position rather than assuming the fancier policy wins.

### A finding about optimality

`decide_breakeven` maximises **expected** profit. It does *not* necessarily
maximise **realised** profit on any particular sample.

This surfaced as a failing test. The first version asserted that the break-even
policy beats every global threshold on realised profit; on a 4,000-row
synthetic portfolio a global threshold beat it by 1.8%. That is not a defect —
observed labels are one draw from the distribution, and with heavy-tailed
exposure a handful of large loans dominate the total. The theorem is about
expectations.

The test suite now asserts the theorem where it holds
(`test_breakeven_policy_maximises_expected_profit`) and separately pins the
sampling gap below 5%
(`test_breakeven_optimality_is_expectational_not_per_sample`).

The practical consequence: realised test-set profit is a *noisy* estimate, and
the final report presents it with a statement of its variability rather than as
a precise figure.

---

## Two objectives

**Unconstrained profit maximisation.** Sweep the threshold, take the maximum.

**Maximum approvals subject to a bad-rate ceiling.** Often closer to how a real
risk appetite statement is written: not "maximise profit" but "grow the book as
far as possible without the default rate in the approved portfolio exceeding
X". Configured at `business.max_bad_rate`.

If the ceiling is infeasible — no threshold achieves it — the optimiser logs a
warning naming the tightest achievable bad rate and falls back to profit
maximisation, marking the objective as `max_profit (constraint infeasible)`. It
does not silently return a threshold that violates the constraint.

---

## Reported metrics

Per threshold, from `profit_curve()`:

approval rate · bad rate within the approved book · number approved and
rejected · gross revenue · gross loss · total profit · profit per 1,000
applications · expected loss avoided · revenue forgone on rejected good
applicants · recall of defaults caught · false positive rate

**Bad rate in the approved book** is the number a credit committee asks for
first, and it is not the same as the population default rate — that is the
entire point of underwriting.

**Expected loss avoided** and **revenue forgone** are counterfactuals: what the
rejected defaulters would have cost, and what the rejected good applicants
would have earned. Reporting only the first is the standard way to make a
credit model look better than it is.

---

## Leakage in the threshold

The threshold is fitted on the **validation** split and evaluated once on
**test**. `ThresholdDecision` records `fitted_on` in the artifact so the
provenance of the operating point travels with the model rather than living in
someone's memory.

---

# Measured results

## The chosen operating point

| | |
|---|---|
| Threshold | **0.1850** (approve if calibrated PD < 0.185) |
| Approval rate | 88.31% |
| Bad rate in approved book | 5.37% (against 8.07% population) |
| Realised profit | 44,513,525 MU per 1,000 applications |
| Expected profit | 45,737,496 MU per 1,000 applications |
| Expected loss avoided | 9,333,196 MU per 1,000, vs approve-everyone |

## Policy comparison

| Policy | Approval | Bad rate | Realised / 1,000 |
|---|---:|---:|---:|
| approve everyone | 100.00% | 8.07% | 40,560,165 |
| reject everyone | 0.00% | — | −200,000 |
| threshold 0.5 | 99.55% | 7.85% | 41,092,001 |
| Youden J | 68.94% | 3.31% | 40,764,789 |
| **global economic (0.185)** | 88.31% | 5.37% | **44,513,525** |
| applicant-specific break-even | 87.88% | 5.32% | 44,517,270 |

The economic threshold beats 0.5 by **8.3%**. Youden — the statistically
optimal cutoff — is *worse than 0.5*, because it prices a missed default and a
turned-away good customer equally when the true ratio is about 5:1. It rejects
31% of applicants to avoid losses that were cheaper to absorb.

## The applicant-specific threshold did not pay off

The theory in the derivation above is correct: `p*` does depend on exposure.
The **magnitude** under these assumptions turned out to be negligible.

| | |
|---|---|
| Median `p*` | 0.18215 |
| 5th–95th percentile | 0.17128 – 0.18455 |
| Relative spread | **7.3%** |
| Profit gain over the global threshold | **+3,745 MU per 1,000 (+0.008%)** |
| Bootstrap 95% CI half-width | ±1,058,854 MU per 1,000 |

The gain is roughly **280 times smaller** than the confidence interval.

The reason is arithmetic. Fixed costs are what make `p*` vary, and at the
median loan of 517,500 MU the margin is 62,100 MU while origination plus
rejection costs total 1,700 MU — under 3%. With the fixed costs set to zero,
`p*` collapses to a single constant, which `test_breakeven_and_global_agree_when_thresholds_are_constant`
asserts directly.

**Decision: ship the global threshold.** It is simpler, auditable, and gives
every applicant with the same risk the same answer — which matters for
adverse-action defensibility. The applicant-specific policy would be worth
revisiting if origination costs were far larger relative to loan size; a test
pins the point at which it starts to matter.

## Sensitivity dominates everything

Optimal threshold across the margin × recovery grid:

| | margin 0.06 | 0.09 | 0.12 | 0.15 | 0.20 |
|---|---:|---:|---:|---:|---:|
| **recovery 0.00** | 0.070 | 0.105 | 0.130 | 0.155 | 0.235 |
| **0.15** | 0.085 | 0.115 | 0.155 | 0.185 | 0.245 |
| **0.30** | 0.090 | 0.130 | **0.185** | 0.235 | 0.260 |
| **0.45** | 0.115 | 0.180 | 0.235 | 0.245 | 0.370 |
| **0.60** | 0.155 | 0.235 | 0.260 | 0.370 | 0.405 |

The threshold ranges from **0.070 to 0.405** — a factor of nearly six — with
approval rates from 64% to 98%. Every model decision in Phases 4 to 6 moved
PR-AUC by less than 0.01. **The economics move the operating point far more
than the machine learning does.** That is the central finding of this phase,
and it is why the assumptions live in their own reviewable file.

## Approval achievable under a bad-rate ceiling

| Ceiling | Threshold | Approval | Achieved bad rate | Realised / 1,000 |
|---:|---:|---:|---:|---:|
| 2% | 0.030 | 36.66% | 1.75% | 24,411,780 |
| 3% | 0.065 | 61.88% | 2.91% | 37,856,410 |
| 4% | 0.110 | 76.70% | 3.98% | 43,128,600 |
| 5% | 0.160 | 85.42% | 4.95% | 44,419,980 |
| 6% | 0.235 | 92.37% | 6.00% | 44,327,150 |
| 7% | 0.330 | 96.70% | 6.97% | 42,994,460 |

Profit peaks between the 5% and 6% ceilings, close to the unconstrained
optimum — so under these assumptions a 5–6% risk appetite costs almost nothing
against pure profit maximisation, while a 2% appetite costs 45% of the profit.
