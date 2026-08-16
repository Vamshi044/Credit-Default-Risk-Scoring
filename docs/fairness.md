# Fairness audit — Phase 9 (Model A)

> **This document audits Model A, which is not the final model.**
>
> It records the Phase 9 gender audit of the frozen Phase 8 system
> (350 features, includes `CODE_GENDER`, manifest `35e5438c…`). It is retained
> as the historical record that motivated the Phase 10 mitigation.
>
> **The final system is Model B** — 349 features, `CODE_GENDER` removed,
> described by `models/final_manifest.json`. For the final fairness position,
> including the age audit and the residual disparities that Model B does *not*
> resolve, see **[`reports/fairness_final.md`](../reports/fairness_final.md)**.

Nothing was refitted for this audit; Phase 8 results are unchanged. Full numbers
in `reports/metrics/fairness_audit.json`.

---

## Legal and compliance limitation — read first

**This is a technical fairness audit, not a compliance assessment.**

- This project is **not** certified as compliant with any lending regulation.
- The reason-code system is **not** a legally sufficient adverse-action notice.
- Passing any fairness metric here does **not** imply regulatory compliance.
- The four-fifths ratio is quoted as a familiar reference point. It is a US
  EEOC *employment-selection* convention, **not** a lending standard.

Real deployment would require legal and compliance review, a governance
framework, jurisdiction-specific protected-attribute handling (many regimes
prohibit collecting or using gender in credit decisions at all), independent
model validation, documented monitoring, and a defensible adverse-action
process. None of that is in scope here.

---

## Why fairness definitions conflict

The audit reports five definitions rather than one, because **they cannot all
hold at once when base rates differ between groups.** This is a theorem
(Kleinberg, Mullainathan & Raghavan; Chouldechova), not an implementation
limitation.

Observed default rates here differ materially — 6.99% for F against 10.17% for
M. Given that, a model that is calibrated within each group *must* have
different error rates between groups, and a model with equal error rates
*cannot* be calibrated in both. There is no setting of any hyperparameter that
escapes this. The choice of which criterion to prioritise is a policy decision
for a human, and the audit's job is to make the trade-off visible rather than
to resolve it.

---

## Findings against each definition

| Definition | Measure | Result |
|---|---|---|
| **Calibration** | predicted vs observed PD by group | **Nearly satisfied.** Ratio 1.010 (F) and 0.974 (M) |
| **Predictive parity** | precision of rejection | Close: 28.3% vs 31.2%, gap 2.9pp |
| **Demographic parity** | approval rate | Gap **6.68pp**, ratio 1.079 |
| **Equal opportunity** | TPR | Gap **11.50pp**, ratio 1.307 |
| **Equalised odds** | TPR and FPR | FPR gap **5.06pp**, ratio 1.710 |

The model is close to calibrated and close to predictive parity, and further
from demographic parity and equalised odds. That pattern is the expected
signature of a well-calibrated model applied to groups with different base
rates — it is what the impossibility result predicts, not evidence of a coding
error.

---

## Verdict: measurable disparity requiring mitigation

Every gap is statistically significant on a 1,000-resample bootstrap (all
intervals exclude zero), and the mechanism is direct rather than incidental:
`CODE_GENDER` is the model's **second most important feature**, and flipping it
alone changes **3.17%** of decisions.

That said, the disparity runs in the direction the observed data does — the
higher-rejection group also has the higher observed default rate — and the
approval-rate ratio of 0.926 is above the 0.8 four-fifths convention. This is
not a case of a model inventing a disparity from nothing. It is a case of a
model encoding a real group difference through a protected attribute. The use
of protected demographic attributes in lending creates a material
responsible-lending and compliance concern and warrants mitigation and
jurisdiction-specific legal/compliance review.

---

## Recommended action

**Do not deploy the frozen model as a lending system.**

The mitigation candidate (gender removed) is the better starting point: it cuts
the approval gap by 29% and the FPR gap by 35% for 0.0014 ROC-AUC and 0.0032
PR-AUC, and it *increases* validation profit slightly.

**But it cannot be declared final on the evidence available.** The test split
was spent in Phase 8. Selecting model B using validation and then reporting
Phase 8's test numbers for it would be exactly the leakage this project has
avoided throughout. A new untouched holdout is required — carved from the data
before any further comparison, and read once.

Removing `CODE_GENDER` also does not remove gender information from the model.
`APP_OWN_CAR_AGE_ISNA` (r = 0.345) and `EXT_SOURCE_1` (r = 0.306) remain
associated with it, and the residual 5.00pp approval gap in model B is the
measured evidence that demographic signal survives the removal. These features
**are associated with the protected attribute and may transmit demographic
information through the model** — which is a different and weaker claim than
calling them proxy discrimination, and the audit deliberately does not make the
stronger claim.
