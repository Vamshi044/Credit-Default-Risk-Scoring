# Final model selection (Phase 10)

Selected on **development data only**. The Phase 10 final holdout was frozen
before any candidate was fitted and was not read until after this decision.

## Candidates, measured on `dev_valid` (29,521 applicants)

| Candidate | Features | ROC-AUC | PR-AUC | Brier | ECE | Gender approval gap | Age approval gap | Profit/1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A all features | 350 | **0.79942** | **0.30611** | **0.064780** | — | 7.45pp | 23.34pp | 46,098,347 |
| **B no gender** | **349** | 0.79756 | 0.30315 | 0.064866 | — | **5.78pp** | **23.15pp** | 46,112,384 |
| C no gender, no age | 348 | 0.79552 | 0.30136 | 0.065019 | — | 5.68pp | 27.20pp | 46,051,587 |
| D + proxy removal | 345 | 0.79450 | 0.29927 | 0.065114 | — | 5.69pp | 28.33pp | **46,118,779** |

## The governing result: removing age made the age disparity worse

| Candidate | Gender gap change | Age gap change | ROC-AUC cost |
|---|---:|---:|---:|
| B | **−1.68pp** | **−0.19pp** | 0.00186 |
| C | −1.77pp | **+3.86pp** | 0.00390 |
| D | −1.76pp | **+4.99pp** | 0.00492 |

This contradicts the intuition that deleting a protected attribute reduces the
disparity attached to it. With `DAYS_BIRTH` and `APP_AGE_YEARS` removed, the
model reallocates onto correlated features that track age less precisely, and
the group gap **widens** by 3.9pp (C) and 5.0pp (D).

A mitigation that worsens the disparity it targets is not a mitigation.

## Decision rule (stated before it was applied to the numbers)

> Reduce the gender disparity without worsening the age disparity; among
> qualifying candidates take the largest gender-gap reduction, breaking ties on
> the smaller accuracy cost.

Only **B** qualifies. C and D both worsen the age gap and are excluded.

No numeric weights were invented. Any "0.4 fairness, 0.6 accuracy" scheme would
dress a judgement call up as arithmetic.

## Process note

An earlier draft of `scripts/select_final_model.py` hard-coded
`selected = "C_no_gender_no_age"` before the comparison was run — naming a
winner in advance rather than deriving it. That was corrected: the script now
applies the stated rule to the measured results, and the rule chose B. The
revision was legitimate because it happened on development data with the
holdout still unread; the same change after seeing holdout results would not
have been.

A second defect was found and fixed in the same script: the Phase 10 partition
label `phase10_split` was being passed to the model as a feature (351 columns
instead of 350). It was inert during training — constant within `dev_train`, so
no split could use it — and the metrics were unchanged after the fix, which
confirms the diagnosis. But it corrupted the feature contract the artifact
carries into serving, so it was removed and an assertion added.

## Criteria considered

Predictive performance · calibration quality · fairness disparities for both
gender and age · business performance · interpretability · operational
complexity.

**Selected: B_no_gender** — removes the one protected attribute the model was
demonstrably using directly and heavily (Phase 9: #2 by SHAP, 3.17% decision
flips under counterfactual), at a cost of 0.0019 ROC-AUC and 0.0030 PR-AUC,
without worsening the age disparity and with slightly higher development profit.

## Residual concern

Removing the column does not remove the information. The gender approval gap
falls from 7.45pp to 5.78pp but does not vanish, and **the age disparity is
roughly four times larger and untouched by every candidate tried.** These are
reported, not resolved.
