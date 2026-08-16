# Final holdout evaluation (Phase 10)

Model **B_no_gender**, 349 features, beta calibration, threshold 0.1850.
Manifest `53971e6e4ed5a059…`, frozen before the holdout was opened.
Holdout: **49,202 applicants, 3,972 defaults (8.0728%)**, read exactly once.

## Integrity

No NaN · all probabilities in [0,1] · feature contract exact · deterministic ·
**`CODE_GENDER` confirmed absent from the feature list**.

## Predictive

| Metric | Value |
|---|---:|
| ROC-AUC | 0.78732 |
| PR-AUC | 0.27164 |
| KS | 0.44621 |
| Gini | 0.57465 |

## Calibration

| Metric | Value |
|---|---:|
| Brier | 0.066119 |
| Log loss | 0.237434 |
| ECE | 0.004125 |
| MCE | 0.015718 |
| Slope | **1.006285** |
| Intercept | +0.016755 |
| Mean predicted | 0.080452 |
| Observed rate | 0.080728 |

Slope 1.006 and mean predicted within 0.03% of the observed rate, on data the
calibrator never saw.

## Business (frozen economics)

| | |
|---|---:|
| Approval rate | 88.52% |
| Rejection rate | 11.48% |
| Approved bad rate | **5.39%** (vs 8.07% population) |
| Realised profit | 44,872,581 MU / 1,000 |
| Expected profit | 45,084,918 MU / 1,000 |
| Expected loss avoided | 8,999,900 MU / 1,000 |
| Approve-everyone baseline | 40,942,172 MU / 1,000 at 8.07% bad rate |

**+9.6% profit over approving everyone.**

## Fairness — gender

| Group | n | Default rate | Approval | TPR | FPR | Approved bad rate | Slope |
|---|---:|---:|---:|---:|---:|---:|---:|
| F | 32,434 | 7.12% | 90.28% | 38.24% | 7.54% | 4.87% | 0.996 |
| M | 16,768 | 9.92% | 85.12% | 44.62% | 11.61% | 6.45% | 1.010 |

Gaps: approval **5.16pp** · TPR **6.38pp** · FPR **4.07pp** · approved bad rate
1.58pp · four-fifths ratio 0.943.

Bootstrap (1,000 resamples): approval +5.16pp [+4.52, +5.79]; TPR −6.39pp
[−9.44, −3.40]; FPR −4.07pp [−4.69, −3.48]. **All still exclude zero.**

## Fairness — age

| Group | n | Default rate | Approval | TPR | FPR | Approved bad rate | Slope |
|---|---:|---:|---:|---:|---:|---:|---:|
| <25 | 2,021 | 12.22% | 78.33% | 48.58% | 17.93% | 8.02% | 0.981 |
| 25-34 | 11,469 | 11.07% | 81.42% | 51.62% | 14.47% | 6.58% | 1.046 |
| 35-44 | 13,551 | 8.17% | 88.39% | 41.46% | 8.96% | 5.41% | 1.008 |
| 45-54 | 11,252 | 7.16% | 90.89% | 34.74% | 7.13% | 5.14% | 0.983 |
| 55-64 | 9,649 | 5.12% | 95.15% | 21.46% | 3.95% | 4.23% | 0.904 |
| 65+ | 1,260 | 3.89% | **99.05%** | 10.20% | 0.58% | 3.53% | 1.228 |

Gaps: approval **20.72pp** · TPR **41.41pp** · FPR **17.35pp** · approved bad
rate 4.50pp · four-fifths ratio **0.791**.

**The age disparity is four times the gender disparity and was not reduced by
any mitigation tried.** It tracks a real gradient in observed default rates
(12.22% → 3.89%, a 3.1× range), which is what makes it hard: the disparity is
largely the model reflecting the data rather than misusing an attribute.
Calibration also degrades at the extremes (slope 0.904 at 55-64, 1.228 at 65+,
the latter on only 1,260 applicants).

## Comparability

**These results are not comparable to the Phase 8 test evaluation.** Different
model, different training data, different holdout. Phase 8 remains the
immutable record for Model A. Neither replaces the other.

## Status

The holdout is now spent. Nothing was changed after these results were seen.
