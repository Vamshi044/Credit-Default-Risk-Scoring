# Final fairness position (Phase 10)

Model **B_no_gender** on the Phase 10 final holdout (49,202 applicants).

---

## Legal and compliance limitation — read first

This is a technical fairness audit and a responsible-ML demonstration. It is
**not** a compliance assessment.

The use of protected demographic attributes in lending creates a material
responsible-lending and compliance concern and warrants mitigation and
jurisdiction-specific legal/compliance review.

No claim of legal or regulatory compliance is made. The reason-code system is
not a legally sufficient adverse-action notice. Passing any fairness metric
here does not imply compliance. The four-fifths ratio is a US EEOC
*employment-selection* convention quoted as a familiar reference point only —
it is **not** lending law and is not cited as such.

---

## What changed

`CODE_GENDER` was the #2 feature in the Phase 8 model, with one-directional
attribution and a 3.17% counterfactual decision-flip rate. It has been removed.
The final model does not read gender at all, so gender cannot appear as a
reason code by construction.

**Gender disparity, Phase 8 Model A (test) → Phase 10 Model B (holdout):**

| Gap | Model A | Model B | Change |
|---|---:|---:|---:|
| Approval | 6.68pp | 5.16pp | −23% |
| TPR | 11.50pp | 6.38pp | −45% |
| FPR | 5.06pp | 4.07pp | −20% |
| Approved bad rate | 1.36pp | 1.58pp | +16% |
| Four-fifths ratio | 0.926 | 0.943 | improved |

*(Different holdouts — indicative of direction, not a controlled comparison.)*

All gaps remain **statistically significant** on a 1,000-resample bootstrap.

---

## What did not change

**Age.** Approval gap **20.72pp**, TPR gap **41.41pp**, FPR gap **17.35pp**,
four-fifths ratio **0.791** — roughly four times the gender disparity, and
below the 0.8 convention where gender is above it.

Every mitigation attempted made it **worse**: removing the direct age features
raised the development age approval gap from 23.15pp to 27.20pp, and additional
proxy removal raised it to 28.33pp.

Why: age disparity tracks a real gradient in observed default rates (12.22% for
under-25s to 3.89% for over-65s, a 3.1× range). Unlike gender, it is not
primarily the model leaning on a protected column — `DAYS_BIRTH` ranked only
31st by SHAP and its attribution was **not monotonic** in age. It is the model
reflecting a genuine risk gradient that happens to align with a protected
characteristic. Deleting the column removes the model's ability to represent
that gradient precisely, and the crude proxies that replace it produce a
*larger* gap.

**This is unresolved.** Addressing it would require methods outside this
project's scope — constrained optimisation, reject-option classification, or a
policy decision to accept reduced accuracy for age parity — each with its own
trade-offs and none obviously correct.

---

## Fairness definitions still conflict

Calibration holds well in both gender groups (slopes 0.996 and 1.010) and
across most age bands. Equalised odds does not. When base rates differ between
groups, calibration and equalised odds cannot both hold (Kleinberg et al.;
Chouldechova). Satisfying one does not make the model fair.

---

## Classification

**Requires further fairness and compliance review.**

Not "suitable for deployment": the age disparity is large, statistically
significant, and unmitigated by anything tried here.

Not "no material disparity": every measured gap excludes zero.

The correct statement: *technically evaluated under the documented fairness and
business assumptions, but real lending deployment would require
jurisdiction-specific legal, compliance, model-risk and governance review.*

---

## Recommendation

1. **B_no_gender is the better technical artifact** than Phase 8's Model A and
   should supersede it for demonstration purposes.
2. **Do not deploy either as a lending system** without the review above.
3. **The age disparity is the open item**, and it is the harder problem —
   larger than gender and resistant to feature removal.
4. **Both holdouts are now spent.** Any further model change requires new
   untouched data, which this dataset no longer has in reserve.
