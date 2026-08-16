# Explainability

Produced by `scripts/explain.py` against the frozen model. Results in
`reports/metrics/explainability.json`, `reports/shap_importance.csv` and
`reports/reason_code_catalogue.csv`.

---

## SHAP explains the model, not the world

**This is the most important sentence in this document.**

SHAP decomposes *a model's output* into per-feature contributions. It answers:
"given this model, which inputs moved this prediction, and by how much?"

It does **not** answer: "what would happen to this applicant's real risk if the
input changed?"

A large SHAP value on `EXT_SOURCE_2` means the model leans heavily on that
score. It does not establish that a higher external score would *cause* the
applicant to repay. The relationship could run the other way, both could follow
from a common cause, or the feature could be a proxy for something the model
was never given.

Three practical consequences:

1. **Reason codes describe the decision, not a remedy.** "External credit score
   below the level typical of approved applicants" is a true statement about why
   the model declined. It is not advice that raising that score by 0.1 would
   flip the decision, and the notice must not be read that way.
2. **SHAP cannot substitute for a fairness audit.** A feature can look
   innocuous and still act as a proxy for a protected characteristic. Attribution
   size says nothing about that.
3. **Attributions are conditional on this model.** Retrain on different data and
   the attributions move, even if the applicant has not changed.

---

## Method

| | |
|---|---|
| Explainer | `shap.TreeExplainer` on the frozen LightGBM booster |
| Sample | 5,000 of 61,503 test applicants, uniform without replacement, seed 42 |
| Space | raw LightGBM margin (log-odds) |
| Base value | −2.99928 |
| Additivity error | **2.58e-14** (tolerance 1e-3) |
| Labels used | **none** |

Sampling: 5,000 rows give stable global rankings at a fraction of the cost of
all 61,503, and the sample size is recorded rather than hidden.

**Why log-odds and not probability.** Trees are additive in margin space, so
`sum(shap) + base = margin` holds exactly — verified to 2.58e-14. Beta
calibration is a non-linear transform, so additivity does **not** survive into
calibrated-probability space. Contributions are therefore reported and checked
in margin space, with the calibrated probability shown alongside as the quantity
the decision actually uses. Presenting probability-space contributions that do
not sum correctly would be the more comfortable and less honest choice.

---

## Reason codes

`src/explainability/reason_codes.py` maps features to categories through an
ordered table of 57 rules. First match wins, so the table order is part of the
contract and is covered by tests.

**Guarantees, each enforced by a test:**

- **Deterministic** — identical inputs give identical reasons; ties break
  alphabetically on feature name, never on dict ordering.
- **Grounded** — every reason names a real model feature. Unmapped features fall
  back to a generic statement rather than a plausible-sounding invention.
- **Direction-checked** — only features that pushed the prediction *toward*
  default are eligible. A protective feature can never justify a decline.
- **One reason per category** — three phrasings of "you pay late" is a worse
  notice than three distinct causes.

### Protected attributes

`CODE_GENDER`, `DAYS_BIRTH`/`APP_AGE_YEARS`, `NAME_FAMILY_STATUS`,
`CNT_CHILDREN`, `CNT_FAM_MEMBERS` and their one-hot expansions are **never**
emitted as reasons, regardless of attribution size.

**This filter does not make the model fair.** `CODE_GENDER` is the second most
important feature in the model by mean |SHAP| (0.109, 2.3% of total
attribution). Suppressing it from the *explanation* while it still drives the
*decision* is arguably worse than citing it — the applicant is told a secondary
reason for a decision substantially driven by a protected characteristic.

That is a genuine finding of this phase, not something the reason-code layer can
repair, and it is the first thing the fairness audit should examine.

---

## Limitations

1. **Attribution is not causation** — see above.
2. **Correlated features share credit arbitrarily.** With `APP_EXT_SOURCE_MEAN`,
   `EXT_SOURCE_1`, `EXT_SOURCE_3`, `APP_EXT_SOURCE_MIN` and `APP_EXT_SOURCE_MAX`
   all in the top 20, the external-score signal is spread across five features.
   Any single one understates the family's true influence.
3. **The generic fallback fires on 21.6% of reasons** across 500 audited
   declines. That is honest coverage, not full coverage: roughly one reason in
   five reduces to "other factors in the overall credit assessment", which is
   weak as an adverse-action notice. Extending the mapping table is the fix.
4. **Directions for categorical features are undefined.** The direction column is
   a correlation between feature value and attribution, which is meaningless for
   unordered categories — reported as NaN rather than a fabricated sign.
5. **These are not legally sufficient adverse-action notices.** They are a
   technical demonstration. Real notices are subject to jurisdiction-specific
   content, timing and record-keeping requirements that no model produces.
