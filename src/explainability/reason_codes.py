"""Adverse-action reason codes.

When a lender declines an application, the applicant is entitled to be told
why. This module turns the model's own SHAP attributions into short, readable
statements.

Design constraints
------------------
* **Deterministic.** The same inputs always produce the same reasons, in the
  same order. Ties are broken on feature name, so nothing depends on dict
  ordering or floating-point wobble.
* **Grounded in real features.** Every reason maps to a named model feature via
  the explicit table below. No reason is invented, and a feature with no entry
  falls back to a generic statement rather than a plausible-sounding guess.
* **Direction-checked.** Only features that *pushed the prediction toward
  default* are eligible. A feature that reduced risk can never be cited as a
  reason for declining.
* **Auditable.** ``REASON_RULES`` is a flat, ordered, readable table. A
  compliance reviewer can read it without reading any code.

Protected and proxy attributes
------------------------------
``PROTECTED_FEATURES`` are never emitted as reasons, even when they carry a
large SHAP value. Gender, age, family status and number of children are either
protected characteristics or close proxies for them in most consumer-lending
regimes, and "your application was declined because of your age" is not a
defensible adverse-action notice.

Excluding them from the *explanation* does not remove them from the *model* -
they are still features, and that is a fairness question addressed separately,
not something a reason-code filter can fix. This module is honest about the
distinction rather than papering over it.

What these reasons are not
--------------------------
SHAP explains the model, not the world. A large attribution on
``EXT_SOURCE_2`` means that feature moved *this model's output* for *this
applicant*; it does not establish that changing it would change the applicant's
true risk. See ``docs/explainability.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Features that must never appear in an adverse-action notice.
PROTECTED_FEATURES: frozenset[str] = frozenset({
    "CODE_GENDER",
    "DAYS_BIRTH", "APP_AGE_YEARS",
    "NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS", "APP_CHILDREN_RATIO",
})


@dataclass(frozen=True)
class ReasonRule:
    """One row of the auditable mapping table."""

    match: str                 # substring matched against the feature name
    category: str              # stable machine-readable code
    explanation: str           # the sentence shown to the applicant
    prefix_only: bool = False  # match only at the start of the feature name


# Ordered: the FIRST matching rule wins, so more specific patterns come first.
REASON_RULES: tuple[ReasonRule, ...] = (
    # --- external credit scores -------------------------------------------
    ReasonRule("EXT_SOURCE", "WEAK_EXTERNAL_SCORE",
               "External credit score below the level typical of approved applicants"),

    # --- delinquency history ----------------------------------------------
    ReasonRule("BUREAU_OVERDUE", "BUREAU_DELINQUENCY",
               "Overdue balances recorded on existing credit bureau accounts"),
    ReasonRule("BUREAU_DAY_OVERDUE", "BUREAU_DELINQUENCY",
               "Days past due recorded on existing credit bureau accounts"),
    ReasonRule("BUREAU_MAX_OVERDUE", "BUREAU_DELINQUENCY",
               "History of significant overdue amounts on bureau accounts"),
    ReasonRule("BUREAU_BB_DPD", "BUREAU_DELINQUENCY",
               "Months of delinquency recorded in credit bureau payment history"),
    ReasonRule("BUREAU_BB_DELINQUENT", "BUREAU_DELINQUENCY",
               "Frequent delinquent months in credit bureau payment history"),
    ReasonRule("BUREAU_BB_SEVERE", "BUREAU_DELINQUENCY",
               "Severe delinquency recorded in credit bureau payment history"),
    ReasonRule("INST_LATE", "LATE_PAYMENTS",
               "Frequent late payments on previous instalment loans"),
    ReasonRule("INST_DELAY", "LATE_PAYMENTS",
               "Payments on previous loans made later than scheduled"),
    ReasonRule("INST_DAYS_LATE", "LATE_PAYMENTS",
               "Payments on previous loans made later than scheduled"),
    ReasonRule("INST_MISSED", "MISSED_PAYMENTS",
               "Missed instalments on previous loans"),
    ReasonRule("INST_SHORTFALL", "UNDERPAYMENT",
               "Previous instalments paid short of the scheduled amount"),
    ReasonRule("INST_UNDERPAID", "UNDERPAYMENT",
               "Previous instalments paid short of the scheduled amount"),
    ReasonRule("POS_DPD", "LATE_PAYMENTS",
               "Days past due recorded on previous point-of-sale or cash loans"),
    ReasonRule("CC_DPD", "LATE_PAYMENTS",
               "Days past due recorded on a previous credit card"),

    # --- utilisation and indebtedness --------------------------------------
    ReasonRule("CC_UTILISATION", "HIGH_UTILISATION",
               "High balance relative to the limit on existing credit cards"),
    ReasonRule("CC_BALANCE", "HIGH_UTILISATION",
               "High outstanding balance on existing credit cards"),
    ReasonRule("CC_ATM", "CASH_ADVANCE_USE",
               "Frequent cash withdrawals on existing credit cards"),
    ReasonRule("CC_DRAWINGS", "CASH_ADVANCE_USE",
               "High level of drawings on existing credit cards"),
    ReasonRule("BUREAU_DEBT_TO_CREDIT", "HIGH_UTILISATION",
               "High proportion of available credit already drawn down"),
    ReasonRule("BUREAU_TOTAL_DEBT", "HIGH_INDEBTEDNESS",
               "High total outstanding debt across existing credit accounts"),
    ReasonRule("BUREAU_AMT_DEBT", "HIGH_INDEBTEDNESS",
               "High total outstanding debt across existing credit accounts"),

    # --- affordability -----------------------------------------------------
    ReasonRule("ANNUITY_TO_INCOME", "DEBT_TO_INCOME",
               "Loan repayment is high relative to declared income"),
    ReasonRule("CREDIT_TO_INCOME", "DEBT_TO_INCOME",
               "Requested credit is high relative to declared income"),
    ReasonRule("GOODS_TO_INCOME", "DEBT_TO_INCOME",
               "Purchase value is high relative to declared income"),
    ReasonRule("CREDIT_TO_GOODS", "BORROWING_ABOVE_PURCHASE",
               "Requested credit exceeds the value of the goods being financed"),
    ReasonRule("CREDIT_TO_ANNUITY", "LOAN_TERM",
               "Requested loan term is long relative to the repayment amount"),
    ReasonRule("AMT_INCOME", "LOW_INCOME",
               "Declared income is low relative to the requested credit"),
    ReasonRule("INCOME_PER_MEMBER", "LOW_INCOME",
               "Declared household income per member is low"),

    # --- thin file and application history ---------------------------------
    ReasonRule("HAS_BUREAU_HISTORY", "LIMITED_CREDIT_HISTORY",
               "Little or no credit bureau history available"),
    ReasonRule("HAS_INSTALLMENTS_HISTORY", "LIMITED_CREDIT_HISTORY",
               "Little or no previous repayment history with this lender"),
    ReasonRule("HAS_CREDIT_CARD_HISTORY", "LIMITED_CREDIT_HISTORY",
               "No credit card history available"),
    ReasonRule("BUREAU_HISTORY_LENGTH", "LIMITED_CREDIT_HISTORY",
               "Short credit bureau history"),
    ReasonRule("BUREAU_COUNT", "LIMITED_CREDIT_HISTORY",
               "Few credit bureau accounts on record"),
    ReasonRule("PREV_REFUS", "PRIOR_REFUSALS",
               "Previous credit applications with this lender were declined"),
    ReasonRule("PREV_CODE_REJECT", "PRIOR_REFUSALS",
               "Previous credit applications with this lender were declined"),
    ReasonRule("PREV_APPROVAL_RATIO", "PRIOR_REFUSALS",
               "Low proportion of previous applications approved"),
    ReasonRule("PREV_CANCEL", "PRIOR_CANCELLATIONS",
               "Previous credit applications were cancelled"),
    ReasonRule("PREV_COUNT", "LIMITED_CREDIT_HISTORY",
               "Few previous applications with this lender"),

    # --- employment and stability ------------------------------------------
    ReasonRule("DAYS_EMPLOYED", "EMPLOYMENT_TENURE",
               "Short employment tenure at current employer"),
    ReasonRule("EMPLOYED_YEARS", "EMPLOYMENT_TENURE",
               "Short employment tenure at current employer"),
    ReasonRule("EMPLOYED_TO_AGE", "EMPLOYMENT_TENURE",
               "Short employment history relative to working age"),
    ReasonRule("OCCUPATION_TYPE", "OCCUPATION_RISK",
               "Occupation category associated with higher observed default rates"),
    ReasonRule("ORGANIZATION_TYPE", "EMPLOYER_RISK",
               "Employer category associated with higher observed default rates"),
    ReasonRule("NAME_INCOME_TYPE", "INCOME_SOURCE",
               "Income source associated with higher observed default rates"),
    ReasonRule("NAME_EDUCATION_TYPE", "EDUCATION_LEVEL",
               "Education category associated with higher observed default rates"),

    # --- application characteristics ---------------------------------------
    ReasonRule("DAYS_LAST_PHONE_CHANGE", "RECENT_CONTACT_CHANGE",
               "Contact details changed recently"),
    ReasonRule("DAYS_REGISTRATION", "RECENT_REGISTRATION_CHANGE",
               "Registration details changed recently"),
    ReasonRule("DAYS_ID_PUBLISH", "RECENT_ID_CHANGE",
               "Identity document issued or updated recently"),
    ReasonRule("REGION_RATING", "REGION_RISK",
               "Region of residence associated with higher observed default rates"),
    ReasonRule("REG_CITY_NOT", "ADDRESS_MISMATCH",
               "Registered address differs from the stated working or contact address"),
    ReasonRule("LIVE_CITY_NOT", "ADDRESS_MISMATCH",
               "Residential address differs from the stated working address"),
    ReasonRule("AMT_REQ_CREDIT_BUREAU", "RECENT_CREDIT_SEARCHES",
               "Several recent credit bureau enquiries"),
    ReasonRule("FLAG_DOCUMENT", "DOCUMENTATION",
               "Supporting documentation provided differs from the usual pattern"),
    ReasonRule("DOCUMENT_COUNT", "DOCUMENTATION",
               "Fewer supporting documents provided than is typical"),
    ReasonRule("AMT_CREDIT", "LOAN_SIZE",
               "Requested credit amount is large relative to the applicant profile"),
    ReasonRule("AMT_ANNUITY", "REPAYMENT_SIZE",
               "Scheduled repayment amount is large relative to the applicant profile"),
    ReasonRule("AMT_GOODS_PRICE", "LOAN_SIZE",
               "Value of the goods being financed is large relative to the profile"),
)

GENERIC_REASON = ("OTHER_MODEL_FACTOR",
                  "Other factors in the overall credit assessment")


def classify_feature(feature: str) -> tuple[str, str]:
    """Map a feature name to ``(category, explanation)``.

    First match in :data:`REASON_RULES` wins, so the table order is part of the
    contract and is covered by tests.
    """
    for rule in REASON_RULES:
        if rule.prefix_only:
            if feature.startswith(rule.match):
                return rule.category, rule.explanation
        elif rule.match in feature:
            return rule.category, rule.explanation
    return GENERIC_REASON


def is_protected(feature: str) -> bool:
    """True if the feature must never be cited in an adverse-action notice."""
    if feature in PROTECTED_FEATURES:
        return True
    # One-hot expansions such as CODE_GENDER_F carry the same meaning.
    return any(feature.startswith(f"{p}_") for p in PROTECTED_FEATURES)


def generate_reason_codes(
    feature_names: list[str],
    feature_values,
    shap_values,
    *,
    top_n: int = 3,
    min_contribution: float = 0.0,
) -> list[dict[str, Any]]:
    """Top adverse-action reasons for a single applicant.

    Parameters
    ----------
    feature_names:
        Column names, aligned with ``feature_values`` and ``shap_values``.
    feature_values:
        The applicant's feature vector.
    shap_values:
        SHAP attributions for the positive (default) class, same order. Positive
        values pushed the prediction toward default.
    top_n:
        How many reasons to return.
    min_contribution:
        Attributions at or below this are ignored, so noise is not reported as
        a reason.

    Returns
    -------
    A list of dicts, longest-contribution first, each naming the feature, its
    value, its category and the readable explanation. Deterministic: ties are
    broken alphabetically on the feature name.
    """
    values = np.asarray(feature_values, dtype="float64").ravel()
    contributions = np.asarray(shap_values, dtype="float64").ravel()
    if not (len(feature_names) == len(values) == len(contributions)):
        raise ValueError(
            f"length mismatch: {len(feature_names)} names, {len(values)} values, "
            f"{len(contributions)} shap values"
        )

    candidates = [
        (name, float(value), float(contribution))
        for name, value, contribution in zip(feature_names, values, contributions, strict=True)
        # Only risk-increasing features can justify a decline.
        if contribution > min_contribution and not is_protected(name)
    ]
    # Sort by contribution descending, then name ascending - fully deterministic.
    candidates.sort(key=lambda item: (-item[2], item[0]))

    reasons: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name, value, contribution in candidates:
        category, explanation = classify_feature(name)
        # One reason per category: three phrasings of "you pay late" is a worse
        # notice than three distinct causes.
        if category in seen:
            continue
        seen.add(category)
        reasons.append({
            "rank": len(reasons) + 1,
            "category": category,
            "explanation": explanation,
            "feature": name,
            "feature_value": None if np.isnan(value) else round(value, 6),
            "feature_missing": bool(np.isnan(value)),
            "shap_contribution": round(contribution, 6),
        })
        if len(reasons) >= top_n:
            break
    return reasons


def validate_reason_codes(
    reasons: list[dict[str, Any]], feature_names: list[str]
) -> list[dict[str, Any]]:
    """Check every emitted reason against the rules it is supposed to obey.

    Returns one record per reason with the individual checks, so a failure can
    be located rather than merely detected.
    """
    known = set(feature_names)
    results = []
    for reason in reasons:
        feature = reason["feature"]
        expected_category, expected_text = classify_feature(feature)
        results.append({
            "feature": feature,
            "feature_exists": feature in known,
            "contribution_increases_risk": reason["shap_contribution"] > 0,
            "category_matches_mapping": reason["category"] == expected_category,
            "explanation_matches_mapping": reason["explanation"] == expected_text,
            "not_protected": not is_protected(feature),
        })
    return results


def reason_code_catalogue() -> list[dict[str, str]]:
    """The full mapping table, for the compliance appendix."""
    return [
        {"feature_pattern": rule.match, "category": rule.category,
         "explanation": rule.explanation}
        for rule in REASON_RULES
    ]
