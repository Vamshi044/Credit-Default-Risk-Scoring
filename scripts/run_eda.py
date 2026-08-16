"""Phase 3 - leakage-aware exploratory data analysis.

Leakage policy
--------------
**EDA reads the training split only.** The split assignment is created first by
`scripts/make_splits.py`, and every frame here is filtered to `split == "train"`
before a single statistic is computed. Validation, calibration and test rows are
never inspected.

This matters because exploratory analysis is model fitting performed by a human:
looking at default rates across every categorical level of the full labelled
dataset, then choosing which features to build, moves information from the
evaluation data into the model through the analyst. Filtering first makes "the
test set was never looked at" literally true.

Nothing here writes a feature. Target-conditioned statistics shown in the plots
are for reading, not for encoding - no target mean, WOE or count encoding is
persisted anywhere by this script.

Memory
------
`installments_payments` and `bureau_balance` are never fully loaded. Payment
behaviour is summarised with a streaming histogram and a streaming per-applicant
aggregate.

Usage
-----
    python scripts/run_eda.py
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on this machine; write straight to PNG

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.load import iter_chunks, read_table, table_path  # noqa: E402
from src.data.split import ids_for, load_splits  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger, timed  # noqa: E402
from src.utils.reproducibility import set_seed, write_json  # noqa: E402

logger = get_logger("run_eda")

PALETTE = {"good": "#4C78A8", "bad": "#E45756", "neutral": "#54A24B", "grey": "#8C8C8C"}
DPI = 130
SENTINEL = 365243

findings: dict[str, object] = {}


def save(fig, figures_dir: Path, name: str) -> None:
    fig.tight_layout()
    path = figures_dir / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("figure -> %s", path.name)


def default_rate_by(frame: pd.DataFrame, column: str, target: str, min_count: int = 500) -> pd.DataFrame:
    grouped = frame.groupby(column, observed=True)[target]
    out = pd.DataFrame({"n": grouped.size(), "default_rate": grouped.mean()})
    return out[out["n"] >= min_count].sort_values("default_rate", ascending=False)


# ---------------------------------------------------------------------------
# 1. target, missingness, external scores
# ---------------------------------------------------------------------------

def plot_target_and_missingness(app: pd.DataFrame, target: str, figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    counts = app[target].value_counts().sort_index()
    rate = app[target].mean()
    axes[0].bar(["Repaid (0)", "Default (1)"], counts.values,
                color=[PALETTE["good"], PALETTE["bad"]])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, f"{v:,}\n{v/len(app):.2%}", ha="center", va="bottom")
    axes[0].set_title(f"Target imbalance (train split)\n{rate:.2%} default, ratio 1:{(1-rate)/rate:.1f}")
    axes[0].set_ylabel("applicants")
    axes[0].set_ylim(0, counts.max() * 1.18)

    missing = app.isna().mean().sort_values(ascending=False).head(25)
    axes[1].barh(range(len(missing)), missing.values * 100, color=PALETTE["grey"])
    axes[1].set_yticks(range(len(missing)))
    axes[1].set_yticklabels(missing.index, fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("% missing")
    axes[1].set_title("25 most-missing columns")
    save(fig, figures_dir, "01_target_and_missingness.png")

    findings["target"] = {
        "n_train": int(len(app)),
        "n_defaults": int(app[target].sum()),
        "default_rate": float(rate),
        "imbalance_ratio": float((1 - rate) / rate),
    }
    findings["missingness"] = {
        "columns_over_50pct": int((app.isna().mean() > 0.50).sum()),
        "columns_over_20pct": int((app.isna().mean() > 0.20).sum()),
        "columns_with_none": int((app.isna().mean() == 0).sum()),
        "top_10": {k: float(v) for k, v in missing.head(10).items()},
    }


def plot_external_sources(app: pd.DataFrame, target: str, figures_dir: Path) -> None:
    """EXT_SOURCE_1/2/3 are anonymised external credit scores and are usually
    the strongest single predictors in this dataset. Their missingness is also
    informative, which is why the missing-rate panel is included."""
    cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in app]
    fig, axes = plt.subplots(1, len(cols) + 1, figsize=(4.2 * (len(cols) + 1), 4))

    stats = {}
    for ax, col in zip(axes[:-1], cols, strict=False):
        for label, value, colour in (("repaid", 0, PALETTE["good"]), ("default", 1, PALETTE["bad"])):
            data = app.loc[app[target] == value, col].dropna()
            ax.hist(data, bins=50, density=True, alpha=0.55, label=label, color=colour)
        ax.set_title(f"{col}\n{app[col].isna().mean():.1%} missing")
        ax.set_xlabel("score")
        ax.legend(fontsize=8)

        good = app.loc[app[target] == 0, col].dropna()
        bad = app.loc[app[target] == 1, col].dropna()
        stats[col] = {
            "missing_pct": float(app[col].isna().mean()),
            "mean_repaid": float(good.mean()),
            "mean_default": float(bad.mean()),
            "correlation_with_target": float(app[[col, target]].corr().iloc[0, 1]),
            "default_rate_when_missing": float(app.loc[app[col].isna(), target].mean())
            if app[col].isna().any() else None,
            "default_rate_when_present": float(app.loc[app[col].notna(), target].mean()),
        }

    # Missingness of the external scores as a signal in its own right.
    ax = axes[-1]
    labels, rates = [], []
    for col in cols:
        if app[col].isna().any():
            labels += [f"{col.replace('EXT_SOURCE_', 'EXT')}\nmissing",
                       f"{col.replace('EXT_SOURCE_', 'EXT')}\npresent"]
            rates += [app.loc[app[col].isna(), target].mean(),
                      app.loc[app[col].notna(), target].mean()]
    ax.bar(range(len(rates)), [r * 100 for r in rates],
           color=[PALETTE["bad"], PALETTE["good"]] * (len(rates) // 2))
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.axhline(app[target].mean() * 100, ls="--", c="k", lw=1, label="base rate")
    ax.set_ylabel("default rate %")
    ax.set_title("Missingness itself is informative")
    ax.legend(fontsize=8)
    save(fig, figures_dir, "02_external_sources.png")
    findings["ext_sources"] = stats


# ---------------------------------------------------------------------------
# 2. demographics, employment anomaly, money ratios
# ---------------------------------------------------------------------------

def plot_demographics(app: pd.DataFrame, target: str, figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    age = -app["DAYS_BIRTH"] / 365.25
    bands = pd.cut(age, bins=[0, 25, 30, 35, 40, 50, 60, 100])
    by_age = app.assign(band=bands).groupby("band", observed=True)[target].agg(["size", "mean"])
    axes[0].bar([str(i) for i in by_age.index], by_age["mean"] * 100, color=PALETTE["neutral"])
    axes[0].axhline(app[target].mean() * 100, ls="--", c="k", lw=1)
    axes[0].set_title("Default rate by age band")
    axes[0].set_ylabel("default rate %")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)

    # DAYS_EMPLOYED sentinel: 365243 means "not employed".
    employed = app["DAYS_EMPLOYED"]
    sentinel_mask = employed == SENTINEL
    years = (-employed.where(~sentinel_mask) / 365.25).dropna()
    axes[1].hist(years, bins=60, color=PALETTE["good"])
    axes[1].set_title(f"Years employed (sentinel {SENTINEL} excluded)\n"
                      f"{sentinel_mask.mean():.1%} of rows carry the sentinel")
    axes[1].set_xlabel("years")

    rates = [app.loc[sentinel_mask, target].mean(), app.loc[~sentinel_mask, target].mean()]
    axes[2].bar(["sentinel\n(not employed)", "real value"], [r * 100 for r in rates],
                color=[PALETTE["bad"], PALETTE["good"]])
    axes[2].axhline(app[target].mean() * 100, ls="--", c="k", lw=1, label="base rate")
    axes[2].set_ylabel("default rate %")
    axes[2].set_title("The sentinel is not missing at random")
    axes[2].legend(fontsize=8)
    save(fig, figures_dir, "03_demographics_employment.png")

    findings["age"] = {
        "mean_years": float(age.mean()),
        "youngest": float(age.min()),
        "oldest": float(age.max()),
        "default_rate_by_band": {str(k): float(v) for k, v in by_age["mean"].items()},
    }
    findings["days_employed_sentinel"] = {
        "sentinel_value": SENTINEL,
        "share_of_rows": float(sentinel_mask.mean()),
        "default_rate_sentinel": float(rates[0]),
        "default_rate_real": float(rates[1]),
    }


def plot_money_ratios(app: pd.DataFrame, target: str, figures_dir: Path) -> None:
    """Ratio features are the highest-value application-level engineering, so
    their discriminative power is checked before Phase 4 commits to them."""
    ratios = pd.DataFrame({
        "CREDIT_TO_INCOME": app["AMT_CREDIT"] / app["AMT_INCOME_TOTAL"],
        "ANNUITY_TO_INCOME": app["AMT_ANNUITY"] / app["AMT_INCOME_TOTAL"],
        "CREDIT_TO_ANNUITY": app["AMT_CREDIT"] / app["AMT_ANNUITY"],
        "CREDIT_TO_GOODS": app["AMT_CREDIT"] / app["AMT_GOODS_PRICE"],
    })
    ratios[target] = app[target].to_numpy()

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    stats = {}
    for ax, col in zip(axes, [c for c in ratios.columns if c != target], strict=False):
        series = ratios[col].replace([np.inf, -np.inf], np.nan)
        upper = series.quantile(0.99)
        for label, value, colour in (("repaid", 0, PALETTE["good"]), ("default", 1, PALETTE["bad"])):
            data = series[(ratios[target] == value) & (series <= upper)].dropna()
            ax.hist(data, bins=60, density=True, alpha=0.55, label=label, color=colour)
        ax.set_title(col)
        ax.legend(fontsize=8)

        good = series[ratios[target] == 0].dropna()
        bad = series[ratios[target] == 1].dropna()
        pooled = np.sqrt((good.var() + bad.var()) / 2)
        stats[col] = {
            "median_repaid": float(good.median()),
            "median_default": float(bad.median()),
            # Cohen's d - a scale-free read on how separable the two groups are.
            "cohens_d": float((bad.mean() - good.mean()) / pooled) if pooled > 0 else None,
        }
    save(fig, figures_dir, "04_money_ratios.png")
    findings["ratio_features"] = stats


def plot_categoricals(app: pd.DataFrame, target: str, figures_dir: Path) -> None:
    cols = [c for c in ("NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "CODE_GENDER",
                        "NAME_FAMILY_STATUS", "OCCUPATION_TYPE", "NAME_CONTRACT_TYPE")
            if c in app]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    base = app[target].mean()
    stats = {}
    for ax, col in zip(axes.ravel(), cols, strict=False):
        table = default_rate_by(app, col, target)
        ax.barh(range(len(table)), table["default_rate"] * 100, color=PALETTE["neutral"])
        ax.set_yticks(range(len(table)))
        ax.set_yticklabels([str(i)[:26] for i in table.index], fontsize=7)
        ax.invert_yaxis()
        ax.axvline(base * 100, ls="--", c="k", lw=1)
        ax.set_title(f"{col}  ({len(table)} levels ≥500)", fontsize=9)
        ax.set_xlabel("default rate %")
        stats[col] = {
            "n_levels": int(app[col].nunique(dropna=True)),
            "spread_pp": float((table["default_rate"].max() - table["default_rate"].min()) * 100),
            "rates": {str(k): float(v) for k, v in table["default_rate"].items()},
        }
    save(fig, figures_dir, "05_categorical_default_rates.png")
    findings["categoricals"] = stats


def plot_outliers(app: pd.DataFrame, target: str, figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    income = app["AMT_INCOME_TOTAL"]
    axes[0].hist(np.log10(income.clip(lower=1)), bins=70, color=PALETTE["good"])
    axes[0].set_title(f"log10 income\nmax = {income.max():,.0f}, p99 = {income.quantile(0.99):,.0f}")
    axes[0].set_xlabel("log10(AMT_INCOME_TOTAL)")

    axes[1].scatter(app["AMT_GOODS_PRICE"], app["AMT_CREDIT"], s=1, alpha=0.05,
                    color=PALETTE["good"])
    lim = float(app["AMT_CREDIT"].quantile(0.999))
    axes[1].plot([0, lim], [0, lim], "k--", lw=1, label="credit = goods price")
    axes[1].set_xlim(0, lim)
    axes[1].set_ylim(0, lim)
    axes[1].set_xlabel("AMT_GOODS_PRICE")
    axes[1].set_ylabel("AMT_CREDIT")
    axes[1].set_title("Credit vs goods price")
    axes[1].legend(fontsize=8)

    children = app["CNT_CHILDREN"].clip(upper=8)
    by_children = app.assign(c=children).groupby("c", observed=True)[target].agg(["size", "mean"])
    by_children = by_children[by_children["size"] >= 200]
    axes[2].bar(by_children.index.astype(str), by_children["mean"] * 100, color=PALETTE["neutral"])
    axes[2].axhline(app[target].mean() * 100, ls="--", c="k", lw=1)
    axes[2].set_title("Default rate by children (≥200 applicants)")
    axes[2].set_xlabel("CNT_CHILDREN (clipped at 8)")
    save(fig, figures_dir, "06_outliers_and_amounts.png")

    over = app["AMT_CREDIT"] > app["AMT_GOODS_PRICE"]
    findings["outliers"] = {
        "income_max": float(income.max()),
        "income_p99": float(income.quantile(0.99)),
        "income_max_over_p99": float(income.max() / income.quantile(0.99)),
        "credit_exceeds_goods_price_pct": float(over.mean()),
        "default_rate_credit_over_goods": float(app.loc[over, target].mean()),
        "default_rate_credit_under_goods": float(app.loc[~over, target].mean()),
    }


def plot_correlations(app: pd.DataFrame, target: str, figures_dir: Path) -> None:
    numeric = app.select_dtypes(include=[np.number])
    corr = numeric.corrwith(app[target]).drop(labels=[target], errors="ignore").dropna()
    top = pd.concat([corr.nlargest(15), corr.nsmallest(15)]).sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    colours = [PALETTE["bad"] if v > 0 else PALETTE["good"] for v in top.values]
    axes[0].barh(range(len(top)), top.values, color=colours)
    axes[0].set_yticks(range(len(top)))
    axes[0].set_yticklabels(top.index, fontsize=7)
    axes[0].axvline(0, c="k", lw=1)
    axes[0].set_title("Correlation with TARGET (train only)")
    axes[0].set_xlabel("Pearson r")

    # Multicollinearity among the strongest features - relevant to the logistic
    # baseline, largely irrelevant to the trees.
    strongest = corr.abs().nlargest(14).index.tolist()
    sub = numeric[strongest].corr()
    im = axes[1].imshow(sub, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(strongest)))
    axes[1].set_xticklabels(strongest, rotation=90, fontsize=6)
    axes[1].set_yticks(range(len(strongest)))
    axes[1].set_yticklabels(strongest, fontsize=6)
    axes[1].set_title("Correlation among the strongest predictors")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    save(fig, figures_dir, "07_correlations.png")

    # Pairs that are near-duplicates of one another.
    upper = sub.where(np.triu(np.ones(sub.shape), k=1).astype(bool))
    pairs = (
        upper.stack().reset_index()
        .rename(columns={"level_0": "a", "level_1": "b", 0: "r"})
    )
    redundant = pairs[pairs["r"].abs() > 0.90]
    findings["correlations"] = {
        "top_positive": {k: float(v) for k, v in corr.nlargest(10).items()},
        "top_negative": {k: float(v) for k, v in corr.nsmallest(10).items()},
        "max_abs_correlation_with_target": float(corr.abs().max()),
        "redundant_pairs_over_0.90": redundant.to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# 3. relational behaviour
# ---------------------------------------------------------------------------

def plot_bureau_behaviour(cfg, train_ids: np.ndarray, labels: pd.Series,
                          target: str, figures_dir: Path) -> None:
    """Credit-bureau history. bureau.csv is 1.7M rows and loads comfortably at
    narrow dtypes; bureau_balance is not touched here."""
    cols = ["SK_ID_CURR", "CREDIT_ACTIVE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
            "DAYS_CREDIT", "CREDIT_DAY_OVERDUE"]
    bureau = read_table(table_path(cfg, "bureau"), usecols=cols)
    bureau = bureau[bureau["SK_ID_CURR"].isin(train_ids)]

    agg = bureau.groupby("SK_ID_CURR").agg(
        n_credits=("SK_ID_CURR", "size"),
        n_active=("CREDIT_ACTIVE", lambda s: (s == "Active").sum()),
        total_credit=("AMT_CREDIT_SUM", "sum"),
        total_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        max_overdue_days=("CREDIT_DAY_OVERDUE", "max"),
        most_recent=("DAYS_CREDIT", "max"),
    )
    del bureau
    gc.collect()

    agg = agg.join(labels, how="inner")
    agg["debt_to_credit"] = agg["total_debt"] / agg["total_credit"].replace(0, np.nan)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))

    n_band = agg["n_credits"].clip(upper=15)
    by_n = agg.assign(b=n_band).groupby("b", observed=True)[target].agg(["size", "mean"])
    by_n = by_n[by_n["size"] >= 200]
    axes[0].bar(by_n.index.astype(int).astype(str), by_n["mean"] * 100, color=PALETTE["neutral"])
    axes[0].axhline(labels.mean() * 100, ls="--", c="k", lw=1)
    axes[0].set_title("Default rate by number of bureau credits")
    axes[0].set_xlabel("credits (clipped at 15)")

    ratio = agg["debt_to_credit"].clip(0, 2).dropna()
    for label, value, colour in (("repaid", 0, PALETTE["good"]), ("default", 1, PALETTE["bad"])):
        axes[1].hist(ratio[agg[target] == value].dropna(), bins=50, density=True,
                     alpha=0.55, label=label, color=colour)
    axes[1].set_title("Bureau debt-to-credit ratio")
    axes[1].legend(fontsize=8)

    overdue = agg["max_overdue_days"] > 0
    axes[2].bar(["no overdue", "any overdue"],
                [agg.loc[~overdue, target].mean() * 100, agg.loc[overdue, target].mean() * 100],
                color=[PALETTE["good"], PALETTE["bad"]])
    axes[2].axhline(labels.mean() * 100, ls="--", c="k", lw=1)
    axes[2].set_title(f"Any bureau overdue ({overdue.mean():.1%} of applicants)")
    axes[2].set_ylabel("default rate %")

    # Applicants with no bureau record at all are a distinct population.
    has_bureau = pd.Series(labels.index.isin(agg.index), index=labels.index)
    axes[3].bar(["no bureau history", "has bureau history"],
                [labels[~has_bureau].mean() * 100, labels[has_bureau].mean() * 100],
                color=[PALETTE["bad"], PALETTE["good"]])
    axes[3].axhline(labels.mean() * 100, ls="--", c="k", lw=1)
    axes[3].set_title(f"Thin file ({(~has_bureau).mean():.1%} have no bureau record)")
    axes[3].set_ylabel("default rate %")
    save(fig, figures_dir, "08_bureau_behaviour.png")

    findings["bureau"] = {
        "applicants_with_history": int(len(agg)),
        "applicants_without_history_pct": float((~has_bureau).mean()),
        "default_rate_no_history": float(labels[~has_bureau].mean()),
        "default_rate_with_history": float(labels[has_bureau].mean()),
        "median_credits": float(agg["n_credits"].median()),
        "any_overdue_pct": float(overdue.mean()),
        "default_rate_any_overdue": float(agg.loc[overdue, target].mean()),
        "default_rate_no_overdue": float(agg.loc[~overdue, target].mean()),
        "median_debt_to_credit": float(agg["debt_to_credit"].median()),
    }
    del agg
    gc.collect()


def plot_payment_behaviour(cfg, train_ids: np.ndarray, labels: pd.Series,
                           target: str, figures_dir: Path) -> None:
    """Installment payment behaviour, computed by streaming.

    installments_payments is 13.6M rows and is never fully materialised. Two
    things are accumulated per chunk: a histogram of payment delay, and a
    per-applicant aggregate keyed on SK_ID_CURR.

    Note the aggregation groups by (SK_ID_PREV, NUM_INSTALMENT_NUMBER) FIRST.
    Validation showed 743,407 duplicate rows on that key: one scheduled
    installment settled by several partial payments. Computing a payment ratio
    row-by-row would treat a 2.79 top-up against a 14,713 installment as a
    catastrophic shortfall when the installment was in fact paid in full.
    """
    path = table_path(cfg, "installments_payments")
    cols = ["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER",
            "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]

    bins = np.arange(-60, 91, 3)
    hist = np.zeros(len(bins) - 1, dtype="int64")
    parts: list[pd.DataFrame] = []
    train_set = pd.Index(train_ids)

    for chunk in iter_chunks(path, chunk_size=2_000_000, usecols=cols):
        chunk = chunk[chunk["SK_ID_CURR"].isin(train_set)]
        if chunk.empty:
            continue

        # Collapse split payments to one row per scheduled installment.
        per_installment = chunk.groupby(
            ["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER"], observed=True
        ).agg(
            days_instalment=("DAYS_INSTALMENT", "first"),
            days_paid=("DAYS_ENTRY_PAYMENT", "max"),
            amt_instalment=("AMT_INSTALMENT", "first"),
            amt_paid=("AMT_PAYMENT", "sum"),
        ).reset_index()

        delay = per_installment["days_paid"] - per_installment["days_instalment"]
        hist += np.histogram(delay.dropna(), bins=bins)[0]

        per_installment["late"] = (delay > 0).astype("int8")
        per_installment["shortfall"] = (
            per_installment["amt_instalment"] - per_installment["amt_paid"]
        )
        per_installment["delay"] = delay
        parts.append(
            per_installment.groupby("SK_ID_CURR", observed=True).agg(
                n_instalments=("late", "size"),
                n_late=("late", "sum"),
                total_shortfall=("shortfall", "sum"),
                delay_sum=("delay", "sum"),
            )
        )
        del chunk, per_installment, delay
        gc.collect()

    stacked = pd.concat(parts)
    del parts
    gc.collect()
    agg = stacked.groupby(level=0).agg(
        n_instalments=("n_instalments", "sum"),
        n_late=("n_late", "sum"),
        total_shortfall=("total_shortfall", "sum"),
        delay_sum=("delay_sum", "sum"),
    )
    del stacked
    gc.collect()

    agg["late_share"] = agg["n_late"] / agg["n_instalments"]
    agg["mean_delay"] = agg["delay_sum"] / agg["n_instalments"]
    agg = agg.join(labels, how="inner")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    centres = (bins[:-1] + bins[1:]) / 2
    axes[0].bar(centres, hist, width=2.6, color=PALETTE["good"])
    axes[0].axvline(0, c="k", ls="--", lw=1)
    axes[0].set_title("Payment delay (days late, negative = early)")
    axes[0].set_xlabel("DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT")
    axes[0].set_yscale("log")

    band = pd.cut(agg["late_share"], [-0.001, 0, 0.05, 0.15, 0.3, 1.0])
    by_late = agg.assign(b=band).groupby("b", observed=True)[target].agg(["size", "mean"])
    axes[1].bar([str(i) for i in by_late.index], by_late["mean"] * 100, color=PALETTE["neutral"])
    axes[1].axhline(labels.mean() * 100, ls="--", c="k", lw=1)
    axes[1].set_title("Default rate by share of late installments")
    axes[1].tick_params(axis="x", rotation=30, labelsize=7)
    axes[1].set_ylabel("default rate %")

    underpaid = agg["total_shortfall"] > 1.0
    axes[2].bar(["paid in full", "any shortfall"],
                [agg.loc[~underpaid, target].mean() * 100, agg.loc[underpaid, target].mean() * 100],
                color=[PALETTE["good"], PALETTE["bad"]])
    axes[2].axhline(labels.mean() * 100, ls="--", c="k", lw=1)
    axes[2].set_title(f"Cumulative shortfall ({underpaid.mean():.1%} of applicants)")
    axes[2].set_ylabel("default rate %")
    save(fig, figures_dir, "09_payment_behaviour.png")

    findings["installments"] = {
        "applicants_with_history": int(len(agg)),
        "median_instalments": float(agg["n_instalments"].median()),
        "mean_late_share": float(agg["late_share"].mean()),
        "default_rate_by_late_share": {str(k): float(v) for k, v in by_late["mean"].items()},
        "any_shortfall_pct": float(underpaid.mean()),
        "default_rate_any_shortfall": float(agg.loc[underpaid, target].mean()),
        "default_rate_no_shortfall": float(agg.loc[~underpaid, target].mean()),
    }
    del agg
    gc.collect()


def main() -> int:
    cfg = load_config()
    set_seed(int(cfg["seed"]))
    target = cfg["data.target"]
    key = cfg["data.primary_key"]
    figures_dir = Path(cfg["paths.figures"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(Path(cfg["paths.processed"]) / "splits.parquet")
    train_ids = ids_for(splits, "train")
    logger.info("EDA restricted to the TRAIN split: %s applicants of %s total",
                f"{len(train_ids):,}", f"{len(splits):,}")

    with timed(logger, "loading application_train (train split only)"):
        app = read_table(table_path(cfg, "application_train"))
        app = app[app[key].isin(train_ids)].reset_index(drop=True)

    labels = pd.Series(app[target].to_numpy(), index=app[key].to_numpy(), name=target)

    with timed(logger, "target and missingness"):
        plot_target_and_missingness(app, target, figures_dir)
    with timed(logger, "external sources"):
        plot_external_sources(app, target, figures_dir)
    with timed(logger, "demographics and employment"):
        plot_demographics(app, target, figures_dir)
    with timed(logger, "money ratios"):
        plot_money_ratios(app, target, figures_dir)
    with timed(logger, "categoricals"):
        plot_categoricals(app, target, figures_dir)
    with timed(logger, "outliers"):
        plot_outliers(app, target, figures_dir)
    with timed(logger, "correlations"):
        plot_correlations(app, target, figures_dir)

    del app
    gc.collect()

    with timed(logger, "bureau behaviour"):
        plot_bureau_behaviour(cfg, train_ids, labels, target, figures_dir)
    with timed(logger, "payment behaviour (streamed)"):
        plot_payment_behaviour(cfg, train_ids, labels, target, figures_dir)

    findings["_policy"] = {
        "split_used": "train",
        "n_train": int(len(train_ids)),
        "note": "validation, calibration and test rows were never read by this script",
    }
    out = Path(cfg["paths.metrics"]) / "eda_findings.json"
    write_json(findings, out)
    logger.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
