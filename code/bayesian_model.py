"""Bayesian modelling for the Adult dataset.

Two separate things happen here, both using simple conjugate models so I didn't need to pull in PyMC/Stan for something
this scale of problem can handle with closed-form updates:

1. Missing categorical fields (workclass, occupation, native-country) get
   imputed with a hierarchical Dirichlet-multinomial model instead of just
   filling with the mode. Each missing cell's predicted distribution blends
   its own subgroup counts with an overall prior, controlled by a
   shrinkage parameter (tau) chosen via holdout validation.
2. Income probability (>50K) by subgroup gets estimated with a
   Beta-Binomial model, giving proper credible intervals instead of just a
   raw percentage - this is what feeds the "how confident are we"
   dashboard later.

Outputs (written to data/bayes/):
    adult_bayes_imputed.csv          - cleaned data with imputed values filled in
    bayesian_imputation_summary.csv  - holdout accuracy/log-prob per target field
    bayesian_holdout_predictions.csv - row-level holdout predictions
    bayesian_income_intervals.csv    - posterior mean + 95% credible interval per subgroup
    bayesian_tau_grid_search.csv     - tau values tried and their validation scores
    bayesian_model_metadata.json     - model config, chosen tau, prior settings
    plots/                           - validation and credible interval charts
    README.txt

Usage:
    python3 code/bayesian_model.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, cast

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cleaned"
OUT_DIR = ROOT / "data" / "bayes"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
RNG = np.random.default_rng(SEED)

# predictors chosen mostly by intuition (things that plausibly correlate
# with workclass/occupation/country) rather than any formal feature
# selection - tau_grid ranges were picked by eyeballing how big each
# field's category counts were, native-country needed a wider range since
# it has more sparse categories
TARGET_CONFIG = {
    "workclass": {
        "flag": "workclass_was_missing",
        "predictors": [
            "age_group",
            "education_stage",
            "hours_group",
            "marital_status_group",
            "relationship",
            "race",
            "sex",
            "capital_activity",
            "country_region",
            "occupation_group",
            "income_binary",
        ],
        "tau_grid": [5, 10, 20, 40, 80],
    },
    "occupation": {
        "flag": "occupation_was_missing",
        "predictors": [
            "age_group",
            "education_stage",
            "hours_group",
            "marital_status_group",
            "relationship",
            "race",
            "sex",
            "capital_activity",
            "country_region",
            "workclass_group",
            "income_binary",
        ],
        "tau_grid": [5, 10, 20, 40, 80],
    },
    "native-country": {
        "flag": "native-country_was_missing",
        "predictors": [
            "age_group",
            "education_stage",
            "hours_group",
            "marital_status_group",
            "relationship",
            "race",
            "sex",
            "capital_activity",
            "workclass_group",
            "occupation_group",
            "income_binary",
        ],
        "tau_grid": [10, 20, 40, 80, 120],
    },
}


@dataclass
class DirichletImputationModel:
    """Holds a fitted Dirichlet-multinomial imputation model for one field.

    Attributes:
        target: Name of the categorical column being imputed.
        predictors: Columns used to build the conditioning cells.
        categories: Ordered list of possible category values.
        tau: Shrinkage strength pulling cell-level estimates toward the
            global distribution - higher tau means more shrinkage, which
            matters most for cells with few observed rows.
        global_probs: Overall category distribution across all training rows.
        cell_probs: Posterior category distribution per predictor combination.
        cell_sizes: Number of training rows observed in each predictor cell.
    """

    target: str
    predictors: list[str]
    categories: list[str]
    tau: float
    global_probs: pd.Series
    cell_probs: pd.DataFrame
    cell_sizes: pd.Series


def _normalize_series(series: pd.Series) -> pd.Series:
    """Coerces a column to string, filling NaN with the literal "Missing".

    Args:
        series: Any pandas Series, typically an object-dtype column.

    Returns:
        A string-typed series with missing values replaced by "Missing".
    """
    return series.astype("string").fillna("Missing").str.strip()


def _make_key(df: pd.DataFrame, predictors: Iterable[str]) -> pd.Series:
    """Concatenates predictor columns into a single string key per row.

    This key defines the "cell" each row belongs to for the hierarchical
    model - rows with the same predictor combination share a cell.

    Args:
        df: Dataframe containing the predictor columns.
        predictors: Column names to combine into the key.

    Returns:
        A series of "||"-joined string keys, one per row.
    """
    cols = [df[c].astype("string").fillna("Missing") for c in predictors]
    key = cols[0]
    for col in cols[1:]:
        key = key + " || " + col
    return key


def _load_data() -> pd.DataFrame:
    """Loads the cleaned Adult dataset produced by cleaning.py.

    Returns:
        The cleaned dataframe with all object columns normalized via
        _normalize_series.

    Raises:
        FileNotFoundError: If adult_clean_with_flags.csv doesn't exist yet
            (cleaning.py needs to run first).
    """
    path = DATA_DIR / "adult_clean_with_flags.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing cleaned input: {path}")
    df = pd.read_csv(path)
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = _normalize_series(df[c])
    return df


def _missing_count(df: pd.DataFrame, flag_col: str) -> int:
    """Counts rows flagged as missing for a given field.

    Args:
        df: Dataframe containing the flag column.
        flag_col: Name of the *_was_missing boolean column.

    Returns:
        Count of True values in flag_col, or 0 if the column isn't present.
    """
    return int(df[flag_col].fillna(False).astype(bool).sum()) if flag_col in df.columns else 0


def _observed_rows(df: pd.DataFrame, target: str, flag_col: str) -> pd.DataFrame:
    """Filters to rows where the target field actually has a real value.

    Args:
        df: Full dataframe.
        target: Column name being modelled (e.g. "workclass").
        flag_col: Corresponding *_was_missing flag column.

    Returns:
        Rows where the field wasn't flagged missing and isn't the literal
        "Missing" placeholder - i.e. rows usable for training/validation.
    """
    observed = df.loc[~df[flag_col].fillna(False).astype(bool)].copy()
    observed = observed.loc[observed[target].notna()]
    observed = observed.loc[observed[target] != "Missing"].copy()
    return observed


def _category_order(series: pd.Series) -> list[str]:
    """Orders category labels by frequency, most common first.

    Args:
        series: Categorical column to summarize.

    Returns:
        List of category labels sorted from most to least frequent.
    """
    counts = series.value_counts(dropna=True)
    return counts.index.astype(str).tolist()


def _stratified_holdout_mask(df: pd.DataFrame, target: str, frac: float = 0.10, seed: int = SEED) -> pd.Series:
    """Builds a holdout mask that samples a fixed fraction from each category.

    Plain random sampling risked leaving rare categories with zero holdout
    rows, which would make the validation score for those categories
    meaningless - stratifying by target category avoids that.

    Args:
        df: Dataframe to split.
        target: Column to stratify the holdout split by.
        frac: Fraction of each category's rows to hold out.
        seed: Random seed for reproducibility.

    Returns:
        Boolean series, True for rows selected as holdout.
    """
    mask = pd.Series(False, index=df.index)
    rng = np.random.default_rng(seed)
    for cat, idx in df.groupby(target).groups.items():
        idx = pd.Index(idx)
        n = len(idx)
        if n <= 1:
            continue
        holdout_n = int(round(n * frac))
        holdout_n = max(1, holdout_n)
        holdout_n = min(holdout_n, n - 1)
        chosen = rng.choice(idx.to_numpy(), size=holdout_n, replace=False)
        mask.loc[chosen] = True
    return mask


def _fit_dirichlet_model(train: pd.DataFrame, target: str, predictors: list[str], tau: float,
                         all_categories: list[str]) -> DirichletImputationModel:
    """Fits a Dirichlet-multinomial model with global-prior shrinkage.

    Each predictor-combination "cell" gets its own posterior category distribution, computed as:
    cell counts + tau * global_probs, then normalized. Small tau means each cell relies mostly on its own data; large
    tau pulls sparse cells back toward the global distribution.

    Args:
        train: Training rows (already restricted to observed target values).
        target: Column being modelled.
        predictors: Columns defining the conditioning cells.
        tau: Shrinkage strength.
        all_categories: Full list of possible target category values.

    Returns:
        A fitted DirichletImputationModel.
    """
    global_counts = train[target].value_counts().reindex(all_categories, fill_value=0).astype(float)
    alpha0 = 0.5
    global_probs = (global_counts + alpha0) / (global_counts.sum() + alpha0 * len(all_categories))
    key = _make_key(train, predictors)
    cell_counts = pd.crosstab(key, train[target]).reindex(columns=all_categories, fill_value=0).astype(float)
    posterior = cell_counts.add(tau * global_probs, axis=1)
    cell_probs = posterior.div(posterior.sum(axis=1), axis=0)
    cell_sizes = cell_counts.sum(axis=1).astype(int)
    return DirichletImputationModel(
        target=target,
        predictors=predictors,
        categories=all_categories,
        tau=tau,
        global_probs=global_probs,
        cell_probs=cell_probs,
        cell_sizes=cell_sizes,
    )


def _predict_proba(model: DirichletImputationModel, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Looks up the predicted category distribution for a set of rows.

    Rows whose predictor combination was never seen during training fall back to the global distribution rather than
    producing NaN.

    Args:
        model: Fitted DirichletImputationModel.
        rows: Rows to predict for.

    Returns:
        A tuple of (predicted probability dataframe, cell size series),
        both indexed the same as `rows`.
    """
    keys = _make_key(rows, model.predictors)
    pred = model.cell_probs.reindex(keys)
    pred = pred[model.categories].copy()
    pred = pred.fillna(model.global_probs)
    sizes = model.cell_sizes.reindex(keys).fillna(0).astype(int)
    return pred, sizes


def _score_rows(model: DirichletImputationModel, rows: pd.DataFrame, true_col: str, target_name: str) -> pd.DataFrame:
    """Scores model predictions against known true values.

    Args:
        model: Fitted DirichletImputationModel.
        rows: Rows with a known true value to compare against.
        true_col: Column holding the true category value.
        target_name: Label to record in the output ("target" column).

    Returns:
        Per-row dataframe with predicted/true values, predicted probability of the true class, entropy of the predicted
        distribution, and the top-3 most likely categories.
    """
    probs, sizes = _predict_proba(model, rows)
    probs_np = probs.to_numpy()
    cat_to_idx = {c: i for i, c in enumerate(model.categories)}
    true_idx = rows[true_col].astype(str).map(cat_to_idx)
    pred_idx = probs_np.argmax(axis=1)
    out = rows[["row_id"]].copy()
    out["target"] = target_name
    out["true_value"] = rows[true_col].astype(str).values
    out["predicted_value"] = pd.Series([model.categories[i] for i in pred_idx], index=rows.index)
    out["predicted_prob"] = probs_np[np.arange(len(rows)), pred_idx]
    out["true_prob"] = probs_np[np.arange(len(rows)), true_idx.to_numpy(dtype=int)]
    out["log_prob_true"] = np.log(np.clip(out["true_prob"].to_numpy(), 1e-12, 1.0))
    out["entropy"] = -np.sum(np.clip(probs_np, 1e-12, 1.0) * np.log(np.clip(probs_np, 1e-12, 1.0)), axis=1)
    out["cell_size"] = sizes.values
    out["top3"] = [", ".join(np.array(model.categories)[row.argsort()[-3:][::-1]]) for row in probs_np]
    return out


def _select_tau(train: pd.DataFrame, validation: pd.DataFrame, target: str, predictors: list[str],
                categories: list[str], tau_grid: list[float]) -> tuple[float, pd.DataFrame]:
    """Picks the best tau by comparing validation log-probability across a grid.

    Went with mean log-probability of the true class as the selection metric rather than raw accuracy, since accuracy
    doesn't reward the model for being well-calibrated when it's uncertain.

    Args:
        train: Training rows.
        validation: Held-out rows used to score each candidate tau.
        target: Column being modelled.
        predictors: Columns defining the conditioning cells.
        categories: Full list of possible target category values.
        tau_grid: Candidate tau values to try.

    Returns:
        Tuple of (best tau value, dataframe of scores for every tau tried).
    """
    rows = []
    best_tau = tau_grid[0]
    best_score = -np.inf
    best_model = None
    for tau in tau_grid:
        model = _fit_dirichlet_model(train, target, predictors, tau, categories)
        scored = _score_rows(model, validation, target, target)
        mean_log_prob = float(scored["log_prob_true"].mean())
        accuracy = float((scored["true_value"] == scored["predicted_value"]).mean())
        mean_entropy = float(scored["entropy"].mean())
        rows.append(
            {
                "target": target,
                "tau": tau,
                "validation_rows": len(validation),
                "mean_log_prob": mean_log_prob,
                "accuracy": accuracy,
                "mean_entropy": mean_entropy,
            }
        )
        if mean_log_prob > best_score:
            best_score = mean_log_prob
            best_tau = tau
            best_model = model
    assert best_model is not None
    return best_tau, pd.DataFrame(rows)


def _impute_missing(model: DirichletImputationModel, df: pd.DataFrame, target: str, flag_col: str) -> tuple[
    pd.DataFrame, pd.DataFrame]:
    """Fills in missing values for one target field using the fitted model.

    Samples from the posterior distribution rather than always taking the mode, so the imputed dataset doesn't
    artificially inflate the most common category - the mode is still recorded separately in case that's preferred later.

    Args:
        model: Fitted DirichletImputationModel for this target.
        df: Full dataframe (with missing values still present for this
            target).
        target: Column being imputed.
        flag_col: Corresponding *_was_missing flag column.

    Returns:
        Tuple of (per-row imputation detail dataframe, updated full dataframe with missing values filled in and
        *_bayes_* columns added).
    """
    missing = df.loc[df[flag_col].fillna(False).astype(bool)].copy()
    if missing.empty:
        return pd.DataFrame(
            columns=["row_id", "target", "imputed_value", "imputed_prob", "posterior_entropy", "cell_size", "tau"]), df
    probs, sizes = _predict_proba(model, missing)
    probs_np = probs.to_numpy()
    sampled_idx = [RNG.choice(len(model.categories), p=row) for row in probs_np]
    mode_idx = probs_np.argmax(axis=1)
    miss_out = missing[["row_id"]].copy()
    miss_out["target"] = target
    miss_out["imputed_value"] = [model.categories[i] for i in sampled_idx]
    miss_out["mode_value"] = [model.categories[i] for i in mode_idx]
    miss_out["mode_prob"] = probs_np[np.arange(len(missing)), mode_idx]
    miss_out["imputed_prob"] = probs_np[np.arange(len(missing)), sampled_idx]
    miss_out["posterior_entropy"] = -np.sum(np.clip(probs_np, 1e-12, 1.0) * np.log(np.clip(probs_np, 1e-12, 1.0)),
                                            axis=1)
    miss_out["cell_size"] = sizes.values
    miss_out["tau"] = model.tau
    updated = df.copy()
    updated.loc[updated[flag_col].fillna(False).astype(bool), target] = miss_out.set_index("row_id").loc[
        updated.loc[updated[flag_col].fillna(False).astype(bool), "row_id"].values, "imputed_value"].values
    updated[f"{target}_bayes_imputed"] = False
    updated.loc[updated[flag_col].fillna(False).astype(bool), f"{target}_bayes_imputed"] = True
    updated[f"{target}_bayes_imputed_prob"] = np.nan
    updated.loc[updated[flag_col].fillna(False).astype(bool), f"{target}_bayes_imputed_prob"] = miss_out[
        "imputed_prob"].values
    updated[f"{target}_bayes_mode_prob"] = np.nan
    updated.loc[updated[flag_col].fillna(False).astype(bool), f"{target}_bayes_mode_prob"] = miss_out[
        "mode_prob"].values
    updated[f"{target}_bayes_entropy"] = np.nan
    updated.loc[updated[flag_col].fillna(False).astype(bool), f"{target}_bayes_entropy"] = miss_out[
        "posterior_entropy"].values
    return miss_out, updated


def _fit_income_beta_binomial(df: pd.DataFrame, group_cols: list[str], group_name: str,
                              min_n: int = 30) -> pd.DataFrame:
    """Estimates P(income > 50K) with a credible interval for each subgroup.

    Uses a Beta(0.5, 0.5) Jeffreys prior, which is a reasonable weakly-informative default for a binomial proportion and
    avoids the prior dominating even for smaller subgroups. Groups smaller than min_n get dropped rather than reported,
    since their intervals would be too wide to be useful anyway.

    Args:
        df: Dataframe with an income_binary column.
        group_cols: Columns to group by (e.g. ["workclass_group"]).
        group_name: Label to record in the output ("grouping" column).
        min_n: Minimum group size required to report a result.

    Returns:
        Dataframe with one row per subgroup: n, successes/failures, posterior mean, 95% credible interval, and posterior SD.
    """
    work = df.copy()
    for c in group_cols:
        work[c] = work[c].astype("string").fillna("Missing")
    grouped = work.groupby(group_cols, dropna=False)
    rows = []
    for keys, g in grouped:
        n = len(g)
        if n < min_n:
            continue
        successes = int(g["income_binary"].sum())
        failures = int(n - successes)
        a_post = 0.5 + successes
        b_post = 0.5 + failures
        samples = RNG.beta(a_post, b_post, size=20000)
        row = {
            "grouping": group_name,
            "n": n,
            "successes": successes,
            "failures": failures,
            "posterior_mean": float(samples.mean()),
            "ci_low": float(np.quantile(samples, 0.025)),
            "ci_high": float(np.quantile(samples, 0.975)),
            "posterior_sd": float(samples.std(ddof=1)),
        }
        if isinstance(keys, tuple):
            for c, value in zip(group_cols, keys):
                row[c] = value
        else:
            row[group_cols[0]] = str(keys)
        row["subgroup"] = " | ".join(str(row[c]) for c in group_cols)
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["grouping", "posterior_mean"], ascending=[True, False]).reset_index(drop=True)
    return out


def _plot_holdout_summary(summary_df: pd.DataFrame) -> None:
    """Saves a bar chart comparing holdout accuracy and log-prob per target.

    Args:
        summary_df: Output of the per-target holdout scoring loop in main().
    """
    if summary_df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(summary_df))
    ax.bar(x - 0.15, summary_df["validation_accuracy"], width=0.3, label="Holdout accuracy")
    ax.bar(x + 0.15, summary_df["validation_mean_log_prob"], width=0.3, label="Mean log prob")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["target"], rotation=0)
    ax.set_ylabel("Score")
    ax.set_title("Bayesian categorical imputation validation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "imputation_validation_summary.png", dpi=180)
    plt.close(fig)


def _plot_income_intervals(intervals: pd.DataFrame) -> None:
    """Saves one credible-interval chart per grouping (top 12 by sample size).

    Capped at the top 12 subgroups by size mainly so the x-axis stays readable - the smallest subgroups tend to have the
    widest, least informative intervals anyway.

    Args:
        intervals: Output of _fit_income_beta_binomial, possibly concatenated across multiple groupings.
    """
    if intervals.empty:
        return
    for grouping, group_df in intervals.groupby("grouping"):
        grouping_name = str(grouping)
        top = group_df.sort_values("n", ascending=False).head(12).copy()
        fig, ax = plt.subplots(figsize=(11, 5.5))
        x = np.arange(len(top))
        y = top["posterior_mean"].to_numpy()
        yerr = np.vstack([y - top["ci_low"].to_numpy(), top["ci_high"].to_numpy() - y])
        ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=4)
        ax.set_xticks(x)
        if "subgroup" in top.columns:
            ax.set_xticklabels(top["subgroup"], rotation=35, ha="right")
        else:
            ax.set_xticklabels([str(i) for i in x], rotation=35, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Posterior P(income > 50K)")
        ax.set_title(f"Bayesian income proportions: {grouping_name}")
        fig.tight_layout()
        safe = grouping_name.replace(" ", "_").replace("×", "x").replace("/", "_")
        fig.savefig(PLOT_DIR / f"income_intervals_{safe}.png", dpi=180)
        plt.close(fig)


def _write_readme() -> None:
    """Writes a short plain-text summary of outputs and method to data/bayes/."""
    with open(OUT_DIR / "README.txt", "w", encoding="utf-8") as f:
        f.write("Bayesian modelling outputs\n")
        f.write("===========================\n\n")
        f.write("Files:\n")
        f.write("- adult_bayes_imputed.csv\n")
        f.write("- bayesian_imputation_summary.csv\n")
        f.write("- bayesian_holdout_predictions.csv\n")
        f.write("- bayesian_income_intervals.csv\n")
        f.write("- bayesian_model_metadata.json\n")
        f.write("- plots/\n\n")
        f.write("Method:\n")
        f.write("- Hierarchical Dirichlet-multinomial imputation for categorical missing fields\n")
        f.write("- Beta-Binomial credible intervals for income proportions by subgroup\n")
        f.write("- Fixed random seed for reproducibility\n")


def main() -> None:
    """Runs the full Bayesian pipeline: imputation, then income intervals."""
    df = _load_data()

    model_summaries = []
    holdout_scores = []
    holdout_predictions = []
    imputed_df = df.copy()
    model_metadata = {"seed": SEED, "targets": {}, "income_groups": {}}

    for target_raw, cfg in TARGET_CONFIG.items():
        target = str(target_raw)
        flag_col = str(cast(Any, cfg["flag"]))
        predictors = [str(c) for c in cast(list[Any], cfg["predictors"])]
        tau_grid = [float(t) for t in cast(list[Any], cfg["tau_grid"])]
        observed = _observed_rows(df, target, flag_col)
        if observed.empty:
            continue
        categories = _category_order(observed[target])
        holdout_mask = _stratified_holdout_mask(observed, target, frac=0.10, seed=SEED)
        train = observed.loc[~holdout_mask].copy()
        validation = observed.loc[holdout_mask].copy()
        best_tau, tau_grid_scores = _select_tau(train, validation, target, predictors, categories, tau_grid)
        final_model = _fit_dirichlet_model(observed, target, predictors, best_tau, categories)

        validation_scored = _score_rows(final_model, validation, target, target)
        holdout_predictions.append(validation_scored)

        miss_out, imputed_df = _impute_missing(final_model, imputed_df, target, flag_col)
        holdout_scores.append(
            {
                "target": target,
                "observed_nonmissing": int(len(observed)),
                "missing_count": _missing_count(df, flag_col),
                "validation_rows": int(len(validation)),
                "best_tau": float(best_tau),
                "validation_accuracy": float(
                    (validation_scored["true_value"] == validation_scored["predicted_value"]).mean()),
                "validation_mean_log_prob": float(validation_scored["log_prob_true"].mean()),
                "validation_mean_entropy": float(validation_scored["entropy"].mean()),
                "validation_mean_cell_size": float(validation_scored["cell_size"].mean()),
                "top_category": categories[0] if categories else None,
                "top_category_share": float(observed[target].value_counts(normalize=True).iloc[0]),
            }
        )
        model_summaries.append(tau_grid_scores)
        model_metadata["targets"][target] = {
            "flag": flag_col,
            "predictors": predictors,
            "categories": categories,
            "best_tau": best_tau,
            "tau_grid": tau_grid,
            "missing_count": _missing_count(df, flag_col),
        }

    holdout_predictions_df = pd.concat(holdout_predictions,
                                       ignore_index=True) if holdout_predictions else pd.DataFrame()
    summary_df = pd.DataFrame(holdout_scores)
    tau_df = pd.concat(model_summaries, ignore_index=True) if model_summaries else pd.DataFrame()

    # income-by-subgroup credible intervals - three groupings chosen to
    # match what ended up in the Tableau dashboard (education x sex was the
    # most interesting cut, the other two are single-dimension for simplicity)
    income_df = df.copy()
    income_df["education_stage"] = income_df["education_stage"].astype("string").fillna("Missing")
    income_df["sex"] = income_df["sex"].astype("string").fillna("Missing")
    income_df["workclass_group"] = income_df["workclass_group"].astype("string").fillna("Missing")
    income_df["occupation_group"] = income_df["occupation_group"].astype("string").fillna("Missing")

    intervals_a = _fit_income_beta_binomial(income_df, ["education_stage", "sex"], "education_stage × sex", min_n=40)
    intervals_b = _fit_income_beta_binomial(income_df, ["workclass_group"], "workclass_group", min_n=40)
    intervals_c = _fit_income_beta_binomial(income_df, ["occupation_group"], "occupation_group", min_n=40)
    income_intervals = pd.concat([intervals_a, intervals_b, intervals_c], ignore_index=True)
    model_metadata["income_groups"] = {
        "groupings": ["education_stage × sex", "workclass_group", "occupation_group"],
        "prior": "Beta(0.5, 0.5) Jeffreys prior",
        "samples": 20000,
    }

    imputed_df.to_csv(OUT_DIR / "adult_bayes_imputed.csv", index=False)
    summary_df.to_csv(OUT_DIR / "bayesian_imputation_summary.csv", index=False)
    holdout_predictions_df.to_csv(OUT_DIR / "bayesian_holdout_predictions.csv", index=False)
    income_intervals.to_csv(OUT_DIR / "bayesian_income_intervals.csv", index=False)
    tau_df.to_csv(OUT_DIR / "bayesian_tau_grid_search.csv", index=False)

    with open(OUT_DIR / "bayesian_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)

    _plot_holdout_summary(summary_df)
    _plot_income_intervals(income_intervals)
    _write_readme()

    print(f"Rows loaded: {len(df)}")
    print("Bayesian imputation summary:")
    print(summary_df.to_string(index=False))
    print(f"Wrote Bayesian outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
