"""Cleans the raw Adult census data and engineers a set of derived features.

Takes the raw adult.data / adult.test files, keeps all original columns, adds explicit *_was_missing flags instead of
silently dropping rows, and builds a small set of grouped/binned features (age_group, education_stage, workclass_group,
etc.) that are easier to filter and plot in Tableau than the raw categories.

Inputs:
    data/adult/adult.data
    data/adult/adult.test

Outputs (written to data/cleaned/):
    adult_clean.csv            - cleaned data, engineered features, no flags
    adult_clean_with_flags.csv - same, plus *_was_missing columns
    cleaning_summary.csv       - before/after missing + distinct counts
    schema.json                - column list with semantic types
    README.txt                 - short human-readable summary of the above

Usage:
    python3 code/cleaning.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "adult"
OUT_DIR = ROOT / "data" / "cleaned"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]

NUMERIC_COLS = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

# Grouping raw workclass/occupation/etc. categories down to something with
# fewer, more readable buckets for the dashboard charts. Mapping choices are
# roughly based on how similar the categories are in practice (e.g. both
# self-employment types get merged), not on any strict standard.
WORKCLASS_GROUPS = {
    "Private": "Private",
    "Self-emp-not-inc": "Self-employed",
    "Self-emp-inc": "Self-employed",
    "Federal-gov": "Government",
    "Local-gov": "Government",
    "State-gov": "Government",
    "Without-pay": "Other/Inactive",
    "Never-worked": "Other/Inactive",
}

MARITAL_GROUPS = {
    "Married-civ-spouse": "Married",
    "Married-AF-spouse": "Married",
    "Married-spouse-absent": "Married",
    "Never-married": "Not married",
    "Divorced": "Separated/Widowed/Divorced",
    "Separated": "Separated/Widowed/Divorced",
    "Widowed": "Separated/Widowed/Divorced",
}

OCCUPATION_GROUPS = {
    "Exec-managerial": "Professional/Managerial",
    "Prof-specialty": "Professional/Managerial",
    "Adm-clerical": "Administrative/Sales",
    "Sales": "Administrative/Sales",
    "Tech-support": "Administrative/Sales",
    "Craft-repair": "Skilled manual",
    "Machine-op-inspct": "Skilled manual",
    "Handlers-cleaners": "Skilled manual",
    "Transport-moving": "Skilled manual",
    "Farming-fishing": "Agriculture",
    "Other-service": "Service",
    "Priv-house-serv": "Service",
    "Protective-serv": "Protective/Government",
    "Armed-Forces": "Protective/Government",
}

# Grouped mostly by region, not income level - reused this grouping instead
# of a finer one since the country field is heavily skewed towards US anyway
COUNTRY_GROUPS = {
    "United-States": "US",
    "Canada": "North America (non-US)",
    "Outlying-US(Guam-USVI-etc)": "US Territories",
    "Puerto-Rico": "Latin America/Caribbean",
    "Cuba": "Latin America/Caribbean",
    "Jamaica": "Latin America/Caribbean",
    "Mexico": "Latin America/Caribbean",
    "Dominican-Republic": "Latin America/Caribbean",
    "Haiti": "Latin America/Caribbean",
    "Guatemala": "Latin America/Caribbean",
    "Honduras": "Latin America/Caribbean",
    "El-Salvador": "Latin America/Caribbean",
    "Nicaragua": "Latin America/Caribbean",
    "Columbia": "Latin America/Caribbean",
    "Ecuador": "Latin America/Caribbean",
    "Peru": "Latin America/Caribbean",
    "Trinadad&Tobago": "Latin America/Caribbean",
    "South": "Other/Unknown",
    "Hong": "Asia",
    "Cambodia": "Asia",
    "China": "Asia",
    "India": "Asia",
    "Iran": "Middle East / Asia",
    "Japan": "Asia",
    "Laos": "Asia",
    "Philippines": "Asia",
    "Taiwan": "Asia",
    "Thailand": "Asia",
    "Vietnam": "Asia",
    "England": "Europe",
    "Germany": "Europe",
    "Greece": "Europe",
    "France": "Europe",
    "Ireland": "Europe",
    "Italy": "Europe",
    "Poland": "Europe",
    "Portugal": "Europe",
    "Scotland": "Europe",
    "Hungary": "Europe",
    "Yugoslavia": "Europe",
    "Holand-Netherlands": "Europe",
}


def read_adult_file(path: Path) -> pd.DataFrame:
    """Reads one Adult dataset file and normalizes it into a clean dataframe.

    adult.test needs the python engine with comment="|" because of the stray header line at the top of that file -
    adult.data doesn't have that problem so it can use the faster C engine instead.

    Args:
        path: Path to an adult.data or adult.test file.

    Returns:
        A dataframe with standard column names, "?" values converted to NaN, numeric columns coerced to numeric dtype,
        and the trailing period stripped from income labels (only present in adult.test).
    """
    if path.name.endswith(".test"):
        df = pd.read_csv(
            path,
            header=None,
            names=COLS,
            sep=",",
            na_values=["?", " ?"],
            skipinitialspace=True,
            comment="|",
            engine="python",
        )  # type: ignore[call-arg]
    else:
        df = pd.read_csv(
            path,
            header=None,
            names=COLS,
            sep=",",
            na_values=["?", " ?"],
            skipinitialspace=True,
            comment=None,
            engine="c",
        )  # type: ignore[call-arg]

    for c in df.columns:
        if c not in NUMERIC_COLS:
            df[c] = df[c].astype("string").str.strip()

    df["income"] = df["income"].str.replace(r"\.$", "", regex=True)

    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df.dropna(how="all").reset_index(drop=True)


def load_raw_data() -> pd.DataFrame:
    """Loads and concatenates adult.data and adult.test into one dataframe.

    Returns:
        Combined raw dataframe (before any cleaning or feature engineering).

    Raises:
        FileNotFoundError: If neither source file is present in DATA_DIR.
    """
    files = []
    for name in ["adult.data", "adult.test"]:
        path = DATA_DIR / name
        if path.exists():
            files.append(path)
    if not files:
        raise FileNotFoundError(f"No Adult data files found in {DATA_DIR}")
    return pd.concat([read_adult_file(p) for p in files], ignore_index=True)


def _group_age(age: pd.Series) -> pd.Series:
    """Bins age into 6 groups of roughly working-life-stage width.

    Args:
        age: Numeric age column.

    Returns:
        Series of age group labels (18-24 through 65+).
    """
    bins = [0, 24, 34, 44, 54, 64, 200]
    labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    return pd.cut(age, bins=bins, labels=labels, right=True, include_lowest=True)


def _group_hours(hours: pd.Series) -> pd.Series:
    """Bins weekly hours worked into 5 groups centered on full-time (40h).

    Args:
        hours: Numeric hours-per-week column.

    Returns:
        Series of hours group labels (<20 through 51+).
    """
    bins = [0, 19, 34, 40, 50, 1000]
    labels = ["<20", "20-34", "35-40", "41-50", "51+"]
    return pd.cut(hours, bins=bins, labels=labels, right=True, include_lowest=True)


def _education_stage(education_num: pd.Series) -> pd.Series:
    """Maps the numeric education-num field to readable education stages.

    Args:
        education_num: Numeric education-num column (years of schooling equivalent, as coded in the original Adult dataset).

    Returns:
        Series of education stage labels, ordered from lowest to highest.
    """
    bins = [0, 6, 9, 12, 14, 20]
    labels = [
        "Primary or less",
        "Lower secondary",
        "Upper secondary",
        "Some college / associate",
        "Bachelor+",
    ]
    return pd.cut(education_num, bins=bins, labels=labels, right=True, include_lowest=True)


def _capital_activity(row: pd.Series) -> str:
    """Classifies a row's capital gain/loss activity into one of 4 buckets.

    Args:
        row: A single row (Series) with capital-gain and capital-loss.

    Returns:
        One of "gain_and_loss", "gain_only", "loss_only", or "none".
    """
    gain = row["capital-gain"] > 0
    loss = row["capital-loss"] > 0
    if gain and loss:
        return "gain_and_loss"
    if gain:
        return "gain_only"
    if loss:
        return "loss_only"
    return "none"


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans the raw dataframe and adds all engineered feature columns.

    Missing categorical values are kept visible as a "Missing" category rather than dropped, since dropping ~7% of rows
    felt like it would bias the later Bayesian and clustering steps more than just labelling it honestly. The
    *_was_missing flags preserve exactly which cells were originally empty, in case that's needed later.

    Args:
        df: Raw combined Adult dataframe (output of load_raw_data).

    Returns:
        Cleaned dataframe with row_id, engineered features, and *_was_missing flag columns appended.
    """
    cleaned = df.copy()
    cleaned.insert(0, "row_id", np.arange(1, len(cleaned) + 1))

    # capture missingness before it gets papered over by fillna below
    missing_flags = {f"{c}_was_missing": cleaned[c].isna() for c in COLS}

    for c in ["workclass", "education", "marital-status", "occupation", "relationship", "race", "sex",
              "native-country"]:
        cleaned[c] = cleaned[c].fillna("Missing").astype("string")

    cleaned["income"] = cleaned["income"].fillna("Missing").astype("string")
    cleaned["income_binary"] = cleaned["income"].map({"<=50K": 0, ">50K": 1})

    cleaned["age_group"] = _group_age(cleaned["age"])
    cleaned["hours_group"] = _group_hours(cleaned["hours-per-week"])
    cleaned["education_stage"] = _education_stage(cleaned["education-num"])
    cleaned["capital_activity"] = cleaned.apply(_capital_activity, axis=1)
    cleaned["has_capital_gain"] = cleaned["capital-gain"] > 0
    cleaned["has_capital_loss"] = cleaned["capital-loss"] > 0
    cleaned["log_fnlwgt"] = np.log1p(cleaned["fnlwgt"])
    cleaned["capital_net"] = cleaned["capital-gain"] - cleaned["capital-loss"]
    cleaned["workclass_group"] = cleaned["workclass"].map(WORKCLASS_GROUPS).fillna("Other/Unknown")
    cleaned["marital_status_group"] = cleaned["marital-status"].map(MARITAL_GROUPS).fillna("Other/Unknown")
    cleaned["occupation_group"] = cleaned["occupation"].map(OCCUPATION_GROUPS).fillna("Other/Unknown")
    cleaned["country_region"] = cleaned["native-country"].map(COUNTRY_GROUPS).fillna("Other/Unknown")
    cleaned["is_us_native"] = cleaned["native-country"].eq("United-States")
    cleaned["is_missing_income_label"] = cleaned["income"].eq("Missing")

    # give the ordinal fields an explicit order so Tableau/pandas sort them
    # correctly instead of alphabetically
    cleaned["age_group"] = pd.Categorical(
        cleaned["age_group"],
        categories=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
        ordered=True,
    )
    cleaned["hours_group"] = pd.Categorical(
        cleaned["hours_group"],
        categories=["<20", "20-34", "35-40", "41-50", "51+"],
        ordered=True,
    )
    cleaned["education_stage"] = pd.Categorical(
        cleaned["education_stage"],
        categories=[
            "Primary or less",
            "Lower secondary",
            "Upper secondary",
            "Some college / associate",
            "Bachelor+",
        ],
        ordered=True,
    )

    # Tableau filters on booleans a bit awkwardly, 0/1 ints are easier to work with
    for c in ["has_capital_gain", "has_capital_loss", "is_us_native", "is_missing_income_label"]:
        cleaned[c] = cleaned[c].astype(int)

    flags_df = pd.DataFrame(missing_flags)
    cleaned_with_flags = pd.concat([cleaned, flags_df], axis=1)

    return cleaned_with_flags


def build_schema(df: pd.DataFrame) -> list[dict]:
    """Builds a per-column schema listing semantic type, missing count, dtype.

    Args:
        df: The cleaned dataframe (with flags).

    Returns:
        A list of dicts, one per column, suitable for dumping to schema.json.
    """
    schema = []
    for c in df.columns:
        if c == "row_id":
            semantic = "identifier"
        elif c in NUMERIC_COLS or c in {"income_binary", "has_capital_gain", "has_capital_loss", "is_us_native",
                                        "is_missing_income_label", "capital_net", "log_fnlwgt"}:
            semantic = "numeric"
        elif c.endswith("_was_missing"):
            semantic = "flag"
        elif c in {"age_group", "hours_group", "education_stage"}:
            semantic = "ordinal categorical"
        else:
            semantic = "categorical"
        schema.append({
            "column": c,
            "semantic_type": semantic,
            "missing_count": int(df[c].isna().sum()),
            "dtype": str(df[c].dtype),
        })
    return schema


def summarize_cleaning(raw: pd.DataFrame, cleaned: pd.DataFrame) -> pd.DataFrame:
    """Compares missing/distinct value counts before and after cleaning.

    Args:
        raw: Dataframe before cleaning (output of load_raw_data).
        cleaned: Dataframe after cleaning (output of clean_and_engineer).

    Returns:
        A dataframe with one row per original column, showing
        missing_before/after and distinct_before/after counts.
    """
    rows = []
    for c in COLS:
        rows.append({
            "column": c,
            "missing_before": int(raw[c].isna().sum()) if c in raw.columns else np.nan,
            "missing_after": int(cleaned[c].isna().sum()) if c in cleaned.columns else np.nan,
            "distinct_before": int(raw[c].nunique(dropna=True)) if c in raw.columns else np.nan,
            "distinct_after": int(cleaned[c].nunique(dropna=True)) if c in cleaned.columns else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    """Runs the full cleaning pipeline and writes all outputs to data/cleaned/."""
    raw = load_raw_data()
    cleaned = clean_and_engineer(raw)

    cleaned_cols = [c for c in cleaned.columns if not c.endswith("_was_missing")]
    cleaned[cleaned_cols].to_csv(OUT_DIR / "adult_clean.csv", index=False)
    cleaned.to_csv(OUT_DIR / "adult_clean_with_flags.csv", index=False)

    summary = summarize_cleaning(raw, cleaned)
    summary.to_csv(OUT_DIR / "cleaning_summary.csv", index=False)

    schema = {
        "source_files": [str((DATA_DIR / "adult.data").name), str((DATA_DIR / "adult.test").name)],
        "row_count": int(len(cleaned)),
        "column_count": int(len(cleaned_cols)),
        "engineered_features": [
            "income_binary",
            "age_group",
            "hours_group",
            "education_stage",
            "capital_activity",
            "has_capital_gain",
            "has_capital_loss",
            "log_fnlwgt",
            "capital_net",
            "workclass_group",
            "marital_status_group",
            "occupation_group",
            "country_region",
            "is_us_native",
            "is_missing_income_label",
        ],
        "columns": build_schema(cleaned),
        "notes": [
            "Categorical missing values are retained as a visible 'Missing' category and flagged with *_was_missing columns.",
            "Numeric fields are left in numeric form; no mean/mode imputation is applied at this stage.",
            "The dataset preserves row_id for downstream linking in Tableau and dimensionality reduction outputs.",
        ],
    }
    with open(OUT_DIR / "schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)

    with open(OUT_DIR / "README.txt", "w", encoding="utf-8") as f:
        f.write("Adult cleaned dataset outputs\n")
        f.write("============================\n\n")
        f.write("Files:\n")
        f.write("- adult_clean.csv\n")
        f.write("- adult_clean_with_flags.csv\n")
        f.write("- cleaning_summary.csv\n")
        f.write("- schema.json\n")
        f.write("\nKey choices:\n")
        f.write("- Categorical missing values replaced by 'Missing'\n")
        f.write("- Engineered ordinal/categorical summary fields for dashboarding\n")
        f.write("- row_id preserved for joining projections and tooltips\n")

    print(f"Raw rows: {len(raw)}")
    print(f"Cleaned rows: {len(cleaned)}")
    print("Missing values after cleaning (raw variables):")
    print(cleaned[COLS].isna().sum().sort_values(ascending=False).head(10).to_string())
    print(f"Wrote cleaned outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
