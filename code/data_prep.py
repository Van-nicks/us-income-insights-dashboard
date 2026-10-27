"""Explores the raw Adult census files before any cleaning happens.

This is the first script in the pipeline. It just combines adult.data and adult.test into one dataframe and writes out
a handful of summary CSVs so I can see what I'm actually working with (missing values, variable types, distributions)
before deciding how to clean and engineer features later.

Outputs (written to data/summary/):
    variable_types.csv   - semantic type + missingness per column
    missingness.csv      - missing count/fraction for every column
    numeric_summary.csv  - describe() output for the numeric fields
    freq_<var>.csv        - value counts for the main categorical fields
    sample_rows.csv       - first 200 rows, for sanity-checking
    eda_summary.txt       - plain-text recap of the above

Usage:
    python3 code/data_prep.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "adult"
OUT_DIR = ROOT / "data" / "summary"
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


def read_table(path: Path) -> pd.DataFrame:
    """Loads one Adult file (.data or .test) into a normalized dataframe.

    The two source files aren't quite identical - adult.test has a stray comment line at the top, and its income labels
    end with a trailing full stop ("<=50K." instead of "<=50K"). Both quirks get handled here so the two files can be
    safely concatenated later without a mismatch.

    Args:
        path: Path to an adult.data or adult.test file.

    Returns:
        A dataframe with the standard Adult column names, numeric columns coerced to numeric dtype, and "?" placeholders
        converted to NaN.
    """
    comment = "|" if path.name.endswith(".test") else None
    df = pd.read_csv(
        path,
        header=None,
        names=COLS,
        na_values=["?", " ?"],
        skipinitialspace=True,
        comment=comment,
        engine="python" if comment else "c",
    )

    for c in df.columns:
        if c not in NUMERIC_COLS:
            df[c] = df[c].astype("string").str.strip()

    # adult.test labels end in a period, adult.data doesn't - strip it so
    # both files agree once concatenated
    df["income"] = df["income"].str.replace(r"\.$", "", regex=True)

    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(how="all").reset_index(drop=True)
    return df


def find_source_files() -> list[Path]:
    """Locates whichever Adult source files are present in DATA_DIR.

    Being a bit defensive here since the UCI download sometimes gets renamed or re-extracted differently depending on
    how it was fetched, so this checks a few known filenames first and then falls back to a glob for anything ending
    in .data or .test.

    Returns:
        A list of paths to the discovered source files. Empty if none found.
    """
    files = []
    for name in ["adult.data", "adult.test", "adult.csv", "adult.data.csv"]:
        p = DATA_DIR / name
        if p.exists():
            files.append(p)
    for p in DATA_DIR.glob("*.data"):
        if p not in files:
            files.append(p)
    for p in DATA_DIR.glob("*.test"):
        if p not in files:
            files.append(p)
    return files


def build_variable_type_table(df: pd.DataFrame) -> pd.DataFrame:
    """Builds a per-column summary of semantic type and missingness.

    Used mainly for the report and to decide which fields need imputation in the next stage of the pipeline (cleaning.py).

    Args:
        df: The combined Adult dataframe, including row_id.

    Returns:
        A dataframe with one row per column: semantic_type, unique_count, missing_count, and missing_fraction.
    """
    var_rows = []
    for c in df.columns:
        col = df[c]
        n_unique = int(col.nunique(dropna=True))
        n_missing = int(col.isna().sum())
        prop_missing = float(n_missing) / len(df)
        if c == "row_id":
            sem = 'identifier'
        elif c in NUMERIC_COLS:
            sem = 'continuous'
        else:
            sem = 'categorical'
        var_rows.append({
            'variable': c,
            'semantic_type': sem,
            'unique_count': n_unique,
            'missing_count': n_missing,
            'missing_fraction': prop_missing,
        })
    return pd.DataFrame(var_rows)


def save_histograms(df: pd.DataFrame, num_cols: list[str], plot_dir: Path) -> None:
    """Saves a histogram PNG for each numeric column.

    Args:
        df: The combined Adult dataframe.
        num_cols: Numeric column names to plot.
        plot_dir: Directory to write the PNG files into. Created if missing.
    """
    plot_dir.mkdir(parents=True, exist_ok=True)
    for c in num_cols:
        plt.figure(figsize=(6.0, 4.0))
        df[c].dropna().hist(bins=40)
        plt.title(f"Histogram: {c}")
        plt.xlabel(c)
        plt.ylabel('count')
        plt.tight_layout()
        plt.savefig(plot_dir / f'{c}_hist.png')
        plt.close()


def main() -> None:
    """Runs the full EDA pass and writes all summary outputs to data/summary/."""
    files = find_source_files()

    if not files:
        print(f"No data files found in {DATA_DIR}. Expected adult.data or adult.test.\nFiles present:")
        for p in DATA_DIR.iterdir():
            print(" ", p.name)
        sys.exit(1)

    print("Reading files:")
    for f in files:
        print(" -", f.name)

    dfs = [read_table(p) for p in files]
    df = pd.concat(dfs, ignore_index=True)

    # row_id gets used everywhere downstream (cleaning, projections,
    # Bayesian outputs) to join everything back together, so it needs to
    # be assigned right here before anything else touches the dataframe
    df.insert(0, 'row_id', np.arange(1, len(df) + 1))

    var_df = build_variable_type_table(df)
    var_df.to_csv(OUT_DIR / 'variable_types.csv', index=False)

    miss = df.isna().sum().rename('missing_count').to_frame()
    miss['missing_fraction'] = miss['missing_count'] / len(df)
    miss.to_csv(OUT_DIR / 'missingness.csv')

    num_cols = [c for c in NUMERIC_COLS if c in df.columns]
    if num_cols:
        num_summary = df[num_cols].describe().transpose()
        num_summary.to_csv(OUT_DIR / 'numeric_summary.csv')

    # these are the categorical fields most likely to matter for income -
    # could probably add relationship/race breakdowns by region too at some
    # point but didn't need it for the dashboard
    cat_vars = ['education', 'workclass', 'occupation', 'native-country', 'relationship', 'race', 'sex',
                'marital-status']
    for v in cat_vars:
        if v in df.columns:
            freq = df[v].value_counts(dropna=False).rename_axis(v).reset_index(name='count')
            freq.to_csv(OUT_DIR / f'freq_{v.replace("/", "_")}.csv', index=False)

    sample = df.head(200)
    sample.to_csv(OUT_DIR / 'sample_rows.csv', index=False)

    # flag columns record which cells were originally missing, before any
    # imputation happens in the cleaning/Bayesian steps - kept separate from
    # the cleaned dataset since this is really an EDA artifact, not the
    # dataset the model actually trains on
    imputed_flags = {f"{c}_was_missing": df[c].isna() for c in df.columns}
    flags_df = pd.DataFrame(imputed_flags)
    out_clean = pd.concat([df, flags_df], axis=1)
    out_clean.to_csv(OUT_DIR / 'adult_combined_with_flags.csv', index=False)

    save_histograms(df, num_cols, OUT_DIR / 'plots')

    with open(OUT_DIR / 'eda_summary.txt', 'w') as f:
        f.write(f"Rows combined: {len(df)}\n")
        f.write("Top missing columns:\n")
        top_missing = miss.sort_values('missing_count', ascending=False).head(10)
        for idx, row in top_missing.iterrows():
            f.write(f" - {idx}: {int(row['missing_count'])} ({row['missing_fraction']:.3f})\n")
        f.write('\nNumeric columns summary saved to numeric_summary.csv\n')
        f.write('Frequency tables saved for: ' + ', '.join([v for v in cat_vars if v in df.columns]) + '\n')

    print('Wrote outputs to', OUT_DIR)


if __name__ == '__main__':
    main()
