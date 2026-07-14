#!/usr/bin/env python3
"""Data preparation and exploratory summary for the Adult dataset.

Produces CSV summaries in `data/summary/`:
- variable_types.csv
- missingness.csv
- numeric_summary.csv
- freq_<var>.csv for selected categorical variables
- sample_rows.csv
- eda_summary.txt

Run: python3 code/data_prep.py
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


def read_table(path):
    """Read one Adult file and return a normalized dataframe."""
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

    df["income"] = df["income"].str.replace(r"\.$", "", regex=True)

    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(how="all").reset_index(drop=True)
    return df


def main():
    # Find the expected files
    files = []
    for name in ["adult.data", "adult.test", "adult.csv", "adult.data.csv"]:
        p = DATA_DIR / name
        if p.exists():
            files.append(p)
    # also include any other .data or .test in folder
    for p in DATA_DIR.glob("*.data"):
        if p not in files:
            files.append(p)
    for p in DATA_DIR.glob("*.test"):
        if p not in files:
            files.append(p)

    if not files:
        print(f"No data files found in {DATA_DIR}. Expected adult.data or adult.test.\nFiles present:" )
        for p in DATA_DIR.iterdir():
            print(" ", p.name)
        sys.exit(1)

    print("Reading files:")
    for f in files:
        print(" -", f.name)

    dfs = [read_table(p) for p in files]
    df = pd.concat(dfs, ignore_index=True)

    # add row id
    df.insert(0, 'row_id', np.arange(1, len(df) + 1))

    # variable types
    var_rows = []
    for c in df.columns:
        col = df[c]
        n_unique = int(col.nunique(dropna=True))
        n_missing = int(col.isna().sum())
        prop_missing = float(n_missing) / len(df)
        # decide semantic type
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

    var_df = pd.DataFrame(var_rows)
    var_df.to_csv(OUT_DIR / 'variable_types.csv', index=False)

    # missingness table
    miss = df.isna().sum().rename('missing_count').to_frame()
    miss['missing_fraction'] = miss['missing_count'] / len(df)
    miss.to_csv(OUT_DIR / 'missingness.csv')

    # numeric summary
    num_cols = [c for c in NUMERIC_COLS if c in df.columns]
    if num_cols:
        num_summary = df[num_cols].describe().transpose()
        num_summary.to_csv(OUT_DIR / 'numeric_summary.csv')

    # frequency tables for key categorical variables
    cat_vars = ['education', 'workclass', 'occupation', 'native-country', 'relationship', 'race', 'sex', 'marital-status']
    for v in cat_vars:
        if v in df.columns:
            freq = df[v].value_counts(dropna=False).rename_axis(v).reset_index(name='count')
            freq.to_csv(OUT_DIR / f'freq_{v.replace("/","_")}.csv', index=False)

    # sample rows
    sample = df.head(200)
    sample.to_csv(OUT_DIR / 'sample_rows.csv', index=False)

    # Save a compact cleaned CSV for downstream steps (with imputation flags for '?')
    # Mark which fields were originally missing
    imputed_flags = {f"{c}_was_missing": df[c].isna() for c in df.columns}
    flags_df = pd.DataFrame(imputed_flags)
    out_clean = pd.concat([df, flags_df], axis=1)
    out_clean.to_csv(OUT_DIR / 'adult_combined_with_flags.csv', index=False)

    # simple plots for numeric columns
    PLOT_DIR = OUT_DIR / 'plots'
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for c in num_cols:
        fig_size = (6.0, 4.0)
        plt.figure(figsize=fig_size)
        df[c].dropna().hist(bins=40)
        plt.title(f"Histogram: {c}")
        plt.xlabel(c)
        plt.ylabel('count')
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f'{c}_hist.png')
        plt.close()

    # short EDA summary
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

