#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "cleaned" / "adult_clean_with_flags.csv"
BAYES_IMPUTED = ROOT / "data" / "bayes" / "adult_bayes_imputed.csv"
BAYES_INTERVALS = ROOT / "data" / "bayes" / "bayesian_income_intervals.csv"
PCA_COORDS = ROOT / "data" / "projections" / "pca_coords.csv"
UMAP_COORDS = ROOT / "data" / "projections" / "umap_coords.csv"
TSNE_COORDS = ROOT / "data" / "projections" / "tsne_coords.csv"
CLUSTER_SUMMARY = ROOT / "data" / "projections" / "umap_cluster_summary.csv"

OUT_DIR = ROOT / "data" / "tableau"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_VARS = [
    "education_stage",
    "age_group",
    "workclass_group",
    "occupation_group",
    "country_region",
    "sex",
]

def load_sources():
    return {
        "cleaned": pd.read_csv(CLEANED),
        "bayes_imputed": pd.read_csv(BAYES_IMPUTED),
        "bayes_intervals": pd.read_csv(BAYES_INTERVALS),
        "pca": pd.read_csv(PCA_COORDS),
        "umap": pd.read_csv(UMAP_COORDS),
        "tsne": pd.read_csv(TSNE_COORDS),
        "cluster_summary": pd.read_csv(CLUSTER_SUMMARY),
    }

def build_master_table(sources):
    cleaned = sources["cleaned"]
    bayes_cols = [
        "row_id",
        "workclass_bayes_imputed",
        "workclass_bayes_imputed_prob",
        "workclass_bayes_entropy",
        "occupation_bayes_imputed",
        "occupation_bayes_imputed_prob",
        "occupation_bayes_entropy",
        "native-country_bayes_imputed",
        "native-country_bayes_imputed_prob",
        "native-country_bayes_entropy",
    ]
    master = cleaned.merge(sources["bayes_imputed"][bayes_cols], on="row_id", how="left")
    master = master.merge(sources["pca"], on="row_id", how="left")
    master = master.merge(sources["umap"], on="row_id", how="left")
    master["umap_cluster"] = master["umap_cluster"].astype("Int64")
    return master

def build_tsne_sample_table(sources, master):
    tsne = sources["tsne"][sources["tsne"]["sampled_for_tsne"] == True]
    keep_cols = [
        "row_id", "income", "income_binary", "age", "sex", "race",
        "education_stage", "age_group", "hours_group", "workclass_group",
        "occupation_group", "marital_status_group", "country_region",
        "umap_cluster", "pca_x", "pca_y",
    ]
    return tsne.merge(master[keep_cols], on="row_id", how="left")

def build_income_summary(df, group_var):
    g = df.groupby(group_var, dropna=False)
    total = g.size().rename("total_count")
    high = g["income_binary"].sum().rename("count_over_50k")
    low = (total - high).rename("count_under_50k")
    summary = pd.concat([total, high, low], axis=1).reset_index()
    summary["proportion_over_50k"] = summary["count_over_50k"] / summary["total_count"]
    summary["proportion_under_50k"] = summary["count_under_50k"] / summary["total_count"]
    return summary.sort_values("total_count", ascending=False).reset_index(drop=True)

def build_cluster_profile(sources):
    cluster = sources["cluster_summary"].copy()
    cluster = cluster.rename(columns={"income_rate": "proportion_over_50k", "n": "total_count"})
    cluster["count_over_50k"] = (cluster["proportion_over_50k"] * cluster["total_count"]).round().astype(int)
    cluster["count_under_50k"] = cluster["total_count"] - cluster["count_over_50k"]
    return cluster.sort_values("umap_cluster").reset_index(drop=True)

def build_credible_intervals(sources):
    intervals = sources["bayes_intervals"].copy()
    intervals["ci_width"] = intervals["ci_high"] - intervals["ci_low"]
    return intervals.sort_values("posterior_mean", ascending=False).reset_index(drop=True)

def main():
    sources = load_sources()
    master = build_master_table(sources)
    tsne_sample = build_tsne_sample_table(sources, master)
    summaries = {var: build_income_summary(master, var) for var in GROUP_VARS}
    cluster_profile = build_cluster_profile(sources)
    intervals = build_credible_intervals(sources)

    master.to_csv(OUT_DIR / "tableau_master.csv", index=False)
    tsne_sample.to_csv(OUT_DIR / "tableau_tsne_sample.csv", index=False)
    for var, df in summaries.items():
        df.to_csv(OUT_DIR / f"summary_income_by_{var}.csv", index=False)
    cluster_profile.to_csv(OUT_DIR / "cluster_profile_summary.csv", index=False)
    intervals.to_csv(OUT_DIR / "bayesian_credible_intervals.csv", index=False)

    assert len(master) == len(sources["cleaned"])
    assert master["row_id"].is_unique
    assert master["pca_x"].notna().all()
    assert master["umap_x"].notna().all()
    for var, df in summaries.items():
        assert df["total_count"].sum() == len(master)
        assert ((df["proportion_over_50k"] + df["proportion_under_50k"]).round(6) == 1.0).all()

    print("Objective 5 exports created in data/tableau/")
    print("tableau_master.csv rows:", len(master))
    print("tableau_tsne_sample.csv rows:", len(tsne_sample))

if __name__ == "__main__":
    main()
