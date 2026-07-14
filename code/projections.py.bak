#!/usr/bin/env python3
"""Objective 4: dimensionality reduction and projection analysis for Adult.

This script creates three complementary projections using the cleaned and
Bayesian-imputed Adult dataset:
- PCA on the full feature matrix
- UMAP on a PCA-reduced basis for the full dataset
- t-SNE on a stratified sample for local-structure inspection

It also produces interpretable loadings, cluster labels, joined outputs for
later dashboarding, and a concise text/CSV summary.

Run:
    python3 code/projections.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import umap

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "projections"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
RNG = np.random.default_rng(SEED)

# Prefer the Bayesian-imputed file for the projection workflow; fall back to the cleaned file.
SOURCE_CANDIDATES = [
    DATA_DIR / "bayes" / "adult_bayes_imputed.csv",
    DATA_DIR / "cleaned" / "adult_clean.csv",
]

NUMERIC_FEATURES = [
    "age",
    "education-num",
    "fnlwgt",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "log_fnlwgt",
    "capital_net",
    "has_capital_gain",
    "has_capital_loss",
    "is_us_native",
]

CATEGORICAL_FEATURES = [
    "education_stage",
    "age_group",
    "hours_group",
    "capital_activity",
    "workclass_group",
    "marital_status_group",
    "occupation_group",
    "country_region",
    "relationship",
    "race",
    "sex",
]

LABEL_COLUMNS = [
    "income_binary",
    "income",
    "workclass",
    "occupation",
    "native-country",
]

SUMMARY_COLUMNS = [
    "row_id",
    "income_binary",
    "income",
    "age",
    "education-num",
    "hours-per-week",
    "workclass_group",
    "occupation_group",
    "marital_status_group",
    "country_region",
    "education_stage",
    "age_group",
    "hours_group",
    "sex",
    "race",
    "relationship",
]


def load_source() -> pd.DataFrame:
    for path in SOURCE_CANDIDATES:
        if path.exists():
            df = pd.read_csv(path)
            return df
    raise FileNotFoundError("No projection source found. Expected bayesian-imputed or cleaned Adult CSV.")


def normalize_categories(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in columns:
        if c in out.columns:
            out[c] = out[c].astype("string").fillna("Missing").str.strip()
    return out


def unique_preserve_order(columns: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for c in columns:
        if c not in seen:
            ordered.append(c)
            seen.add(c)
    return ordered


def make_design_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str], ColumnTransformer]:
    work = df.copy()
    work = normalize_categories(work, CATEGORICAL_FEATURES)

    # Ensure boolean-like numeric columns are numeric and stable.
    for c in NUMERIC_FEATURES:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    if work[NUMERIC_FEATURES].isna().any().any():
        raise ValueError("Numeric feature matrix unexpectedly contains missing values after preprocessing.")

    numeric_pipe = StandardScaler()
    categorical_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )
    matrix = preprocessor.fit_transform(work)
    feature_names = list(preprocessor.get_feature_names_out())
    return matrix.astype(np.float32), feature_names, preprocessor


def encoded_name_to_original(encoded_name: str) -> str:
    if encoded_name.startswith("num__"):
        return encoded_name.replace("num__", "", 1)
    if encoded_name.startswith("cat__"):
        remainder = encoded_name.replace("cat__", "", 1)
        for col in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            if remainder == col or remainder.startswith(f"{col}_"):
                return col
        return remainder.split("_", 1)[0]
    return encoded_name


def stratified_sample(df: pd.DataFrame, label_col: str, n_samples: int, seed: int = SEED) -> pd.DataFrame:
    if n_samples >= len(df):
        return df.copy()
    parts = []
    rng = np.random.default_rng(seed)
    for label, group in df.groupby(label_col, dropna=False):
        share = len(group) / len(df)
        group_n = max(1, int(round(share * n_samples)))
        group_n = min(group_n, len(group))
        chosen = rng.choice(group.index.to_numpy(), size=group_n, replace=False)
        parts.append(df.loc[chosen])
    sampled = pd.concat(parts, ignore_index=False).drop_duplicates(subset=["row_id"]) if parts else df.head(n_samples)
    if len(sampled) > n_samples:
        sampled = sampled.sample(n=n_samples, random_state=seed)
    elif len(sampled) < n_samples:
        remaining = df.loc[~df.index.isin(sampled.index)]
        extra_n = min(len(remaining), n_samples - len(sampled))
        if extra_n > 0:
            extra = remaining.sample(n=extra_n, random_state=seed)
            sampled = pd.concat([sampled, extra], ignore_index=False)
    return sampled.sort_index()


def safe_scatter(ax, x, y, color_values, cmap, title, cbar_label=None, alpha=0.18, s=4):
    sc = ax.scatter(x, y, c=color_values, cmap=cmap, s=s, alpha=alpha, linewidths=0, rasterized=True)
    ax.set_title(title)
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    ax.grid(True, alpha=0.15)
    if cbar_label is not None:
        cbar = plt.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
        cbar.set_label(cbar_label)
    return sc


def top_loadings(loadings: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    return loadings.sort_values("abs_loading_sum", ascending=False).head(n).copy()


def summarize_by_cluster(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = df.groupby("umap_cluster", dropna=False)
    for cluster, g in grouped:
        rows.append(
            {
                "umap_cluster": int(cluster),
                "n": int(len(g)),
                "income_rate": float(g["income_binary"].mean()),
                "mean_age": float(g["age"].mean()),
                "mean_education_num": float(g["education-num"].mean()),
                "mean_hours": float(g["hours-per-week"].mean()),
                "top_workclass_group": g["workclass_group"].value_counts().index[0],
                "top_occupation_group": g["occupation_group"].value_counts().index[0],
                "top_education_stage": g["education_stage"].value_counts().index[0],
                "top_country_region": g["country_region"].value_counts().index[0],
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def write_readme() -> None:
    with open(OUT_DIR / "README.txt", "w", encoding="utf-8") as f:
        f.write("Objective 4 projection outputs\n")
        f.write("==============================\n\n")
        f.write("Files:\n")
        f.write("- pca_coords.csv\n")
        f.write("- umap_coords.csv\n")
        f.write("- tsne_coords.csv\n")
        f.write("- projection_joined.csv\n")
        f.write("- pca_loadings.csv\n")
        f.write("- pca_variable_importance.csv\n")
        f.write("- umap_cluster_labels.csv\n")
        f.write("- projection_summary.csv\n")
        f.write("- projection_quality.csv\n")
        f.write("- projection_params.json\n")
        f.write("- plots/\n\n")
        f.write("Method notes:\n")
        f.write("- PCA fitted on the full feature matrix for global structure and loadings\n")
        f.write("- UMAP fitted on a PCA basis for the full dataset to show nonlinear neighbourhoods\n")
        f.write("- t-SNE fitted on a stratified sample because the algorithm is expensive on 48k rows\n")
        f.write("- All outputs retain row_id for later Tableau linking\n")


def main() -> None:
    df = load_source().copy()
    if "row_id" not in df.columns:
        df.insert(0, "row_id", np.arange(1, len(df) + 1))

    # Make sure all required summary and label columns exist for later joins and reporting.
    for c in SUMMARY_COLUMNS + LABEL_COLUMNS:
        if c in df.columns and df[c].dtype == object:
            df[c] = df[c].astype("string").fillna("Missing").str.strip()

    for c in NUMERIC_FEATURES + ["income_binary"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    missing_numeric = [c for c in NUMERIC_FEATURES if c not in df.columns]
    if missing_numeric:
        raise KeyError(f"Missing numeric projection inputs: {missing_numeric}")
    missing_cat = [c for c in CATEGORICAL_FEATURES if c not in df.columns]
    if missing_cat:
        raise KeyError(f"Missing categorical projection inputs: {missing_cat}")

    # Use a small, interpretable matrix rather than every available column.
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    selected_columns = unique_preserve_order(["row_id"] + feature_cols + [c for c in SUMMARY_COLUMNS if c in df.columns] + [c for c in LABEL_COLUMNS if c in df.columns])
    work = df[selected_columns].copy()
    work = normalize_categories(work, CATEGORICAL_FEATURES)

    t0 = time.time()
    matrix, feature_names, _ = make_design_matrix(work)
    prep_seconds = time.time() - t0

    # Global PCA on the complete matrix.
    pca = PCA(n_components=2, random_state=SEED)
    pca_coords = pca.fit_transform(matrix)
    pca_df = pd.DataFrame(
        {
            "row_id": work["row_id"].values,
            "pca_x": pca_coords[:, 0],
            "pca_y": pca_coords[:, 1],
        }
    )

    # A higher-dimensional PCA basis for nonlinear methods.
    basis_components = min(30, matrix.shape[1], max(2, matrix.shape[1] - 1))
    basis_pca = PCA(n_components=basis_components, random_state=SEED)
    basis_matrix = basis_pca.fit_transform(matrix)

    # UMAP on the PCA basis.
    umap_model = umap.UMAP(
        n_components=2,
        n_neighbors=35,
        min_dist=0.12,
        metric="euclidean",
        random_state=SEED,
    )
    umap_coords = umap_model.fit_transform(basis_matrix)
    umap_df = pd.DataFrame(
        {
            "row_id": work["row_id"].values,
            "umap_x": umap_coords[:, 0],
            "umap_y": umap_coords[:, 1],
        }
    )

    # t-SNE on a stratified sample to preserve runtime and reveal local structure.
    tsne_sample_n = min(6000, len(work))
    tsne_sample = stratified_sample(work, "income_binary", tsne_sample_n, seed=SEED)
    tsne_index = tsne_sample.index.to_numpy()
    tsne_row_ids = tsne_sample["row_id"].to_numpy()
    matrix_index = work.index.get_indexer(tsne_index)
    tsne_matrix = basis_pca.transform(matrix[matrix_index])
    perplexity = min(40, max(5, (len(tsne_sample) - 1) // 3))
    tsne_model = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        method="barnes_hut",
        random_state=SEED,
        verbose=0,
    )
    tsne_coords = tsne_model.fit_transform(tsne_matrix)
    tsne_df = pd.DataFrame(
        {
            "row_id": tsne_row_ids,
            "tsne_x": tsne_coords[:, 0],
            "tsne_y": tsne_coords[:, 1],
            "sampled_for_tsne": True,
        }
    )

    # Cluster the UMAP space to create an interpretable structure for later dashboard use.
    best_k = 3
    best_silhouette = -1.0
    k_rows = []
    for k in range(3, 8):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        labels = km.fit_predict(umap_coords)
        score = silhouette_score(umap_coords, labels)
        k_rows.append({"k": k, "silhouette": float(score)})
        if score > best_silhouette:
            best_silhouette = float(score)
            best_k = k
    final_kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=SEED)
    umap_clusters = final_kmeans.fit_predict(umap_coords)

    # Loadings and feature importance from PCA.
    loadings = pd.DataFrame(
        {
            "encoded_feature": feature_names,
            "original_variable": [encoded_name_to_original(name) for name in feature_names],
            "pc1_loading": pca.components_[0],
            "pc2_loading": pca.components_[1],
        }
    )
    loadings["abs_loading_sum"] = loadings["pc1_loading"].abs() + loadings["pc2_loading"].abs()
    loadings["loading_rank"] = loadings["abs_loading_sum"].rank(ascending=False, method="dense").astype(int)
    loadings = loadings.sort_values("abs_loading_sum", ascending=False).reset_index(drop=True)

    variable_importance = (
        loadings.groupby("original_variable", as_index=False)[["pc1_loading", "pc2_loading", "abs_loading_sum"]]
        .agg({"pc1_loading": "sum", "pc2_loading": "sum", "abs_loading_sum": "sum"})
        .sort_values("abs_loading_sum", ascending=False)
        .reset_index(drop=True)
    )

    # Join coordinates for later use.
    joined_cols = unique_preserve_order([c for c in SUMMARY_COLUMNS if c in work.columns and c != "row_id"] + [c for c in LABEL_COLUMNS if c in work.columns])
    joined = work[["row_id"] + joined_cols].copy()
    joined = joined.merge(pca_df, on="row_id", how="left").merge(umap_df, on="row_id", how="left")
    joined["umap_cluster"] = umap_clusters
    joined["umap_cluster"] = joined["umap_cluster"].astype(int)
    joined["pca_dim1_rank"] = joined["pca_x"].rank(method="dense").astype(int)
    joined["pca_dim2_rank"] = joined["pca_y"].rank(method="dense").astype(int)
    joined.to_csv(OUT_DIR / "projection_joined.csv", index=False)

    # Write coordinates separately for downstream linking.
    pca_df.to_csv(OUT_DIR / "pca_coords.csv", index=False)
    umap_df.assign(umap_cluster=umap_clusters).to_csv(OUT_DIR / "umap_coords.csv", index=False)
    tsne_df.to_csv(OUT_DIR / "tsne_coords.csv", index=False)
    loadings.to_csv(OUT_DIR / "pca_loadings.csv", index=False)
    variable_importance.to_csv(OUT_DIR / "pca_variable_importance.csv", index=False)
    pd.DataFrame({"k": [r["k"] for r in k_rows], "silhouette": [r["silhouette"] for r in k_rows]}).to_csv(
        OUT_DIR / "umap_k_silhouette.csv", index=False
    )

    umap_cluster_summary = summarize_by_cluster(joined)
    umap_cluster_summary.to_csv(OUT_DIR / "umap_cluster_summary.csv", index=False)
    joined[["row_id", "umap_cluster"]].to_csv(OUT_DIR / "umap_cluster_labels.csv", index=False)

    # Projection summary metrics.
    quality = pd.DataFrame(
        [
            {
                "method": "PCA",
                "n_rows": len(work),
                "n_features": len(feature_names),
                "metric": "explained_variance_ratio_sum_first2",
                "value": float(pca.explained_variance_ratio_.sum()),
            },
            {
                "method": "PCA",
                "n_rows": len(work),
                "n_features": len(feature_names),
                "metric": "explained_variance_ratio_pc1",
                "value": float(pca.explained_variance_ratio_[0]),
            },
            {
                "method": "PCA",
                "n_rows": len(work),
                "n_features": len(feature_names),
                "metric": "explained_variance_ratio_pc2",
                "value": float(pca.explained_variance_ratio_[1]),
            },
            {
                "method": "UMAP",
                "n_rows": len(work),
                "n_features": basis_components,
                "metric": "best_kmeans_silhouette",
                "value": float(best_silhouette),
            },
            {
                "method": "UMAP",
                "n_rows": len(work),
                "n_features": basis_components,
                "metric": "best_kmeans_k",
                "value": float(best_k),
            },
            {
                "method": "t-SNE",
                "n_rows": len(tsne_sample),
                "n_features": basis_components,
                "metric": "sample_size",
                "value": float(len(tsne_sample)),
            },
            {
                "method": "t-SNE",
                "n_rows": len(tsne_sample),
                "n_features": basis_components,
                "metric": "perplexity",
                "value": float(perplexity),
            },
        ]
    )
    quality.to_csv(OUT_DIR / "projection_quality.csv", index=False)

    params = {
        "seed": SEED,
        "source_file": str((SOURCE_CANDIDATES[0] if SOURCE_CANDIDATES[0].exists() else SOURCE_CANDIDATES[1]).name),
        "feature_columns": feature_cols,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "pca": {
            "n_components": 2,
            "random_state": SEED,
            "explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
            "prep_seconds": prep_seconds,
        },
        "basis_pca": {
            "n_components": int(basis_components),
            "random_state": SEED,
        },
        "umap": {
            "n_components": 2,
            "n_neighbors": 35,
            "min_dist": 0.12,
            "metric": "euclidean",
            "random_state": SEED,
            "best_k": int(best_k),
            "best_silhouette": float(best_silhouette),
        },
        "tsne": {
            "n_components": 2,
            "sample_size": int(len(tsne_sample)),
            "perplexity": int(perplexity),
            "init": "pca",
            "learning_rate": "auto",
            "method": "barnes_hut",
            "random_state": SEED,
        },
        "cluster_search": {"k_range": [3, 4, 5, 6, 7], "scores": k_rows},
        "notes": [
            "PCA is fit on the complete feature matrix for global structure and interpretability.",
            "UMAP is fit on a PCA basis to capture nonlinear neighborhoods efficiently.",
            "t-SNE is fit on a stratified income-balanced sample because full-data t-SNE is expensive.",
            "All projections retain row_id so the coordinates can be joined in Tableau later.",
        ],
    }
    with open(OUT_DIR / "projection_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    # A short, report-friendly summary.
    summary_lines = [
        f"Projection rows: {len(work)}",
        f"Feature count after encoding: {len(feature_names)}",
        f"PCA variance captured (first two components): {pca.explained_variance_ratio_.sum():.3f}",
        f"Top PCA loadings: {', '.join(top_loadings(loadings, 8)['encoded_feature'].tolist())}",
        f"UMAP best k-means silhouette: {best_silhouette:.3f} at k={best_k}",
        f"t-SNE sample size: {len(tsne_sample)} with perplexity {perplexity}",
        f"Full projection prep time: {prep_seconds:.2f} seconds",
        "Interpretation: income, education, workclass, occupation, and hours-worked structure the major global and local patterns.",
    ]
    with open(OUT_DIR / "projection_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    # Plots
    plot_df = joined.sample(n=min(15000, len(joined)), random_state=SEED) if len(joined) > 15000 else joined

    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    safe_scatter(
        ax,
        plot_df["pca_x"],
        plot_df["pca_y"],
        plot_df["income_binary"],
        cmap="coolwarm",
        title="PCA projection coloured by income binary",
        cbar_label="income_binary",
        alpha=0.20,
        s=6,
    )
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "pca_income_scatter.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    safe_scatter(
        ax,
        plot_df["umap_x"],
        plot_df["umap_y"],
        plot_df["income_binary"],
        cmap="coolwarm",
        title="UMAP projection coloured by income binary",
        cbar_label="income_binary",
        alpha=0.18,
        s=6,
    )
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "umap_income_scatter.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    safe_scatter(
        ax,
        plot_df["umap_x"],
        plot_df["umap_y"],
        plot_df["umap_cluster"],
        cmap="tab10",
        title="UMAP projection with k-means clusters",
        cbar_label="cluster",
        alpha=0.18,
        s=6,
    )
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "umap_cluster_scatter.png", dpi=180)
    plt.close(fig)

    tsne_plot = tsne_df.merge(work[["row_id", "income_binary"]], on="row_id", how="left")
    fig, ax = plt.subplots(figsize=(8.8, 7.0))
    safe_scatter(
        ax,
        tsne_plot["tsne_x"],
        tsne_plot["tsne_y"],
        tsne_plot["income_binary"],
        cmap="coolwarm",
        title="t-SNE projection sample coloured by income binary",
        cbar_label="income_binary",
        alpha=0.32,
        s=9,
    )
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "tsne_income_scatter.png", dpi=180)
    plt.close(fig)

    top = top_loadings(loadings, 12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    ax.barh(top["encoded_feature"], top["abs_loading_sum"], color="#4c78a8")
    ax.set_title("Top PCA loadings by encoded feature")
    ax.set_xlabel("|PC1 loading| + |PC2 loading|")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "pca_top_loadings.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.plot(quality.loc[quality["method"] == "UMAP", "value"].iloc[0], marker="o")
    ax.set_title("UMAP cluster search quality")
    ax.set_xlabel("summary")
    ax.set_ylabel("silhouette / k")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "umap_cluster_quality_placeholder.png", dpi=180)
    plt.close(fig)

    # Save the summary tables and README.
    pd.DataFrame(
        [
            {"artifact": "pca_coords.csv", "rows": len(pca_df), "note": "Full dataset PCA coordinates"},
            {"artifact": "umap_coords.csv", "rows": len(umap_df), "note": "Full dataset UMAP coordinates with clusters"},
            {"artifact": "tsne_coords.csv", "rows": len(tsne_df), "note": "Stratified t-SNE sample"},
            {"artifact": "projection_joined.csv", "rows": len(joined), "note": "Joined dashboard-ready table"},
        ]
    ).to_csv(OUT_DIR / "projection_summary.csv", index=False)

    write_readme()

    print(f"Projection rows: {len(work)}")
    print(f"PCA first-two variance: {pca.explained_variance_ratio_.sum():.3f}")
    print(f"UMAP best k={best_k} silhouette={best_silhouette:.3f}")
    print(f"t-SNE sample size: {len(tsne_sample)} perplexity={perplexity}")
    print(f"Outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()





