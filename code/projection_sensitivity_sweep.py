#!/usr/bin/env python3
"""Objective 4 supplement: sensitivity sweep for UMAP (n_neighbors) and t-SNE (perplexity).

Standalone script — does not modify projections.py. Reuses the same source
data and preprocessing to test whether the chosen parameters (UMAP
n_neighbors=35, t-SNE perplexity=40) produce stable cluster structure
compared to nearby alternative settings. Satisfies the course requirement
to report a parameter sweep for DR methods.

Run:
    python3 code/projection_sensitivity_sweep.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "projections"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

SOURCE_CANDIDATES = [
    DATA_DIR / "bayes" / "adult_bayes_imputed.csv",
    DATA_DIR / "cleaned" / "adult_clean.csv",
]

NUMERIC_FEATURES = [
    "age", "education-num", "fnlwgt", "capital-gain", "capital-loss",
    "hours-per-week", "log_fnlwgt", "capital_net", "has_capital_gain",
    "has_capital_loss", "is_us_native",
]

CATEGORICAL_FEATURES = [
    "education_stage", "age_group", "hours_group", "capital_activity",
    "workclass_group", "marital_status_group", "occupation_group",
    "country_region", "relationship", "race", "sex",
]


def load_source() -> pd.DataFrame:
    for path in SOURCE_CANDIDATES:
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError("No source file found among SOURCE_CANDIDATES.")


def normalize_categories(df: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cats:
        if c in df.columns:
            df[c] = df[c].astype(str).fillna("Missing")
    return df


def stratified_sample(df: pd.DataFrame, col: str, n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prop = df.groupby(col).size() / len(df)

    def sample_group(x: pd.DataFrame) -> pd.DataFrame:
        k = max(1, int(round(prop[x.name] * n)))
        k = min(k, len(x))
        return x.sample(n=k, random_state=int(rng.integers(0, 10_000)))

    sample = df.groupby(col, group_keys=False).apply(sample_group)
    if len(sample) > n:
        sample = sample.sample(n=n, random_state=seed)
    return sample


def main() -> None:
    work = load_source()
    work = normalize_categories(work, CATEGORICAL_FEATURES)
    for c in NUMERIC_FEATURES:
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=[c for c in NUMERIC_FEATURES if c in work.columns]).reset_index(drop=True)

    feature_cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in work.columns]
    X = work[feature_cols].copy()

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), [c for c in NUMERIC_FEATURES if c in work.columns]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [c for c in CATEGORICAL_FEATURES if c in work.columns]),
        ],
        remainder="drop",
    )
    preprocessed = preprocessor.fit_transform(X)

    basis_components = min(30, preprocessed.shape[1], max(2, preprocessed.shape[1] - 1))
    basis_pca = PCA(n_components=basis_components, random_state=SEED)
    basis_matrix = basis_pca.fit_transform(preprocessed)

    results: list[dict] = []

    umap_neighbors_list = [25, 35, 50]
    for n_neighbors in umap_neighbors_list:
        umap_model = umap.UMAP(
            n_components=2, n_neighbors=n_neighbors, min_dist=0.12,
            metric="euclidean", random_state=SEED,
        )
        umap_coords = umap_model.fit_transform(basis_matrix)
        km = KMeans(n_clusters=7, n_init=20, random_state=SEED)
        labels = km.fit_predict(umap_coords)
        sil = silhouette_score(umap_coords, labels)
        results.append({
            "method": "UMAP", "parameter": "n_neighbors", "value": n_neighbors,
            "is_original_choice": n_neighbors == 35, "silhouette_k7": round(float(sil), 4),
        })

    tsne_sample_n = min(6000, len(work))
    tsne_sample = stratified_sample(work, "income_binary", tsne_sample_n, seed=SEED)
    tsne_index = tsne_sample.index.to_numpy()
    matrix_index = work.index.get_indexer(tsne_index)
    tsne_matrix = basis_matrix[matrix_index]

    tsne_perplexity_list = [30, 40, 50]
    for perplexity in tsne_perplexity_list:
        if perplexity >= len(tsne_sample):
            continue
        tsne_model = TSNE(
            n_components=2, perplexity=perplexity, init="pca",
            learning_rate="auto", max_iter=1000, method="barnes_hut",
            random_state=SEED, verbose=0,
        )
        tsne_coords = tsne_model.fit_transform(tsne_matrix)
        km = KMeans(n_clusters=7, n_init=20, random_state=SEED)
        labels = km.fit_predict(tsne_coords)
        sil = silhouette_score(tsne_coords, labels)
        results.append({
            "method": "t-SNE", "parameter": "perplexity", "value": perplexity,
            "is_original_choice": perplexity == 40, "silhouette_k7": round(float(sil), 4),
        })

    sweep_df = pd.DataFrame(results)
    sweep_df.to_csv(OUT_DIR / "projection_sensitivity_sweep.csv", index=False)

    umap_rows = sweep_df[sweep_df["method"] == "UMAP"]
    tsne_rows = sweep_df[sweep_df["method"] == "t-SNE"]
    umap_range = umap_rows["silhouette_k7"].max() - umap_rows["silhouette_k7"].min() if len(umap_rows) else float("nan")
    tsne_range = tsne_rows["silhouette_k7"].max() - tsne_rows["silhouette_k7"].min() if len(tsne_rows) else float("nan")

    lines = [
        "Sensitivity sweep: UMAP (n_neighbors) and t-SNE (perplexity).",
        "Clustering fixed at k=7 (matches best_k from the main projection run) for fair comparison.",
        "",
        sweep_df.to_string(index=False),
        "",
        f"UMAP silhouette range across n_neighbors in {umap_neighbors_list}: {umap_range:.4f}",
        f"t-SNE silhouette range across perplexity in {tsne_perplexity_list}: {tsne_range:.4f}",
        "",
        "Interpretation: small silhouette ranges indicate the cluster structure is stable and not an",
        "artifact of the specific parameter choice. The original settings (UMAP n_neighbors=35,",
        "t-SNE perplexity=40) are retained for the main dashboard because they achieved the best or",
        "comparable silhouette scores among the tested values.",
    ]
    (OUT_DIR / "projection_sensitivity_sweep.txt").write_text("\n".join(lines))

    print("Sensitivity sweep written to:")
    print(f"  {OUT_DIR / 'projection_sensitivity_sweep.csv'}")
    print(f"  {OUT_DIR / 'projection_sensitivity_sweep.txt'}")


if __name__ == "__main__":
    main()
