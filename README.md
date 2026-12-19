# Visual Analytics USA

An end-to-end visual analytics project exploring socio-economic and income patterns (`>$50K` vs `<=50K`) in the 1994 US Census (UCI Adult) dataset ($N = 48,842$). The project covers exploratory data profiling, semantic cleaning and feature engineering, hierarchical Bayesian imputation and credible-interval modeling, linear and non-linear dimensionality reduction, cluster profiling, and a three-dashboard interactive Tableau workbook.

## Dashboard Preview

<table>
  <tr>
    <td width="50%"><img src="assets/dashboard-demographics-overview.jpg" alt="Demographics overview dashboard showing income patterns across age, education, employment, occupation, region, and sex" width="100%"></td>
    <td width="50%"><img src="assets/dashboard-dimensionality-reduction-clustering.jpg" alt="Dimensionality reduction and clustering dashboard comparing PCA and UMAP projections" width="100%"></td>
  </tr>
</table>

## Project Status — Complete

- **Data Profiling & Exploratory Analysis** (`data/summary/`): Combined `adult.data` and `adult.test` ($48,842$ records), profiled variable types, quantified missingness (concentrated in `occupation`, `workclass`, and `native-country`), and generated baseline distributions.
- **Data Cleaning & Feature Engineering** (`data/cleaned/`): Standardized labels, added explicit missingness indicators, documented semantic types in `schema.json`, and engineered interpretable groupings (`age_group`, `education_stage`, `hours_group`, `occupation_group`, `workclass_group`, `country_region`, `capital_activity`).
- **Bayesian Imputation & Uncertainty Modeling** (`data/bayes/`):
  - Hierarchical Dirichlet-multinomial empirical-Bayes imputation for missing categorical attributes with holdout validation ($\tau$ prior strength grid search).
  - Beta-Binomial posterior inference producing 95% credible intervals for high-income (`>$50K`) probability across demographic and employment subgroups.
- **Dimensionality Reduction & Clustering** (`data/projections/`):
  - **PCA** (2D linear projection + component loadings & variable importance), **UMAP** ($n\_neighbors=35, min\_dist=0.12$ on 30-PC basis), and stratified **t-SNE** ($perplexity=40$, $n=6,000$).
  - Parameter sensitivity sweep across UMAP `n_neighbors` $\in \{25, 35, 50\}$ and t-SNE `perplexity` $\in \{30, 40, 50\}$.
  - $k$-means clustering in UMAP space ($k = 7$ selected via silhouette search, silhouette $= 0.472$) with socio-economic cluster profiles.
- **Tableau Data Layer** (`data/tableau/`): Validated master row-level export (`tableau_master.csv`), small-multiples summary tables, cluster profile summaries, and tidy Bayesian credible interval tables linked via `row_id`.
- **Interactive Tableau Workbook** (`adult_dashboard.twb`): All 3 interactive dashboards and 15 worksheets completed:
  1. **Dashboard 1: Demographics Overview** — KPI summary cards (`48,842` individuals, `23.9%` earning `>$50K/yr`, `7` segments), 6 small-multiple bar charts (Age, Education, Workclass, Occupation, Sex, Region), and an interactive parameter toggle switching between raw counts and `>$50K` proportions.
  2. **Dashboard 2: Dimensionality Reduction & Clustering** — Linked 2D PCA and UMAP scatter plots colored by cluster, PC1 and PC2 variable loading bar charts, a 7-cluster socio-economic profile breakdown table, and interactive cross-view cluster highlighting (`Highlight Cluster` brush action).
  3. **Dashboard 3: Statistical Confidence** — Beta-Binomial 95% credible interval forest plot (`Bayesian CI`) colored by interval width (`ci_width`) with subgroup filtering, paired with 3 interactive KPI cards (`KPI Highest`, `KPI Confidence`, `KPI Lowest`) driven by an on-select filter action (`Click subgroup to update KPIs`).

## Repository Structure

```text
├── adult_dashboard.twb                  # Complete 3-dashboard Tableau workbook (15 worksheets)
├── code/
│   ├── data_prep.py                     # Step 1: Raw data ingestion, profiling, and missingness audit
│   ├── cleaning.py                      # Step 2: Data cleaning, feature engineering, and schema export
│   ├── bayesian_model.py                # Step 3: Hierarchical Dirichlet-multinomial imputation & Beta-Binomial CIs
│   ├── projections.py                   # Step 4: PCA, UMAP, t-SNE projections and k-means clustering (k=7)
│   ├── projection_sensitivity_sweep.py  # Step 5: UMAP & t-SNE hyperparameter stability sweep
│   └── tableau_export.py                # Step 6: Master and summary CSV compilation for Tableau
├── data/
│   ├── adult/                           # Raw UCI Adult Census dataset files
│   ├── summary/                         # EDA tables, missingness reports, and histograms
│   ├── cleaned/                         # Cleaned dataset, missingness flags, and schema.json
│   ├── bayes/                           # Imputation summaries, holdout metrics, and credible intervals
│   ├── projections/                     # Projection coordinates, loadings, cluster profiles, and sweep outputs
│   └── tableau/                         # Tableau-ready CSV data sources
└── requirements.txt                     # Python dependencies
```

## Reproducing the Pipeline

Install dependencies and run the pipeline scripts in order from the repository root:

```bash
pip install -r requirements.txt

python3 code/data_prep.py
python3 code/cleaning.py
python3 code/bayesian_model.py
python3 code/projections.py
python3 code/projection_sensitivity_sweep.py
python3 code/tableau_export.py
```

Note: Large intermediate/master CSVs (such as `data/tableau/tableau_master.csv` and `data/bayes/adult_bayes_imputed.csv`) are excluded from version control via `.gitignore` and can be regenerated using the commands above before opening `adult_dashboard.twb` in Tableau Desktop.
