# Objectives Progress Tracker

Running log of all 10 coursework objectives. Update the status table and add
or revise a section each time an objective is completed or revisited.

## Status at a glance

| # | Objective | Status | Quality |
|---|---|---|---|
| 1 | EDA + missingness report | Done | High |
| 2 | Cleaning, semantic typing, feature engineering | Done | High |
| 3 | Bayesian modelling / imputation & diagnostics | Done | High |
| 4 | Dimensionality reduction (PCA + 2 non-linear methods) + sensitivity sweep | Done | High |
| 5 | Tableau exports / small-multiples | Done | High |
| 6 | Tableau dashboard design (prototype/interactions) | Done | High |
| 7 | Dashboard build (linking, tooltips, toggle, brushing) | Not started | — |
| 8 | Statistical & visual evaluation | Not started | — |
| 9 | Report writing and figure polishing | Not started | — |
| 10 | Packaging, final checks, ZIP creation | Not started | — |

## Objective 1 — EDA and missingness profiling
- Combined the Adult source files and quantified missingness.
- Identified the main data-quality issue: missingness is concentrated in `occupation`, `workclass`, and `native-country`.
- Created summary tables, histograms, frequency tables, sample rows, and a missingness report.
- Outcome: a reliable baseline description of the dataset and its anomalies.

## Objective 2 — Cleaning, semantic typing, and feature engineering
- Cleaned the raw Adult data while preserving `row_id` for later joins.
- Replaced missing categorical values with explicit `Missing` labels and added missingness flags.
- Engineered interpretable features such as `age_group`, `hours_group`, `education_stage`, `capital_activity`, grouped employment/country categories, and `income_binary`.
- Outcome: a dashboard- and modeling-ready dataset with clear semantics and reproducible schema metadata.

## Objective 3 — Bayesian modelling and uncertainty estimation
- Built a Bayesian workflow without overcomplicating the environment.
- Used hierarchical Dirichlet-multinomial imputation for the categorical fields with the strongest missingness.
- Added Bayesian income-rate inference with Beta-Binomial credible intervals for meaningful subgroup comparisons.
- Outcome: uncertainty-aware imputation and interpretable posterior summaries that support the report.

## Objective 4 — Dimensionality reduction, projection analysis, and sensitivity sweep
- Built three projection views on the Bayesian-imputed dataset: PCA (n_components=2, random_state=42), UMAP (n_neighbors=35, min_dist=0.12, metric=euclidean, on a 30-component PCA basis), and stratified-sample t-SNE (perplexity=40, sample=6,000 rows, init=pca, method=barnes_hut).
- PCA's first two components capture 27.9% combined variance; dominant loadings are capital-loss, capital-loss flag, capital-net, capital-gain, and capital-gain flag, followed by education-num, age, and hours-per-week.
- Selected 7 clusters via k-means on UMAP coordinates (silhouette search over k=3–7; best_k=7, silhouette=0.472).
- Preserved `row_id` in all projection outputs for later Tableau linking; produced PCA loadings, cluster labels, cluster summaries, and projection quality metrics.
- Ran a parameter sensitivity sweep (`code/projection_sensitivity_sweep.py`) testing UMAP n_neighbors in [25, 35, 50] and t-SNE perplexity in [30, 40, 50] on a 12,000-row stratified sample, clustering fixed at k=7. Silhouette increases modestly and monotonically with both parameters (UMAP range 0.035, t-SNE range 0.046); the chosen defaults (35, 40) are not the top scorers but sit within a stable range, so they were retained rather than re-optimised. Full results: `data/projections/projection_sensitivity_sweep.csv` / `.txt`.
- Outcome: a strong, interpretable, and now stability-tested projection workflow ready for the dashboard.

## Objective 5 — Tableau exports and small-multiples/summary views
- Built `code/tableau_export.py`, joining cleaned data, Bayesian imputation diagnostics, and PCA/UMAP coordinates into a single row-level `tableau_master.csv` (48,842 rows), plus `tableau_tsne_sample.csv` (6,000 rows) for the t-SNE sample.
- Produced six small-multiples summary tables (`summary_income_by_<variable>.csv`) covering education stage, age group, workclass group, occupation group, country region, and sex, each with absolute counts and proportions to drive an absolute/proportion toggle later.
- Produced `cluster_profile_summary.csv` (per-UMAP-cluster profiles across 7 clusters) and `bayesian_credible_intervals.csv` (tidied posterior intervals with CI width).
- Verified via built-in assertions: row counts match source data, `row_id` is unique, no missing projection coordinates, and summary proportions sum to 1. Spot-checked education-stage income rates (5.7% to 73.4% from lowest to highest education) and cluster profiles (e.g. cluster 1: 59.6% high-income vs. cluster 0: 12.9% high-income) — both consistent with expected real-world patterns.
- Outcome: a validated, documented (`data/tableau/README.txt`) export layer ready to feed Tableau dashboard worksheets directly.

## Objective 6 — Tableau dashboard design (prototype and interactions)
- Wrote `docs/dashboard_design.md`: four analysis questions (income drivers, cluster segmentation, subgroup uncertainty, education/hours effects), a five-zone dashboard wireframe (filters, small multiples, projections, cluster + Bayesian panel, detail table), and a worksheet-to-task-to-data mapping table.
- Documented exact DR variables and parameters per projection, and the sensitivity sweep evidence from Objective 4.
- Specified interactions precisely: absolute/proportion toggle (Tableau parameter), row-level tooltips with row_id, linking/brushing between scatter and detail views, global filters, and cluster highlighting.
- Justified each visual encoding against Munzner's perceptual framework (position/length for comparisons, hue for categorical distinction, error bars for uncertainty).
- Cross-checked the design against every requirement in `docs/overview.md` via an explicit checklist — all covered except items belonging to later objectives (evaluation, report, packaging).
- Caught and fixed two real inconsistencies during review: cluster count corrected from 6 to 7 rows to match the actual best_k, and placeholder UMAP/t-SNE parameter values replaced with exact recorded figures.
- Outcome: a complete, internally consistent design blueprint ready for direct execution in Objective 7.

## What this means for the next stage
- We now have the full foundation needed for a high-mark dashboard:
  - cleaned data,
  - Bayesian uncertainty outputs,
  - projection coordinates with a documented, stability-tested parameter choice,
  - cluster summaries (7 clusters),
  - Tableau-ready exports with a join key (`row_id`) across all outputs,
  - a complete, requirement-checked dashboard design blueprint.
- Next step: Objective 7 — build the dashboard in Tableau Desktop exactly as specified in `docs/dashboard_design.md` (six small-multiples sheets, PCA/UMAP scatters with tooltips, cluster profile table, Bayesian credible-interval chart, detail table), then wire up the absolute/proportion toggle, filters, and linking/brushing actions.
