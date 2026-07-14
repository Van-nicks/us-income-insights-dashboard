# Objective 6 — Tableau Dashboard Design Document

Design blueprint for the Objective 7 build. Every element below is mapped to
a requirement in `docs/overview.md` so the report's Task Definition and
Visualisation + Justification sections can be written directly from this file.

## 1. Analysis Questions (Task Definition)

These are the end-user questions the dashboard must answer end-to-end
(overview.md §4 Task Definition, §"Ensure questions you set are actually answered").

| ID | Question | Target user relevance |
|---|---|---|
| Q1 | Which demographic and employment attributes most separate high-income (>50K) vs low-income individuals? | Policy analysts identifying income drivers |
| Q2 | Are there distinct socio-economic clusters in the projected feature space, and what characterises each cluster? | Social scientists segmenting the population |
| Q3 | How much uncertainty exists in income-rate estimates for smaller subgroups? | Planners avoiding over-confident claims from small samples |
| Q4 | What role do education level and hours-worked play, and does this vary by region or occupation? | Policy analysts targeting education/labour interventions |

Intended users: policy analysts, social scientists, and public-sector planners
assessing socio-economic patterns in the 1994 US Census population
(overview.md §2 Introduction).

## 2. Dashboard Layout (Prototype Wireframe)

Single dashboard, five linked zones, all filterable from one global control bar.
Rationale: one linked view (not multiple disconnected tabs) satisfies the
brief's emphasis on an interactive, cohesive dashboard rather than static plots.

--------------------------------------------------------------------
 FILTERS:  Sex | Region | Education Stage | [Absolute / Proportion]
--------------------------------------------------------------------
 SMALL MULTIPLES        PROJECTIONS              CLUSTER + BAYES
 Income by:              PCA scatter              Cluster profile
  - Education stage       (color = income)         table (7 rows)
  - Age group
  - Workclass group       UMAP scatter             Credible interval
  - Occupation group      (color = cluster          chart (Beta-
  - Region                 or income, toggle)        Binomial)
  - Sex
--------------------------------------------------------------------
 DETAIL TABLE: row-level drill-down for current selection
 (row_id, age, education, occupation, hours-per-week, income, cluster)
--------------------------------------------------------------------

## 3. Worksheet-to-Task-to-Data Mapping

| View | Chart type | Tasks answered | Data source | Fields used |
|---|---|---|---|---|
| Small-multiples (x6) | Horizontal bar, sorted by proportion | Q1, Q4 | `summary_income_by_<var>.csv` | grouped variable, count, proportion |
| PCA scatter | 2D scatter | Q1, Q2 | `tableau_master.csv` | PC1, PC2, income, row_id |
| UMAP scatter | 2D scatter | Q2 | `tableau_master.csv` | UMAP1, UMAP2, cluster_label, row_id |
| Cluster profile table | Text table + micro-bars | Q2 | `cluster_profile_summary.csv` | cluster_id, dominant occupation/education, income rate |
| Credible interval chart | Point + error bar (whisker) | Q3 | `bayesian_credible_intervals.csv` | subgroup, posterior mean, CI low/high, CI width |
| Detail table | Row-level table | Q1–Q4 (drill-down) | `tableau_master.csv` | row_id + all raw/derived fields |

t-SNE is included as the required second non-linear projection but shown as a
secondary/supporting sheet (stratified sample, 6,000 rows) rather than a primary
dashboard tile, since UMAP is the primary non-linear view — both are documented
so overview.md's "at least two DR techniques" requirement is met (PCA + UMAP +
t-SNE = three total, exceeding the minimum). UMAP clustering uses 7 clusters (best_k = 7, silhouette = 0.472, selected from k=3-7 search).

## 4. Dimensionality-Reduction Variable Reporting

Required explicitly by overview.md instructor feedback: "For DR plots, explicitly
report which original variables were used."

| Projection | Input variables | Parameters | Notes |
|---|---|---|---|
| PCA | age, education-num, hours-per-week, capital-gain, capital-loss, and one-hot encoded categorical groups (workclass, occupation, region, sex) | n_components=2 (for dashboard), full loadings computed separately | Loadings table already exported in Objective 4 output |
| UMAP | Same feature set as PCA | n_components=2, n_neighbors=35, min_dist=0.12, metric=euclidean, random_state=42 | Full population (48,842 rows) |
| t-SNE | Same feature set as PCA | n_components=2, perplexity=40, sample_size=6000, init=pca, learning_rate=auto, method=barnes_hut, random_state=42 | Stratified sample of 6,000 rows for tractability |

Each projection sheet will include a caption/annotation restating this variable
list directly on the dashboard (via a text tile), so a viewer never has to
guess what was fed into the projection.

## 4b. Parameter Sensitivity Sweep (UMAP / t-SNE)

Required by `docs/visualization_analysis_and_design.md`: "perform a parameter sweep
to show stability of the main cluster structure." Ran via
`code/projection_sensitivity_sweep.py` on a 12,000-row stratified sample, clustering
fixed at k=7 to match the main projection's best_k for fair comparison.

| Method | Parameter | Value | Silhouette (k=7) | Original choice |
|---|---|---|---|---|
| UMAP | n_neighbors | 25 | 0.4391 | No |
| UMAP | n_neighbors | 35 | 0.4511 | Yes |
| UMAP | n_neighbors | 50 | 0.4744 | No |
| t-SNE | perplexity | 30 | 0.4366 | No |
| t-SNE | perplexity | 40 | 0.4582 | Yes |
| t-SNE | perplexity | 50 | 0.4821 | No |

Silhouette increases modestly and monotonically with both parameters (UMAP range:
0.035; t-SNE range: 0.046), showing the cluster structure is reasonably stable rather
than highly sensitive to these choices. The original settings (UMAP n_neighbors=35,
t-SNE perplexity=40) were not the top-scoring values tested, but were retained as
balanced defaults preserving both local and global structure; this is reported
transparently rather than as a claim of global optimality. Full sweep output:
`data/projections/projection_sensitivity_sweep.csv` and `.txt`.

## 5. Interaction Design (Full Specification)

| Interaction | Mechanism | Requirement satisfied |
|---|---|---|
| Absolute vs proportion toggle | Tableau parameter (`Value Mode`) + calculated field switching between count and proportion fields | overview.md: "provide option to switch between absolute values and proportions" |
| Row-level tooltip | Tooltip on PCA/UMAP scatter shows row_id, age, education, occupation, hours-per-week, income | overview.md: "tooltips should identify corresponding points... inspect particular records" |
| Linking & brushing | Dashboard actions: selecting points in PCA/UMAP filters small-multiples and detail table via row_id | Standard VA task: cross-view exploration |
| Global filters | Filter actions on sex, region, education stage apply to all sheets simultaneously | Supports Q1, Q4 subgroup exploration |
| Cluster highlight | Clicking a cluster in the profile table highlights corresponding points in UMAP scatter | Supports Q2 |
| Credible interval hover | Hover on Bayesian chart shows posterior mean, CI bounds, and sample size (n) | Supports Q3, communicates estimate reliability |

## 6. Visual Encoding Justification (Munzner Framework)

| View | Encoding | Justification |
|---|---|---|
| Small-multiples bars | Position/length for proportion, common baseline | Position along a common scale is the most accurate perceptual channel (Munzner) — ideal for comparing income rates across categories |
| PCA/UMAP scatter | Position (x,y) for projection coords, color (hue) for income/cluster | Position encodes the 2D structure faithfully; hue is best for categorical distinction (income, cluster) with low cardinality |
| Cluster profile table | Text + small embedded bars | Precise value lookup needs text; embedded bars give quick magnitude comparison without a separate chart |
| Credible interval chart | Position + length (error bars) | Length/position is the correct channel for representing an interval and its center, minimising misread of uncertainty |

## 7. Bayesian Integration in the Dashboard

Directly satisfies overview.md's required Bayesian element:
- Uses the existing hierarchical Dirichlet-multinomial imputation diagnostics from Objective 3.
- Surfaces Beta-Binomial posterior credible intervals (mean, CI low/high, CI width, n) per subgroup, so viewers can see which subgroup estimates are reliable versus based on small samples.
- Text annotation on the dashboard explains, in one sentence, what a credible interval means for a non-technical viewer.

## 8. Requirements Coverage Checklist

Cross-check against overview.md to confirm nothing is missing at design stage.

- [x] At least two DR/projection techniques with variables + parameters documented (§4) — three provided (PCA, UMAP, t-SNE).
- [x] Bayesian method represented visually with credible intervals (§7).
- [x] Absolute vs proportion toggle (§5).
- [x] Tooltips identify corresponding row/record (§5).
- [x] Linking/brushing between views (§5).
- [x] Explicit task-to-visualisation mapping for report §4/§5 (§3).
- [x] Target users defined and tied to questions (§1).
- [x] Every analysis question has at least one view answering it (§3).
- [x] Missingness/data-quality handling reflected via Bayesian imputation panel note (§7) — full missingness table already produced in Objective 1/3 outputs, referenced not rebuilt here.
- [ ] Not covered here (belongs to later objectives): statistical/visual evaluation (Objective 8), report writing (Objective 9), packaging (Objective 10).

## 9. Open Decisions for Build (Objective 7)

- Confirm exact UMAP/t-SNE parameter values from the Objective 4 script output to populate §4's parameter cells verbatim.
- Decide dashboard canvas size (fixed vs automatic) once built in Tableau Desktop.
- Confirm color palette accessibility (colorblind-safe) for income/cluster hue encoding.
