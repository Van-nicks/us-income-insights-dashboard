# Visualization Analysis & Design — Reference Summary (Munzner)

Purpose
-------
This reference summarises the key, assessment-relevant concepts from Tamara Munzner's Visualization Analysis and Design. It is tuned to support the coursework: justification of design choices, task-data mapping, and evaluation. Use these notes to ground the Visualisation + Justification section of the report.

High-level summary
------------------
- Munzner presents a pragmatic nested model for visualization design and evaluation composed of four levels: domain problem characterization → data/operation abstraction → encoding/interaction design → algorithmic implementation and complexity. Use this model to structure your design decisions and the explanation in your report.

The Nested Model and how to use it in the coursework
----------------------------------------------------
1. Domain problem (why?)
   - Describe the socio-economic problem context (Adult dataset; income inequality; policy or research questions).
   - For the report: present a concise user persona and top-level goals.

2. Data/operation abstraction (what?)
   - Translate raw variables into abstractions used in tasks. Example: group `education` into ordinal levels; treat `native-country` as region categories.
   - Identify task types: overview, search, comparison, correlation, cluster detection, outlier detection.

3. Encoding/interaction design (how?)
   - Choose encodings by task type and data type. Consider perceptual effectiveness (position > length > angle > area > color luminance).
   - Interaction: linking & brushing, filtering, tooltips, zoom & pan, selection — map interactions to user tasks.

4. Algorithm/implementation (with complexity)
   - For DR and Bayesian analysis, document algorithmic choices and computational costs. Include parameter settings and sensitivity checks.

Task taxonomy — mapping tasks to visual encodings
------------------------------------------------
- Comparison tasks: bar charts, dot plots, small multiples, boxplots.
- Distribution tasks: histograms, KDE plots, violin plots.
- Correlation tasks: scatterplots, scatterplot matrices, scatter + regression overlays.
- Clustering / pattern discovery: DR plots (PCA, t-SNE, UMAP) with cluster overlays, color encoding of cluster labels or categorical variables.
- Ranking / filtering: interactive tables, sorted bar charts, lasso selection on DR plots.

Visual encoding principles (practical notes)
------------------------------------------
- Use position/length for quantitative values when possible; use color hue for nominal categories and color luminance for ordered or quantitative variables.
- Avoid using area or angle to represent precise quantitative differences; if used, provide clear legends and annotations.
- Color considerations:
  - Categorical: qualitative palettes (ColorBrewer Set1/Set2)
  - Sequential: single-hue with luminance progression (for quantities)
  - Diverging: for values centered on a meaningful midpoint (e.g., difference from mean)
  - Always consider colorblind-safe palettes and include alternative encodings (shape/texture) if necessary.
- Use preattentive attributes (color, orientation, size) to make key items pop; but reserve them for small numbers of categories.

Perception & cognition recommendations
-------------------------------------
- Reduce cognitive load: present one main question per view; use small multiples rather than overloaded legend-driven plots.
- Highlight comparisons by aligning axes, using shared scales where comparisons are required.
- Tooltips and linked detail views help reduce overplotting in DR plots and allow exact inspection of records.

Dimensionality reduction: concrete guidance for the coursework
-----------------------------------------------------------
- Always document exactly which original variables were used to compute the projections (important: graders flagged this as missing in prior years).
- For PCA: report explained variance per component, component loadings (top contributing variables) and a biplot or a table of loadings.
- For t-SNE/UMAP: report parameter settings and perform a parameter sweep to show stability of the main cluster structure (e.g., two or three parameter sets shown as supplementary figures).
- Interpretation: do not treat DR coordinates as direct variables — instead present them as an exploratory summary and support cluster interpretation by plotting original variables aggregated by cluster.
- Provide linking: every DR point should link to original variable values via hover or an inspector table.

Interaction design and implementation notes
-----------------------------------------
- Linking & brushing: implement cross-filtering between projection and summary views (histogram, boxplot, bar chart).
- Tooltips: include an identifier, primary attributes (age, education, occupation, income), and link to imputation status (if imputed values are shown)
- Absolute vs proportion switch: provide a toggle to switch axes/aggregations between raw counts and normalized proportions when comparing groups.

Evaluation strategies (how to show your viz works)
------------------------------------------------
1. Analytical evaluation (quantitative):
   - Report quantitative measures like cluster silhouette scores, explained variance, statistical tests for group differences (with p-values or Bayesian credible intervals).
   - For Bayesian imputation, present posterior predictive checks and credible intervals for imputed values.
2. Insight-based evaluation:
   - Demonstrate examples of insights discovered (short case studies) and how the dashboard helped answer the defined tasks.
3. User-task alignment:
   - For each primary visual, list the tasks it supports and evidence that interaction satisfies those tasks.

How to write the Visualisation Justification section (practical sentences)
------------------------------------------------------------------------
- Example (task → encoding): "To support task T (compare income across education levels), we use a grouped bar chart with aligned position encoding because position encodings are the most accurate for quantitative comparison (Munzner, Ch. 6)." 
- Example (DR justification): "We apply PCA to provide an initial linear projection and report component loadings to retain interpretability; we complement this with UMAP to reveal non-linear cluster structure and validate clusters by examining original variables distributions per cluster." 

Recommended citations (short)
-----------------------------
- Munzner, Tamara. Visualization Analysis and Design. CRC Press, 2014.
- Cleveland, W. & McGill — for perceptual ranking
- Heer, Bostock, & others on interaction and DR (selected articles when used)

Practical checklist for the report (what to cite and include)
-----------------------------------------------------------
- State the nested-model steps explicitly when justifying each design decision.
- For every visualization: list variables used, encoding choice, perceptual justification, and tasks supported.
- For DR: list original variables used to compute projection, show parameter settings and sensitivity results, and provide interpretation via variable loadings or conditional distributions.
- For Bayesian work: show model specification, priors, diagnostic plots, and credible intervals used in conclusions.

Appendix: short glossary
------------------------
- Encoding: mapping data attributes to visual attributes (position, color, size).
- Preattentive: visual attributes processed rapidly (color, orientation) that can be detected without focused attention.
- Nested model: structured design model (domain → data → encoding → algorithm).

Use this document as the canonical reference for justifications in the Visualisation section of your report and to check that each figure explicitly supports a task in your Task Definition.

---
Prepared as a coursework design reference — use snippets directly in your report's Visualisation Justification section and cite Munzner (2014).

