# Coursework Overview — Visual Analytics Project

Purpose
-------
This file summarises the Visual Analytics coursework specification, explains what success looks like, and provides a practical, assessment-focused checklist and implementation plan to aim for a high score (target: >= 90/100).

Deadline & Submission
---------------------
- Submission deadline: 21.07.2026
- Deliverables:
  - Packaged Tableau workbook (dashboard + worksheets) — provide as a Tableau packaged workbook (.twbx) inside the submission folder
  - Written report (≈6 pages expected, not strict) in PDF or DOCX
  - A single ZIP containing all submission files; upload to Blackboard

Dataset
-------
- Source: UCI "Adult" dataset (1994 US census) — https://archive.ics.uci.edu/ml/datasets/Adult
- Local path in this project: `data/adult/` (files: `adult.data`, `adult.test`, `adult.names`, etc.)
- Key variables: age, workclass, education, marital-status, occupation, relationship, race, sex, capital-gain, capital-loss, hours-per-week, native-country, income(>50K)

High-level goals (from brief)
-----------------------------
1. Follow a sound visual analytics process (data → analysis → visualization → evaluation).
2. Develop a visualization that reveals important patterns in the dataset.
3. Write a clear report documenting the process, methods (including Bayesian methods), justifications, and conclusions.

Required methodological elements (explicit)
------------------------------------------
- At least two dimensionality-reduction / projection techniques (examples: PCA, t-SNE, UMAP, MDS, Isomap). Show the variables used to build each projection and document parameters.
- Use Bayesian methods in some part of the analysis. Possibilities:
  - Bayesian imputation for missing values (e.g., Bayesian linear regression, hierarchical models, MICE with Bayesian priors)
  - Bayesian inference to estimate socio-economic attributes or credible intervals around predictions
  - Use posterior distributions to provide credible intervals for quantities reported in the visualisations or evaluation

Report structure and what to include (detailed guidance)
---------------------------------------------------
Follow the required sections — for each section below, I give precise content you should prepare and the evidence to include.

1. Abstract (short)
   - 100–200 words summarising the tasks, dataset, major findings, and a 1-line note about Bayesian work and projections.
   - Must describe the main findings (what the visualization reveals).

2. Introduction
   - Background and socio-economic context (why the Adult dataset matters).
   - Define intended users: e.g., policy analysts, social scientists, or public-sector planners.
   - Explicit problem statement and the analysis questions you will answer (e.g., which attributes separate high-income vs low-income groups; are there clusters by socio-economic status; what role do education and hours-worked play?).

3. Data Preparation and Abstraction
   - Describe raw files used and any filtering (which rows/columns removed and why).
   - Quantify missing values per variable (table) and show your Bayesian imputation approach: model, priors, diagnostics, and how many values changed vs original. Include code reference and reproducibility notes.
   - Create and describe derived variables (e.g., education level grouping, employment sectors, region grouping from native-country).
   - State semantic types (categorical, ordinal, interval) and units.

4. Task Definition
   - Define the exploratory tasks and end-user questions. Map each visualization/interaction to one or more tasks (e.g., compare income distributions by education; find clusters in projected space; explore credible intervals of Bayesian estimates).

5. Visualisation + Justification
   - For each figure/dashboard element, explain:
     - Task(s) it supports
     - Why chosen (theory & perception; cite Munzner where relevant)
     - Data variables used and transformations (scales, normalization, encoding)
     - Interaction design (tooltips, highlight, filtering, absolute vs proportion toggle)
   - For dimensionality reduction plots:
     - List variables used to compute projection.
     - Show parameter choices (perplexity, n_components, initialisation) and sensitivity checks.
     - Provide interpretation guidance (which variables load on principal components or which features explain clusters).

6. Conclusion
   - Clear answers to the questions posed in the Introduction.
   - What you learned about the socio-economic problem and what you learned about visualization/design.
   - Limitations and suggestions for further work.

Assessment criteria mapped to actions (how to maximise points)
-----------------------------------------------------------
Below each criterion I list concrete evidence to include and a recommended effort share.

1. Problem understanding (10 marks)
   - Evidence: explicit user description, tasks listed and justified. Short user personas. Clear problem statement.
   - Effort: concise but precise. (~5–8% of the report length allocated to this).

2. Data preparation and task analysis (15 marks)
   - Evidence: missing value counts, code for cleaning, descriptions of derived attributes, rationale for choices, diagnostics of Bayesian imputations (trace plots, posterior summaries), reproducible scripts.
   - Effort: high — show rigour and reproducibility. Include appendix with code listing or link to repository.

3. Data visualisation (50 marks)
   - Evidence: Thoughtful choice of visual encodings; multiple visualisations (including at least two projections); justification linked to perceptual principles; interactive dashboard design notes; statistical support (e.g., cluster significance, posterior intervals); properly labeled plots and legends.
   - Effort: highest: 50% of grade. Invest time refining the dashboard, interactivity, tooltips, and linking.

4. Conclusions (15 marks)
   - Evidence: clear, actionable statements; limitations; evaluation of the visualization's effectiveness; what a user should learn.
   - Effort: well-reasoned; tie to earlier tasks and evidence.

5. Presentation (10 marks)
   - Evidence: readable, coherent report, proper section/page numbers, consistent figure styling, and high-quality vector graphics where possible. Avoid screenshots-only; link to the working Tableau workbook.

Instructor feedback and tips (from previous years)
------------------------------------------------
- Ensure questions you set are actually answered.
- Provide option to switch between absolute values and proportions when relevant.
- For DR plots, explicitly report which original variables were used — otherwise the projections are hard to interpret.
- Tooltips should identify corresponding points (e.g., location or row id) so the user can inspect particular records in the projection.
- The introduction should describe the target user.
- Quantify and discuss data anomalies (missing values etc.).
- Keep the abstract concise and representative of the findings.
- Data cleaning matters.
- Use section and page numbers.
- Include references to secondary literature when relevant.

Suggested visualisation questions (examples you can adopt)
-----------------------------------------------------
- Which demographic and employment attributes are most predictive of income >50K?
- Do clusters exist in projected space that correspond to occupation, education, or country-of-origin?
- How does the distribution of hours-per-week differ across income and education groups?
- What credible intervals (Bayesian) do we have for imputed attributes or predicted proportions by groups?

Recommended dimensionality reduction plan
----------------------------------------
- Baseline: PCA (linear, fast) — report explained variance, component loadings, biplot or loadings table.
- Non-linear: t-SNE and UMAP (two different algorithms) — tune parameters (perplexity / n_neighbors) and show at least two parameter settings.
- Optional: UMAP + HDBSCAN for cluster discovery (report cluster stability across parameter sweeps).
- For each projection, produce a linked view in Tableau or export projection coordinates with row id and include tooltips linking to original variables.

Bayesian methods — clear approaches you can use
---------------------------------------------
Examples to include (choose at least one and document):
1. Bayesian imputation with a hierarchical model
   - Model: Bayesian linear regression or logistic regression with weakly informative priors for numeric/categorical predictors; implement via PyMC or Stan for a subset of variables with missingness.
   - Evidence: posterior predictive checks, trace plots, posterior summaries, and number of imputed values.
2. Bayesian classification for a derived target
   - Example: build a Bayesian logistic regression to predict income >50K, present posterior distributions for coefficients and credible intervals.
3. Use posterior predictive distributions to produce credible intervals on aggregated quantities (e.g., predicted proportion >50K in subpopulations).

Practical reproducibility checklist (what to include in the ZIP)
-----------------------------------------------------------
- `submission/` folder with:
  - `dashboard.twbx` (Tableau packaged workbook) — or clear instructions how to open live workbook
  - `report.pdf` (final report)
  - `data/` or `data-description.txt` listing data sources and small sample if licencing allows
  - `code/` folder with scripts for: cleaning, Bayesian imputation (Jupyter notebooks or .py), projection generation, and instructions to reproduce plots
  - `README.md` with exact commands to reproduce key steps (Python environment, library versions)

Suggested timeline and milestones (two-week sprint style — adapt to remaining time)
-------------------------------------------------------------------------------
- Day 1–2: Read spec & explore data; count missing values; prepare initial report outline.
- Day 3–5: Data cleaning, derive variables, baseline statistics, decide Bayesian approach.
- Day 6–9: Implement Bayesian imputation / model; run diagnostics and record results.
- Day 10–12: Generate projections (PCA + t-SNE/UMAP), sensitivity checks, compute loadings and variable contributions.
- Day 13–15: Build Tableau dashboard, implement interactions and tooltips, prepare linked views.
- Day 16–18: Write report (Abstract → Conclusion), include figures, justify visualisations using Munzner’s framework.
- Day 19–20: Final polishing, create ZIP, checklist verification, submit to Blackboard.

Practical tips to reach ≥90/100
--------------------------------
1. Answer your own questions with clear evidence — tie every figure to a task or question.
2. Put the most effort into the visualization section: high-quality interactive dashboard + rigorous justification.
3. Use Bayesian methods meaningfully (not just as an afterthought): show posterior checks and use posterior intervals in the discussion.
4. For DR, always report the variables used and provide interpretation of axes or clusters.
5. Include a replicable code appendix or repository link; graders can inspect your methods.

Next actions (short actionable list)
---------------------------------
1. Confirm route for Bayesian work (PyMC/Stan or simpler approach) and environment (Python 3.10+, PyMC3/4 recommended).
2. Start by producing variable summary and missingness table (automate with a notebook `code/data_prep.ipynb`).
3. Implement and test a Bayesian imputation on a representative variable.
4. Produce PCA and one non-linear projection and save coordinates to `data/projections/` with row id.
5. Prototype Tableau dashboard using a CSV export of cleaned + projection coordinates.

File location recommendation
---------------------------
Save this file as `docs/overview.md`. Keep `docs/` in the root of the project so it is included in the final ZIP easily.

---
Prepared for: Visual Analytics coursework (deadline 21.07.2026)

