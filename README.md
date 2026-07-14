# Visual Analytics USA — coursework workspace

This repository contains the working files for the Visual Analytics coursework based on the UCI Adult dataset.

## Current status

- Objective 1 complete: data profiling / EDA outputs in `data/summary/`
- Objective 2 complete: cleaning, semantic typing, feature engineering, and cleaned exports in `data/cleaned/`

## Reproduce the current outputs

```bash
python3 code/data_prep.py
python3 code/cleaning.py
```

If you are using the project virtual environment, run:

```bash
./.venv/bin/python code/data_prep.py
./.venv/bin/python code/cleaning.py
```

## Key outputs

- `data/summary/` — missingness tables, variable types, frequencies, plots, and EDA summary
- `data/cleaned/` — cleaned Adult dataset, missingness flags, cleaning summary, and schema metadata

