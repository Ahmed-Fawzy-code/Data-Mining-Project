# Project 6 — E-Commerce Purchase Prediction & Behavior Mining

This project analyzes the UCI Online Shoppers Purchasing Intention Dataset, compares purchase classifiers, discovers browsing-session segments, and serves real model predictions through Gradio.

## Project contents

```text
Ecommerce_Local_Gradio_App.py   Railway-ready prediction and segment interface
Ecommerce_Local_Gradio_App.ipynb  Optional notebook launcher
Project_6_Analysis.ipynb         End-to-end, reproducible project workflow
project_workflow.py              Data checks, EDA, training, clustering, and reports
requirements.txt                 Runtime and analysis dependencies
data/raw/                         Original UCI archive and CSV
data/README.md                    Dataset citation and license
models/model_bundle.joblib        Trained prediction and K-Means pipelines
results/                          Generated metrics, charts, profiles, and report
Dockerfile, railway.json          Railway deployment configuration
```

## Dataset

The project uses the UCI [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset), DOI [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q), licensed under CC BY 4.0. It contains session-level browsing and visitor attributes; `Revenue` indicates whether a session resulted in a purchase. See [data/README.md](data/README.md) for attribution.

## Reproduce the analysis

Use Python 3.13 or newer with the environment in `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
python project_workflow.py
```

The reproducible run:

- Summarizes missing values, repeated feature rows, target balance, and IQR outliers.
- Removes repeated feature rows before splitting; no conflicting target labels were found among those duplicates.
- Creates ten EDA plots with data-derived written interpretations.
- Engineers page totals, browsing duration, average duration, and browsing-share features.
- Uses a stratified holdout and cross-validation. Imputation, one-hot encoding, scaling, and feature selection are fitted inside training folds.
- Compares a dummy baseline, logistic regression, decision tree, random forest, and a feature-selected logistic model; tunes random-forest parameters using training-only cross-validation.
- Reports ROC-AUC, PR-AUC, precision, recall, F1, specificity, false-positive rate, confusion matrices, and a training-derived F1 threshold.
- Compares models with and without `PageValues`, which may not be available at the intended prediction time.
- Selects K-Means cluster count using silhouette scores and exports segment profiles.
- Saves the trained bundle and generated results to `models/` and `results/`.

The full workflow is in [Project_6_Analysis.ipynb](Project_6_Analysis.ipynb). The generated [results/project_6_summary.md](results/project_6_summary.md) contains the run's actual metrics, charts, cluster profiles, findings, and limitations; regenerate it after changing the data or code.

## Run locally

```powershell
python Ecommerce_Local_Gradio_App.py
```

Open the address printed by Gradio. The interface accepts one session at a time, shows the model's purchase probability and decision threshold, assigns a browsing segment, and compares historical segment behavior. Segment conversion rates are descriptive, not individual predictions or causal effects.

The app requires `models/model_bundle.joblib`. Rebuild it with `python project_workflow.py` if it is missing or out of date.

## Deploy on Railway

The repository includes a Dockerfile and Railway configuration. Connect the GitHub repository to Railway, generate a public domain in **Settings > Networking**, and let Railway provide `PORT`. The app binds to `0.0.0.0`, disables Gradio SSR, and does not require a separate model download. Redeploy after rebuilding the model or changing the app.

Add the final Railway URL and GitHub repository URL here before submission:

- Deployment: **add the public Railway URL**
- Repository: **add the public GitHub URL**

## Current limitations and future improvements

The analysis report prioritizes several concrete follow-ups: confirm `PageValues` availability at scoring time and compare early-session performance; validate on newer, chronological and user-grouped data; add privacy-conscious drift and latency monitoring; support batch CSV scoring; and set decision thresholds using explicit false-positive and missed-purchase costs.

The public deployment URL, complete PDF report, presentation, and 3–5 minute demonstration recording are submission deliverables that must be finalized and verified by the team. The project is observational: model predictions, feature importance, and segment conversion differences do not establish causality.
