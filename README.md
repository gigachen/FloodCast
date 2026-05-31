# Enhancing Lead-Time Flood Forecasting in Jakarta via Random Forest with ENSO and IOD Teleconnection Features

Machine Learning Final Project — COMP6577001, Bina Nusantara University.

A classical-ML pipeline that predicts monthly flood occurrence in DKI Jakarta from
rainfall and large-scale climate teleconnection indices (ENSO: ONI/SOI, IOD: DMI),
plus a deployed web app that serves the trained model.

## Highlights

- **Model:** Random Forest, hyperparameter-tuned with Bayesian Optimization (Optuna, TPE).
- **Best configuration:** rainfall + seasonality + lagged **IOD (DMI)** features — **AUC 0.724**, F1 0.687, accuracy 0.656 on a chronological 30% hold-out.
- **Key finding:** IOD (DMI) improves flood prediction while Pacific ENSO indices do not; the 2-month-lagged DMI (`DMI_lag2`) is the most informative teleconnection feature.
- **Deployment:** Flask app, real-time prediction in <20 ms, styled with a Linear-inspired design system.

## Repository structure

```
pipeline.ipynb          End-to-end training notebook (Colab-ready):
                        feature engineering → baseline RF → Bayesian Optimization →
                        evaluation → SHAP → research answers → saves models/
merge_dataset.py        Builds Merged Dataset/ from the cleaned sources
model_comparison.py     Supplementary model comparison experiments
forecast_pipeline.py    Lead-time forecasting experiment
forecast_sweep.py       Forecast lead-time sweep (1–6 months)

Clean Dataset/          Cleaned source CSVs (rainfall + climate indices)
Trimmed Dataset/        Trimmed/aligned sources
Merged Dataset/         Final merged monthly table used for modeling
Results/                Generated metrics, plots, SHAP outputs
models/                 Trained models + deploy_meta.json (from pipeline.ipynb)

app.py                  Flask deployment server
templates/, static/     Web UI (Linear design system)
requirements.txt
README_DEPLOYMENT.md    How to run / host the app
```

## Quick start

**Train** (Google Colab): open `pipeline.ipynb`, run all cells, download `models.zip`,
and unzip into `models/`. See `README_DEPLOYMENT.md`.

**Run the app:**

```bash
pip install -r requirements.txt
python3 app.py        # → http://127.0.0.1:5000
```

## Data sources

- Flood occurrences — BNPB DIBI
- Rainfall — CHIRPS (HDX)
- ENSO indices (ONI, SOI) and IOD index (DMI) — NOAA

## Method

Only classical machine learning is used (scikit-learn Random Forest). Climate
indices are added as lagged features (1–6 months) to capture the delayed
teleconnection influence on regional rainfall. Models are compared across four
feature sets — baseline, +ENSO, +IOD, +both — under untuned and Bayesian-optimized
conditions, and interpreted with SHAP.
