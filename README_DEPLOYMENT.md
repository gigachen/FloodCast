# FloodCast — Deployment

A Flask web app that serves the Jakarta flood-risk Random Forest behind a UI
styled with the **Linear Portfolio Design System** (near-black canvas, lavender
accent, Inter / JetBrains Mono, 1px hairlines). A single prediction runs in
well under the 100 ms latency requirement.

```
app.py                 Flask server (loads model once, /predict endpoint)
templates/
  index.html           main UI
  missing.html         shown if model artifacts are absent
static/
  style.css            Linear design-system tokens + components
  app.js               sliders, example autofill, fetch → render
models/
  best_model.joblib    trained Random Forest   ← produced by pipeline.ipynb
  deploy_meta.json     feature ranges, SHAP weights, example months, metrics
requirements.txt
```

## 1. Train the model (Google Colab)

The current `models/` folder holds **placeholder** artifacts (a quick fit) so the
app runs out of the box. Replace them with the real ones:

1. Open `pipeline.ipynb` in Google Colab.
2. Run the **Setup** cell (installs `optuna` + `shap`).
3. When prompted, upload `Merged Dataset/merged_dataset.csv`.
4. Run all cells. The final cell downloads **`models.zip`**.
5. Unzip it into this project so you have `models/best_model.joblib` and
   `models/deploy_meta.json`.

## 2. Run the app locally

```bash
pip install -r requirements.txt
python3 app.py
# open http://127.0.0.1:5000
```

Pick a month, adjust the rainfall and IOD (DMI) sliders — or click a real
historical month to autofill — then **Predict flood risk**. The result shows a
calibrated probability, a flood / low-risk status pill, the top SHAP drivers for
that prediction, and the measured latency.

## 3. Endpoints

| Method | Path       | Purpose                                            |
|--------|------------|----------------------------------------------------|
| GET    | `/`        | UI                                                 |
| POST   | `/predict` | JSON `{month, values:{feature:…}}` → probability   |
| GET    | `/health`  | `{status, model_loaded}`                           |

`/predict` computes `month_sin`/`month_cos` server-side and fills any omitted
feature with its training median, so partial inputs are valid.

## 4. Hosting options

- **Local demo** — `python3 app.py` (above).
- **Shared link** — `pip install gunicorn && gunicorn -w 2 app:app` behind any
  host (Render, Railway, Fly.io, PythonAnywhere). Set the start command to
  `gunicorn app:app`.
- The model loads once at startup; per-request work is a single RF inference plus
  a one-row SHAP attribution (~8–20 ms on a laptop).

## Notes

- Classical ML only (scikit-learn Random Forest) — no deep learning.
- `Inter` substitutes for Linear Display/Text and `JetBrains Mono` for Linear
  Mono (Linear's cuts aren't publicly distributed), per the design system README.
