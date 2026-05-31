"""
FloodCast — Jakarta flood-risk prediction service.

Serves a Random Forest (trained in pipeline.ipynb) behind a small web UI styled
with the Linear Portfolio Design System. Loads the model + metadata once at
startup; a single prediction runs in well under 100 ms.
"""

import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

MODELS_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
META_PATH = MODELS_DIR / "deploy_meta.json"

# Friendly labels + helper text for each model feature (keeps the UI readable).
FEATURE_LABELS = {
    "rfh": ("10-day rainfall", "Dekadal rainfall total (mm)"),
    "rfh_avg": ("10-day rainfall — normal", "Long-term average for the dekad (mm)"),
    "r1h": ("1-month rainfall", "Rolling 1-month rainfall (mm)"),
    "r1h_avg": ("1-month rainfall — normal", "Long-term 1-month average (mm)"),
    "r3h": ("3-month rainfall", "Rolling 3-month rainfall (mm)"),
    "r3h_avg": ("3-month rainfall — normal", "Long-term 3-month average (mm)"),
    "rfq": ("10-day rainfall anomaly", "Rainfall vs normal, % (100 = normal)"),
    "r1q": ("1-month rainfall anomaly", "1-month rainfall vs normal, %"),
    "r3q": ("3-month rainfall anomaly", "3-month rainfall vs normal, %"),
    "DMI_lag1": ("IOD (DMI) — 1 month ago", "Dipole Mode Index, lag 1"),
    "DMI_lag2": ("IOD (DMI) — 2 months ago", "Dipole Mode Index, lag 2"),
    "DMI_lag3": ("IOD (DMI) — 3 months ago", "Dipole Mode Index, lag 3"),
    "DMI_lag4": ("IOD (DMI) — 4 months ago", "Dipole Mode Index, lag 4"),
    "DMI_lag5": ("IOD (DMI) — 5 months ago", "Dipole Mode Index, lag 5"),
    "DMI_lag6": ("IOD (DMI) — 6 months ago", "Dipole Mode Index, lag 6"),
    "ONI_lag1": ("ENSO (ONI) — 1 month ago", "Oceanic Niño Index, lag 1"),
    "ONI_lag2": ("ENSO (ONI) — 2 months ago", "Oceanic Niño Index, lag 2"),
    "ONI_lag3": ("ENSO (ONI) — 3 months ago", "Oceanic Niño Index, lag 3"),
    "ONI_lag4": ("ENSO (ONI) — 4 months ago", "Oceanic Niño Index, lag 4"),
    "ONI_lag5": ("ENSO (ONI) — 5 months ago", "Oceanic Niño Index, lag 5"),
    "ONI_lag6": ("ENSO (ONI) — 6 months ago", "Oceanic Niño Index, lag 6"),
    "SOI_lag1": ("ENSO (SOI) — 1 month ago", "Southern Oscillation Index, lag 1"),
    "SOI_lag2": ("ENSO (SOI) — 2 months ago", "Southern Oscillation Index, lag 2"),
    "SOI_lag3": ("ENSO (SOI) — 3 months ago", "Southern Oscillation Index, lag 3"),
    "SOI_lag4": ("ENSO (SOI) — 4 months ago", "Southern Oscillation Index, lag 4"),
    "SOI_lag5": ("ENSO (SOI) — 5 months ago", "Southern Oscillation Index, lag 5"),
    "SOI_lag6": ("ENSO (SOI) — 6 months ago", "Southern Oscillation Index, lag 6"),
}

MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


def load_artifacts():
    """Load model + metadata. Returns (model, meta) or (None, None) if absent."""
    if not MODEL_PATH.exists() or not META_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    return model, meta


def build_groups(meta):
    """Split the model's features into UI groups (month handled separately)."""
    rain, climate = [], []
    for feat in meta["features"]:
        if feat in ("month_sin", "month_cos"):
            continue
        label, hint = FEATURE_LABELS.get(feat, (feat, ""))
        fm = meta["feature_meta"][feat]
        # Slider step ~ 1% of the range, rounded to something sensible.
        span = max(fm["max"] - fm["min"], 1e-6)
        step = round(span / 100, 4) or 0.01
        item = {"key": feat, "label": label, "hint": hint,
                "min": fm["min"], "max": fm["max"],
                "default": fm["median"], "step": step}
        (climate if feat.startswith(("DMI", "ONI", "SOI")) else rain).append(item)
    groups = []
    if rain:
        groups.append({"id": "rainfall", "title": "Rainfall",
                       "eyebrow": "Hydrometeorology", "items": rain})
    if climate:
        groups.append({"id": "climate", "title": "Climate indices",
                       "eyebrow": "Teleconnections", "items": climate})
    return groups


app = Flask(__name__)
MODEL, META = load_artifacts()

# Build a SHAP explainer once at startup so each request gets true, signed
# per-prediction attribution (which feature raised vs. lowered this estimate).
EXPLAINER = None
if MODEL is not None:
    try:
        import shap
        EXPLAINER = shap.TreeExplainer(MODEL)
    except Exception:
        EXPLAINER = None  # fall back to global SHAP weights if shap is unavailable


def explain(X):
    """Return [(feature, signed_contribution)] for the single-row frame X."""
    if EXPLAINER is None:
        return None
    sv = EXPLAINER.shap_values(X)
    if isinstance(sv, list):          # old API: [class0, class1]
        arr = sv[1][0]
    elif getattr(sv, "ndim", 2) == 3:  # new API: (samples, features, classes)
        arr = sv[0, :, 1]
    else:
        arr = sv[0]
    return list(zip(X.columns, [float(v) for v in arr]))


@app.route("/")
def index():
    if META is None:
        return render_template("missing.html")
    groups = build_groups(META)
    # Top global drivers (by SHAP) for the explainer panel.
    shap = META.get("shap_importance", {})
    top_drivers = sorted(shap.items(), key=lambda kv: kv[1], reverse=True)[:6]
    return render_template(
        "index.html",
        meta=META, groups=groups, months=MONTHS,
        examples=META.get("examples", []),
        feature_labels=FEATURE_LABELS,
        top_drivers=top_drivers,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"error": "Model not loaded. Add models/ artifacts."}), 503

    start = time.perf_counter()
    payload = request.get_json(silent=True) or {}
    month = int(payload.get("month", 1))
    values = payload.get("values", {})

    # Assemble the feature vector in the exact training order.
    row = {}
    for feat in META["features"]:
        if feat == "month_sin":
            row[feat] = math.sin(2 * math.pi * month / 12)
        elif feat == "month_cos":
            row[feat] = math.cos(2 * math.pi * month / 12)
        else:
            fm = META["feature_meta"][feat]
            try:
                row[feat] = float(values.get(feat, fm["median"]))
            except (TypeError, ValueError):
                row[feat] = fm["median"]

    X = pd.DataFrame([row])[META["features"]]
    proba = float(MODEL.predict_proba(X)[0, 1])
    label = "Flood likely" if proba >= 0.5 else "Low flood risk"

    # Per-feature drivers. Prefer true SHAP attribution; fall back to a global-
    # weight × deviation heuristic if the explainer is unavailable.
    contributions = explain(X)
    if contributions is None:
        weights = META.get("shap_importance", {})
        contributions = []
        for feat, weight in weights.items():
            if feat not in row:
                continue
            fm = META["feature_meta"][feat]
            span = max(fm["max"] - fm["min"], 1e-6)
            contributions.append((feat, weight * (row[feat] - fm["median"]) / span))

    drivers = []
    for feat, contribution in contributions:
        if feat in ("month_sin", "month_cos"):
            continue  # seasonality isn't user-actionable; keep the list practical
        drivers.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, (feat, ""))[0],
            "value": round(row[feat], 3),
            "score": round(contribution, 5),
            "direction": "up" if contribution >= 0 else "down",
        })
    drivers.sort(key=lambda d: abs(d["score"]), reverse=True)

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return jsonify({
        "probability": round(proba, 4),
        "percent": round(proba * 100, 1),
        "label": label,
        "is_flood": proba >= 0.5,
        "drivers": drivers[:6],
        "latency_ms": latency_ms,
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
