"""
TRUE FORECASTING variant of pipeline.py
---------------------------------------
Predicts whether a flood will occur LEAD months in the FUTURE, using only
information available at the forecast origin (no same-month leakage):

    flood(t + LEAD)  ≈  f( rainfall(t … t-RAIN_LAGS+1),
                           climate(t … t-CLIM_LAGS+1),
                           season(t + LEAD) )      ← calendar month is known ahead

Set LEAD = 1 for next-month forecasting, 2 for two months ahead, etc.
Same 4 experiments as pipeline.py: A (no climate) / +ENSO / +IOD / B (both).
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report)
from sklearn.model_selection import cross_val_score

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

OUT          = "Results"
os.makedirs(OUT, exist_ok=True)

LEAD         = 1        # forecast horizon in months (1 = next month)
RAIN_LAGS    = 6        # months of rainfall history available at origin
CLIM_LAGS    = 6        # months of climate-index history available at origin
N_TRIALS     = 50
RANDOM_STATE = 42

# ══════════════════════════════════════════════════════════════════════════════
# Feature engineering — everything referenced to the forecast ORIGIN month t
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print(f"TRUE FORECASTING — predicting flood {LEAD} month(s) ahead")
print("=" * 60)

df = pd.read_csv("Merged Dataset/merged_dataset.csv")
df["date"] = pd.to_datetime(df["date"], format="%Y-%m")
df = df.sort_values("date").reset_index(drop=True)

flood_now = (df["flood_count"] > 0).astype(int)

# TARGET: flood LEAD months in the future, aligned to origin row t
df["flood_target"] = flood_now.shift(-LEAD)

rain_base = ["rfh", "rfh_avg", "r1h", "r1h_avg", "r3h", "r3h_avg", "rfq", "r1q", "r3q"]

# Rainfall history: current origin month (lag0) + lags 1..RAIN_LAGS-1  (all ≤ t)
rain_cols = []
for col in rain_base:
    df[f"{col}_lag0"] = df[col]
    rain_cols.append(f"{col}_lag0")
    for lag in range(1, RAIN_LAGS):
        df[f"{col}_lag{lag}"] = df[col].shift(lag)
        rain_cols.append(f"{col}_lag{lag}")

# Climate history: current origin month (lag0) + lags 1..CLIM_LAGS-1 (all ≤ t)
enso_cols, iod_cols = [], []
for idx in ["ONI", "SOI", "DMI"]:
    df[f"{idx}_lag0"] = df[idx]
    target_list = iod_cols if idx == "DMI" else enso_cols
    target_list.append(f"{idx}_lag0")
    for lag in range(1, CLIM_LAGS):
        df[f"{idx}_lag{lag}"] = df[idx].shift(lag)
        target_list.append(f"{idx}_lag{lag}")
climate_cols = enso_cols + iod_cols

# Season of the TARGET month (t + LEAD) — calendar is known in advance, no leakage
target_month = df["date"].dt.month.shift(-LEAD)
df["tgt_month_sin"] = np.sin(2 * np.pi * target_month / 12)
df["tgt_month_cos"] = np.cos(2 * np.pi * target_month / 12)
season_cols = ["tgt_month_sin", "tgt_month_cos"]

df = df.dropna(subset=["flood_target"] + rain_cols + climate_cols + season_cols).reset_index(drop=True)
df["flood_target"] = df["flood_target"].astype(int)

print(f"  Records usable        : {len(df)}  ({df['date'].min():%Y-%m} – {df['date'].max():%Y-%m} origins)")
print(f"  Positive (flood ahead): {df['flood_target'].sum()}  |  Negative: {(df['flood_target']==0).sum()}")
print(f"  Rainfall features     : {len(rain_cols)}  |  Climate features: {len(climate_cols)}\n")

# ══════════════════════════════════════════════════════════════════════════════
# Experiments  (A = no climate, +ENSO, +IOD, B = both)
# ══════════════════════════════════════════════════════════════════════════════
FEATURE_SETS = {
    "A (no climate)":   season_cols + rain_cols,
    "ENSO (+ENSO)":     season_cols + rain_cols + enso_cols,
    "IOD (+IOD)":       season_cols + rain_cols + iod_cols,
    "B (+ENSO+IOD)":    season_cols + rain_cols + climate_cols,
}

y     = df["flood_target"]
split = int(len(df) * 0.70)
y_train, y_test = y.iloc[:split], y.iloc[split:]
print(f"  Train / Test : {len(y_train)} / {len(y_test)}  (70/30 chronological)\n")

def split_X(cols):
    X = df[cols]
    return X.iloc[:split], X.iloc[split:]

# ══════════════════════════════════════════════════════════════════════════════
# Bayesian-optimised Random Forest per experiment
# ══════════════════════════════════════════════════════════════════════════════
def make_objective(Xtr, ytr):
    def objective(trial):
        params = dict(
            n_estimators      = trial.suggest_int("n_estimators",      50, 500),
            max_depth         = trial.suggest_int("max_depth",          2,  30),
            min_samples_split = trial.suggest_int("min_samples_split",  2,  20),
            min_samples_leaf  = trial.suggest_int("min_samples_leaf",   1,  10),
            max_features      = trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
            class_weight      = "balanced",
            random_state      = RANDOM_STATE,
        )
        return cross_val_score(RandomForestClassifier(**params), Xtr, ytr,
                               cv=5, scoring="roc_auc").mean()
    return objective

def tune(Xtr, ytr):
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(make_objective(Xtr, ytr), n_trials=N_TRIALS)
    return study.best_params | {"class_weight": "balanced", "random_state": RANDOM_STATE}

results = []
for name, cols in FEATURE_SETS.items():
    Xtr, Xte = split_X(cols)
    print(f"  Optimising  {name:<16} ({len(cols)} features) …")
    model = RandomForestClassifier(**tune(Xtr, y_train))
    model.fit(Xtr, y_train)
    pred  = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    row = {
        "experiment": name,
        "accuracy":   round(accuracy_score(y_test, pred), 4),
        "f1":         round(f1_score(y_test, pred, zero_division=0), 4),
        "auc":        round(roc_auc_score(y_test, proba), 4),
    }
    results.append(row | {"_pred": pred})
    print(f"    Acc={row['accuracy']:.4f}  F1={row['f1']:.4f}  AUC={row['auc']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# Summary + research-question answer
# ══════════════════════════════════════════════════════════════════════════════
res_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
print("\n" + "=" * 60)
print(f"FORECAST RESULTS  (LEAD = {LEAD} month)")
print("=" * 60)
print(res_df.to_string(index=False))
res_df.to_csv(f"{OUT}/forecast_results_lead{LEAD}.csv", index=False)

auc_A = res_df.loc[res_df["experiment"].str.startswith("A"), "auc"].iloc[0]
auc_B = res_df.loc[res_df["experiment"].str.startswith("B"), "auc"].iloc[0]
print(f"\n  Climate-index AUC gain (B - A): {auc_B - auc_A:+.4f}  "
      f"→ {'climate helps' if auc_B > auc_A else 'no improvement'} at {LEAD}-month lead")

best = res_df.loc[res_df["auc"].idxmax()]
best_pred = next(r["_pred"] for r in results if r["experiment"] == best["experiment"])
print(f"\n  Best: {best['experiment']}  (AUC={best['auc']})")
print(classification_report(y_test, best_pred, target_names=["No Flood", "Flood"]))

# Bar chart
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
colors = ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]
for ax, metric in zip(axes, ["accuracy", "f1", "auc"]):
    ax.bar(res_df["experiment"], res_df[metric], color=colors, edgecolor="black")
    ax.set_title(metric.upper(), fontweight="bold")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    for i, v in enumerate(res_df[metric]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
plt.suptitle(f"Flood Forecast {LEAD} Month(s) Ahead — Tuned RF (no same-month leakage)",
             fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/forecast_results_lead{LEAD}.png", dpi=150)
plt.close()
print(f"\n  Saved → {OUT}/forecast_results_lead{LEAD}.csv  and  .png")
