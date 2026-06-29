"""
Lead-time sweep: at how many months ahead do ENSO / IOD add predictive value?
Runs the leakage-free forecasting setup for LEAD = 1..MAX_LEAD and reports,
per horizon, the AUC of each experiment and the gain over the rainfall-only
baseline (A). The lead where ENSO / IOD peak is their effective lead time.
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

OUT, MAX_LEAD, N_TRIALS, RS = "Results", 6, 40, 42
RAIN_LAGS = CLIM_LAGS = 6
os.makedirs(OUT, exist_ok=True)

raw = pd.read_csv("Dataset/Merged Dataset/merged_dataset.csv")
raw["date"] = pd.to_datetime(raw["date"], format="%Y-%m")
raw = raw.sort_values("date").reset_index(drop=True)
rain_base = ["rfh", "rfh_avg", "r1h", "r1h_avg", "r3h", "r3h_avg", "rfq", "r1q", "r3q"]


def build(lead):
    df = raw.copy()
    df["flood_target"] = (df["flood_count"] > 0).astype(int).shift(-lead)
    rain_cols = []
    for c in rain_base:
        for lag in range(RAIN_LAGS):
            df[f"{c}_l{lag}"] = df[c].shift(lag); rain_cols.append(f"{c}_l{lag}")
    enso, iod = [], []
    for idx in ["ONI", "SOI", "DMI"]:
        tgt = iod if idx == "DMI" else enso
        for lag in range(CLIM_LAGS):
            df[f"{idx}_l{lag}"] = df[idx].shift(lag); tgt.append(f"{idx}_l{lag}")
    m = df["date"].dt.month.shift(-lead)
    df["s_sin"], df["s_cos"] = np.sin(2*np.pi*m/12), np.cos(2*np.pi*m/12)
    season = ["s_sin", "s_cos"]
    feats = {"A": season+rain_cols, "ENSO": season+rain_cols+enso,
             "IOD": season+rain_cols+iod, "B": season+rain_cols+enso+iod}
    df = df.dropna(subset=["flood_target"]+rain_cols+enso+iod+season).reset_index(drop=True)
    df["flood_target"] = df["flood_target"].astype(int)
    return df, feats


def auc_for(df, cols, y, split):
    Xtr, Xte = df[cols].iloc[:split], df[cols].iloc[split:]
    ytr, yte = y.iloc[:split], y.iloc[split:]
    def obj(t):
        p = dict(n_estimators=t.suggest_int("n_estimators", 50, 400),
                 max_depth=t.suggest_int("max_depth", 2, 30),
                 min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 10),
                 max_features=t.suggest_categorical("max_features", ["sqrt", "log2", None]),
                 class_weight="balanced", random_state=RS)
        return cross_val_score(RandomForestClassifier(**p), Xtr, ytr, cv=5, scoring="roc_auc").mean()
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RS))
    st.optimize(obj, n_trials=N_TRIALS)
    m = RandomForestClassifier(**st.best_params, class_weight="balanced", random_state=RS).fit(Xtr, ytr)
    return roc_auc_score(yte, m.predict_proba(Xte)[:, 1])


rows = []
for lead in range(1, MAX_LEAD+1):
    df, feats = build(lead)
    y = df["flood_target"]; split = int(len(df)*0.70)
    aucs = {k: auc_for(df, c, y, split) for k, c in feats.items()}
    rows.append({"lead": lead, **{k: round(v, 4) for k, v in aucs.items()},
                 "ENSO_gain": round(aucs["ENSO"]-aucs["A"], 4),
                 "IOD_gain":  round(aucs["IOD"]-aucs["A"], 4),
                 "B_gain":    round(aucs["B"]-aucs["A"], 4)})
    print(f"  lead {lead}: A={aucs['A']:.3f}  ENSO={aucs['ENSO']:.3f}  "
          f"IOD={aucs['IOD']:.3f}  B={aucs['B']:.3f}  (n={len(df)})")

res = pd.DataFrame(rows)
print("\n" + "="*70)
print(res.to_string(index=False))
res.to_csv(f"{OUT}/forecast_lead_sweep.csv", index=False)

best_enso = res.loc[res["ENSO_gain"].idxmax()]
best_iod  = res.loc[res["IOD_gain"].idxmax()]
print(f"\n  ENSO most useful at lead = {int(best_enso['lead'])} month(s)  "
      f"(AUC gain {best_enso['ENSO_gain']:+.3f})")
print(f"  IOD  most useful at lead = {int(best_iod['lead'])} month(s)  "
      f"(AUC gain {best_iod['IOD_gain']:+.3f})")

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for k, c in [("A", "#888"), ("ENSO", "#55A868"), ("IOD", "#DD8452"), ("B", "#C44E52")]:
    ax[0].plot(res["lead"], res[k], "o-", label=k, color=c)
ax[0].set(title="Test AUC vs forecast lead", xlabel="lead (months)", ylabel="AUC")
ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].axhline(0, color="k", lw=.8)
ax[1].plot(res["lead"], res["ENSO_gain"], "o-", label="ENSO gain", color="#55A868")
ax[1].plot(res["lead"], res["IOD_gain"],  "o-", label="IOD gain",  color="#DD8452")
ax[1].set(title="AUC gain over rainfall-only baseline", xlabel="lead (months)", ylabel="ΔAUC vs A")
ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/forecast_lead_sweep.png", dpi=150); plt.close()
print(f"\n  Saved → {OUT}/forecast_lead_sweep.csv  and  .png")
