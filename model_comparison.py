"""
Model Comparison: RF vs LR (L1/L2) vs SVM (linear/RBF)
Each model runs twice:
  - Baseline : seasonality + rainfall only
  - Full     : baseline + current ONI/SOI/DMI + lags 1-6
Chronological 70/30 split | StandardScaler | Bayesian Optimisation (Optuna)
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
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_score, recall_score, classification_report)
from sklearn.model_selection import cross_val_score

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

OUT      = "Results"
N_TRIALS = 50
RS       = 42
os.makedirs(OUT, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 1. Feature sets
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv("Results/engineered_dataset.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

season_cols = ["month_sin", "month_cos"]
rain_cols   = ["rfh", "rfh_avg", "r1h", "r1h_avg",
               "r3h", "r3h_avg", "rfq", "r1q", "r3q"]
enso_cols   = (["ONI", "SOI"] +
               [f"{idx}_lag{l}" for idx in ["ONI","SOI"] for l in range(1, 7)])
iod_cols    = (["DMI"] +
               [f"DMI_lag{l}" for l in range(1, 7)])
climate_cols = enso_cols + iod_cols

FEATURE_SETS = {
    "Baseline":   season_cols + rain_cols,
    "Base+ENSO":  season_cols + rain_cols + enso_cols,
    "Base+IOD":   season_cols + rain_cols + iod_cols,
    "Full":       season_cols + rain_cols + climate_cols,
}

y     = df["flood"]
split = int(len(df) * 0.70)
y_train, y_test = y.iloc[:split], y.iloc[split:]

def make_splits(cols):
    X = df[cols]
    Xtr_raw, Xte_raw = X.iloc[:split], X.iloc[split:]
    sc = StandardScaler()
    return sc.fit_transform(Xtr_raw), sc.transform(Xte_raw)

splits = {name: make_splits(cols) for name, cols in FEATURE_SETS.items()}

for name, cols in FEATURE_SETS.items():
    print(f"  {name:<12}: {len(cols)} features")
print(f"\nTrain / Test : {len(y_train)} / {len(y_test)}  (70/30 chronological)\n")

# ══════════════════════════════════════════════════════════════════════════════
# 2. Helpers
# ══════════════════════════════════════════════════════════════════════════════
def evaluate(name, model, Xtr, Xte, ytr, yte):
    model.fit(Xtr, ytr)
    pred  = model.predict(Xte)
    proba = (model.predict_proba(Xte)[:, 1]
             if hasattr(model, "predict_proba")
             else model.decision_function(Xte))
    return {
        "model":     name,
        "accuracy":  round(accuracy_score(yte, pred),       4),
        "precision": round(precision_score(yte, pred, zero_division=0), 4),
        "recall":    round(recall_score(yte, pred, zero_division=0),    4),
        "f1":        round(f1_score(yte, pred, zero_division=0),        4),
        "auc":       round(roc_auc_score(yte, proba),       4),
        "_model": model, "_pred": pred, "_proba": proba,
    }

def run_study(obj_fn, n_trials=N_TRIALS):
    s = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=RS))
    s.optimize(obj_fn, n_trials=n_trials)
    return s.best_params

# ══════════════════════════════════════════════════════════════════════════════
# 3. Bayesian objectives per model type
# ══════════════════════════════════════════════════════════════════════════════
def obj_rf(Xtr, ytr):
    def fn(trial):
        p = dict(
            n_estimators      = trial.suggest_int("n_estimators",      50, 500),
            max_depth         = trial.suggest_int("max_depth",           2,  30),
            min_samples_split = trial.suggest_int("min_samples_split",   2,  20),
            min_samples_leaf  = trial.suggest_int("min_samples_leaf",    1,  10),
            max_features      = trial.suggest_categorical("max_features", ["sqrt","log2",None]),
            class_weight      = "balanced", random_state = RS,
        )
        return cross_val_score(RandomForestClassifier(**p), Xtr, ytr,
                               cv=5, scoring="roc_auc").mean()
    return fn

def obj_lr(Xtr, ytr, penalty):
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    def fn(trial):
        C = trial.suggest_float("C", 1e-3, 100, log=True)
        clf = LogisticRegression(penalty=penalty, C=C, solver=solver,
                                 class_weight="balanced", max_iter=2000, random_state=RS)
        return cross_val_score(clf, Xtr, ytr, cv=5, scoring="roc_auc").mean()
    return fn

def obj_svm(Xtr, ytr, kernel):
    def fn(trial):
        C = trial.suggest_float("C", 1e-2, 100, log=True)
        kw = dict(kernel=kernel, C=C, class_weight="balanced",
                  probability=True, random_state=RS)
        if kernel == "rbf":
            kw["gamma"] = trial.suggest_float("gamma", 1e-4, 1.0, log=True)
        return cross_val_score(SVC(**kw), Xtr, ytr, cv=5, scoring="roc_auc").mean()
    return fn

# ══════════════════════════════════════════════════════════════════════════════
# 4. Run all models on both feature sets
# ══════════════════════════════════════════════════════════════════════════════
MODEL_DEFS = [
    ("Random Forest",            "RF"),
    ("Logistic Regression L1",   "LR-L1"),
    ("Logistic Regression L2",   "LR-L2"),
    ("SVM Linear",               "SVM-Lin"),
    ("SVM RBF",                  "SVM-RBF"),
]

results = []

for (full_name, short), (label, (Xtr, Xte)) in [
    (m, feat)
    for m in MODEL_DEFS
    for feat in splits.items()
]:
    tag = f"{full_name} — {label}"
    print(f"  Optimising {tag} …")

    if "Random Forest" in full_name:
        bp = run_study(obj_rf(Xtr, y_train))
        model = RandomForestClassifier(**bp, class_weight="balanced", random_state=RS)

    elif "L1" in full_name:
        bp = run_study(obj_lr(Xtr, y_train, "l1"))
        model = LogisticRegression(penalty="l1", C=bp["C"], solver="liblinear",
                                   class_weight="balanced", max_iter=2000, random_state=RS)
    elif "L2" in full_name:
        bp = run_study(obj_lr(Xtr, y_train, "l2"))
        model = LogisticRegression(penalty="l2", C=bp["C"], solver="lbfgs",
                                   class_weight="balanced", max_iter=2000, random_state=RS)
    elif "Linear" in full_name:
        bp = run_study(obj_svm(Xtr, y_train, "linear"))
        model = SVC(kernel="linear", C=bp["C"], class_weight="balanced",
                    probability=True, random_state=RS)
    else:  # RBF
        bp = run_study(obj_svm(Xtr, y_train, "rbf"))
        model = SVC(kernel="rbf", C=bp["C"], gamma=bp["gamma"],
                    class_weight="balanced", probability=True, random_state=RS)

    res = evaluate(tag, model, Xtr, Xte, y_train, y_test)
    res["short"]    = short
    res["features"] = label
    results.append(res)
    print(f"    Acc={res['accuracy']:.4f}  F1={res['f1']:.4f}  AUC={res['auc']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# 5. Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("FINAL COMPARISON")
print("=" * 70)

df_res = pd.DataFrame([
    {k: v for k, v in r.items() if not k.startswith("_")}
    for r in results
])
print(df_res[["model","accuracy","precision","recall","f1","auc"]].to_string(index=False))
df_res.to_csv(f"{OUT}/model_comparison.csv", index=False)

best = df_res.loc[df_res["auc"].idxmax()]
print(f"\nBest by AUC: {best['model']}  (AUC={best['auc']})")

best_obj = next(r for r in results if r["model"] == best["model"])
print(f"\nClassification Report — {best['model']}:")
print(classification_report(y_test, best_obj["_pred"],
                             target_names=["No Flood","Flood"]))

# ══════════════════════════════════════════════════════════════════════════════
# 6. Grouped bar chart: Baseline vs Full per model, for AUC / Acc / F1
# ══════════════════════════════════════════════════════════════════════════════
model_order  = ["RF", "LR-L1", "LR-L2", "SVM-Lin", "SVM-RBF"]
feat_order   = ["Baseline", "Base+ENSO", "Base+IOD", "Full"]
metrics      = ["accuracy", "f1", "auc"]
metric_labels= ["Accuracy", "F1-Score", "AUC"]
feat_colors  = ["#7EB8D4", "#FB923C", "#C084FC", "#E07B54"]

x     = np.arange(len(model_order))
n     = len(feat_order)
width = 0.18

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
for ax, metric, mlabel in zip(axes, metrics, metric_labels):
    pivot = df_res.pivot(index="short", columns="features", values=metric)
    all_vals = []
    bars_list = []
    for i, (feat, color) in enumerate(zip(feat_order, feat_colors)):
        vals = [pivot.loc[m, feat] for m in model_order]
        offset = (i - (n-1)/2) * width
        b = ax.bar(x + offset, vals, width, label=feat,
                   color=color, edgecolor="black", linewidth=0.6)
        bars_list.append((b, vals))
        all_vals.extend(vals)

    ax.set_ylim(max(0, min(all_vals) - 0.06), min(1.0, max(all_vals) + 0.10))
    ax.set_xticks(x)
    ax.set_xticklabels(model_order, fontsize=9)
    ax.set_title(mlabel, fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b, vals in bars_list:
        for bar, val in zip(b, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=6.5)

plt.suptitle("Baseline vs Base+ENSO vs Base+IOD vs Full — All Models\n"
             "(Chronological 70/30 | Bayesian Optimised | Scaled)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/model_comparison.png", dpi=150)
plt.close()
print(f"\nPlot  → {OUT}/model_comparison.png")
print(f"CSV   → {OUT}/model_comparison.csv")
