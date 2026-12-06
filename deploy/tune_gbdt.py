"""Fine-tune Guo Sheng's gradient boosting on VALIDATION only (test is never touched).

Run from the repo folder:   python deploy/tune_gbdt.py
Takes about 30-60 minutes (one training run per setting).

For each setting it records:
  val PR-AUC    how good it is on new loans (Jan-Jun 2016)  -> this picks the winner
  train PR-AUC  how good it is on loans it learned from
  gap           train - val. Gap well above the baseline's = overfitting. Lower val = underfitting.
Writes results/gbdt-tuning.csv and deploy/final_params.json (used by train_final.py).
"""
import sys, os, json, time
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from kit.data import load_splits
from kit.evaluate import pr_auc, score
from deploy.gbdt import NumpyGBDT

QUICK = os.environ.get("TUNE_QUICK") == "1"      # tiny smoke test, for checking the script only
EXTRA_GAP = 0.02                                  # gap this much above the baseline's = overfitting
MIN_GAIN = 0.003                                  # smaller improvements are just noise

train, val, test = load_splits()                  # test is loaded but never used here
if QUICK:
    train = train._replace(X=train.X[:20000], y=train.y[:20000])

BASE = json.load(open("results/gbdt-guosheng.json"))["params"]["tree_params"]
BASE = {**BASE, "n_estimators": 60 if QUICK else 2000}   # early stopping picks the real number

# One change at a time, so we know what each setting does.
CHANGES = {
    "baseline (Guo Sheng)":   {},
    "deeper trees (depth 3)": {"max_depth": 3, "max_leaves": 5},
    "stalled weight 15":      {"positive_weight": 15},
    "stalled weight 50":      {"positive_weight": 50},
    "less regularisation (l2 10)": {"l2": 10},
    "more regularisation (l2 60)": {"l2": 60},
    "smaller leaves (50 loans)":   {"min_samples_leaf": 50},
}

rng = np.random.default_rng(42)
sample = rng.choice(len(train.y), size=min(100_000, len(train.y)), replace=False)


def run(name, change):
    params = {**BASE, **change}
    started = time.time()
    model = NumpyGBDT(**params, feature_names=list(train.names))
    model.fit(train.X, train.y, eval_set=(val.X, val.y), eval_metric=pr_auc,
              evaluate_every=5 if QUICK else 25, patience=20 if QUICK else 150, verbose=False)
    val_risk = model.predict_risk(val.X)
    row = {"setting": name,
           "trees": model.best_iteration_,
           "train_pr_auc": round(pr_auc(train.y[sample], model.predict_risk(train.X[sample])), 4),
           "val_pr_auc": round(pr_auc(val.y, val_risk), 4),
           "minutes": round((time.time() - started) / 60, 1)}
    row["gap"] = round(row["train_pr_auc"] - row["val_pr_auc"], 4)
    print(row, flush=True)
    return row, params, val_risk


rows, kept = [], {}
for name, change in CHANGES.items():
    row, params, val_risk = run(name, change)
    rows.append(row)
    kept[name] = (params, row, val_risk)

base_val = rows[0]["val_pr_auc"]
GAP_LIMIT = rows[0]["gap"] + EXTRA_GAP
helpful = {}
for name, change in CHANGES.items():
    r = kept[name][1]
    if change and r["val_pr_auc"] >= base_val + MIN_GAIN and r["gap"] <= GAP_LIMIT:
        helpful.update(change)

# If more than one change helped, try them together.
n_helpful = sum(1 for c in CHANGES.values() if c and set(c) <= set(helpful))
if n_helpful > 1:
    row, params, val_risk = run("combined helpful changes", helpful)
    rows.append(row)
    kept["combined helpful changes"] = (params, row, val_risk)


def diagnose(r):
    if r["gap"] > GAP_LIMIT:
        return "overfits"
    if r["val_pr_auc"] < base_val - MIN_GAIN:
        # worse on new loans: overfitting if it fits the training loans more tightly, else underfitting
        return "worse (overfits)" if r["gap"] > rows[0]["gap"] + 0.005 else "worse (underfits)"
    if r["val_pr_auc"] >= base_val + MIN_GAIN:
        return "better"
    return "same as baseline"


table = pd.DataFrame(rows)
table["verdict"] = [diagnose(r) for r in rows]
table.loc[0, "verdict"] = "baseline"
os.makedirs("results", exist_ok=True)
table.to_csv("results/gbdt-tuning.csv", index=False)
print()
print(table.to_string(index=False))

# Pick the best setting that does not overfit; keep the baseline unless the gain is real.
ok = [r for r in rows if r["gap"] <= GAP_LIMIT]
best = max(ok, key=lambda r: r["val_pr_auc"]) if ok else rows[0]
if best["val_pr_auc"] < base_val + MIN_GAIN:
    best = rows[0]
params, _, val_risk = kept[best["setting"]]
final = {**params, "n_estimators": int(best["trees"])}
threshold = score(val.y, val_risk, val.day)["threshold"]
json.dump({"chosen": best["setting"], "val_pr_auc": best["val_pr_auc"], "gap": best["gap"],
           "threshold": threshold, "tree_params": final},
          open("deploy/final_params.json", "w"), indent=2)
print(f"\nChosen: {best['setting']}  (val PR-AUC {best['val_pr_auc']}, gap {best['gap']})")
print("Saved deploy/final_params.json. Now run: python deploy/train_final.py")
