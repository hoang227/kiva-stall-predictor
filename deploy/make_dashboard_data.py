"""Collect everything the dashboard shows into deploy/static/data.json.

Run from the repo folder, after train_final.py:   python deploy/make_dashboard_data.py
Needs the Kiva CSVs (KIVA_DATA_DIR). The Docker image then only needs data.json, not the CSVs.
"""
import sys, json, glob, pickle
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from kit.data import load_splits
from kit.evaluate import score
import deploy.gbdt  # noqa: F401

LABELS = {"gbdt-guosheng": ("Gradient boosting", "Guo Sheng"),
          "svm-bhuvin": ("SVM ensemble", "Bhuvin"),
          "logreg-hoang": ("Logistic regression", "Hoang"),
          "randomforest-Shribhakti": ("Random forest", "Shribhakti"),
          "knn-krishna": ("KNN", "Krishna"),
          "kmeans-niha": ("K-means", "Niha"),
          "baseline-country-sector": ("Country × sector baseline", "baseline"),
          "baseline-always-funded": ("Always funded", "baseline")}

out = {}

# 1. Every model's saved scores
models = []
for f in sorted(glob.glob("results/*.json")):
    d = json.load(open(f))
    label, owner = LABELS.get(d["name"], (d["name"], ""))
    models.append({"id": d["name"], "label": label, "owner": owner,
                   "val_pr_auc": d["val"]["pr_auc"], "test_pr_auc": d["test"]["pr_auc"],
                   "test_top20_precision": d["test"].get("top20_precision")})
out["models"] = sorted(models, key=lambda m: -m["val_pr_auc"])

# 2. Fine-tuning table, if tune_gbdt.py was run
if Path("results/gbdt-tuning.csv").exists():
    out["tuning"] = pd.read_csv("results/gbdt-tuning.csv").to_dict("records")

# 3. The deployed model on the test period (Jul 2016 - May 2017)
bundle = pickle.load(open("deploy/model.pkl", "rb"))
_, _, test = load_splits()
risk = bundle["model"].predict_risk(test.X)
s = score(test.y, risk, test.day, threshold=bundle["threshold"])
out["deployed"] = {"settings": bundle["settings"], "threshold": bundle["threshold"],
                   "trees": len(bundle["model"].trees_),
                   "test": {k: s[k] for k in ["pr_auc", "precision", "recall", "top20_precision", "stall_rate"]}}

# Percentiles of test risk, so the form can say "riskier than X% of loans"
out["risk_percentiles"] = [float(v) for v in np.percentile(risk, np.arange(0, 101))]

# 4. Daily risk lists: the 20 riskiest loans on a few busy test days
raw = test.raw.assign(risk=risk, day=test.day)
days = raw.groupby("day").size()
busy = [d for d in days[days >= 300].index]
picked = [busy[int(i)] for i in np.linspace(0, len(busy) - 1, 6)]
lists = []
for d in picked:
    top = raw[raw.day == d].nlargest(20, "risk")
    lists.append({"day": str(d), "loans_posted": int(days[d]),
                  "stalled_in_top20": int(top.stalled.sum()),
                  "stalled_that_day": int(raw[raw.day == d].stalled.sum()),
                  "loans": [{"country": r.country, "sector": r.sector, "activity": r.activity,
                             "amount": int(round(np.expm1(r.log_loan_amount))), "term": int(r.term_in_months),
                             "risk": round(float(r.risk), 3), "stalled": int(r.stalled)}
                            for r in top.itertuples()]})
out["risk_lists"] = lists

Path("deploy/static").mkdir(exist_ok=True)
json.dump(out, open("deploy/static/data.json", "w"), indent=1, default=str)
print("saved deploy/static/data.json:", len(models), "models,", len(lists), "daily lists")
