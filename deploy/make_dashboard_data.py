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
train, _, test = load_splits()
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


# 5. Monitoring reference: what the inputs looked like in the training data (for drift checks)
def gender_mix(fs):
    return np.where(fs >= 0.99, "all women", np.where(fs <= 0.01, "no women", "mixed"))

def numeric_ref(values, edges, fmt, labels=None):
    edges = list(np.unique(edges))
    share = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1) / len(values)
    bounds = [None] + edges + [None]
    labels = labels or [(f"under {fmt(bounds[i+1])}" if i == 0 else f"{fmt(bounds[i])} or more" if i == len(edges)
               else f"{fmt(bounds[i])}–{fmt(bounds[i+1])}") for i in range(len(edges) + 1)]
    return {"type": "numeric", "edges": [float(e) for e in edges], "share": share.round(5).tolist(),
            "labels": labels}

def cat_ref(values, top=None):
    counts = pd.Series(values).value_counts(normalize=True)
    cats = list(counts.index[:top]) if top else list(counts.index)
    share = [float(counts[c]) for c in cats] + [float(1 - counts[cats].sum())]
    return {"type": "category", "categories": cats + ["other"], "share": [round(x, 5) for x in share]}

tr = train.raw.dropna(subset=["n_borrowers"])
amount_edges = np.quantile(tr.log_loan_amount, np.linspace(0.1, 0.9, 9))
out["monitoring_reference"] = {
    "period": "training data (2014–2015)",
    "flag_rate_reference": round(float((risk >= bundle["threshold"]).mean()), 4),
    "inputs": {
        "loan amount": numeric_ref(tr.log_loan_amount, amount_edges, lambda v: f"${np.expm1(v):,.0f}"),
        "term": numeric_ref(tr.term_in_months, np.quantile(tr.term_in_months, np.linspace(0.1, 0.9, 9)), lambda v: f"{v:g} mo"),
        "borrowers": numeric_ref(tr.n_borrowers, [1.5, 2.5, 5.5], None, ["1", "2", "3–5", "6+"]),
        "gender mix": cat_ref(gender_mix(tr.female_share)),
        "country": cat_ref(tr.country, top=20),
        "sector": cat_ref(tr.sector),
        "poverty score missing": cat_ref(np.where(tr.mpi.isna(), "yes", "no")),
    }}

# 6. Real past loans to replay through the API (monitoring demo): from 2015 (like training) and 2017 (recent)
def as_requests(rows, n=400):
    rows = rows.dropna(subset=["n_borrowers"]).sample(n=min(n, len(rows)), random_state=42)
    out_rows = []
    for r in rows.itertuples():
        k = int(r.n_borrowers); f = int(round(r.female_share * k))
        out_rows.append({"loan_amount": float(round(np.expm1(r.log_loan_amount))), "term_in_months": float(r.term_in_months),
                         "borrower_genders": ["female"] * f + ["male"] * (k - f), "sector": r.sector,
                         "activity": r.activity, "country": r.country, "repayment_interval": r.repayment_interval,
                         "partner_id": r.partner_id, "posted_date": str(r.posted_time.date()),
                         "paid_before_posting": bool(r.paid_before_posting)})
    return out_rows

out["replay_loans"] = {"2015": as_requests(train.raw[train.raw.posted_time.dt.year == 2015]),
                       "2017": as_requests(test.raw[test.raw.posted_time.dt.year == 2017])}

# 7. Promotion budget: if Kiva can promote k loans a day, what does the model reach vs random picks?
amount = np.expm1(raw.log_loan_amount)
raw = raw.assign(amount=amount, stalled_amount=amount * raw.stalled)
per_day = raw.groupby("day")
budget = []
for k in [5, 10, 20, 30, 50, 75, 100, 150, 200]:
    top = raw.sort_values("risk", ascending=False).groupby("day").head(k)
    model_loans, model_dollars = top.groupby("day").stalled.sum(), top.groupby("day").stalled_amount.sum()
    n = per_day.size()
    pick = np.minimum(k, n) / n
    random_loans, random_dollars = per_day.stalled.sum() * pick, per_day.stalled_amount.sum() * pick
    budget.append({"k": k,
                   "model_stalled_per_day": round(float(model_loans.mean()), 2),
                   "random_stalled_per_day": round(float(random_loans.mean()), 2),
                   "model_dollars_per_day": round(float(model_dollars.mean())),
                   "random_dollars_per_day": round(float(random_dollars.mean())),
                   "share_of_all_stalled": round(float(model_loans.sum() / raw.stalled.sum()), 4),
                   "precision": round(float(model_loans.sum() / top.shape[0]), 4)})
out["budget"] = {"days": int(raw.day.nunique()), "loans_per_day": round(float(per_day.size().mean()), 1),
                 "stalled_per_day": round(float(per_day.stalled.sum().mean()), 2), "rows": budget}


# 8. What-if limits: terms and amounts a partner (or country) really used in the training data,
#    so the advisor only suggests realistic changes (10th to 90th percentile)
def ranges(group_col):
    out_r = {}
    for key, g in tr.groupby(group_col):
        if len(g) >= 300:
            out_r[str(key)] = {"term": [float(g.term_in_months.quantile(0.1)), float(g.term_in_months.quantile(0.9))],
                               "amount": [float(np.expm1(g.log_loan_amount.quantile(0.1))),
                                          float(np.expm1(g.log_loan_amount.quantile(0.9)))]}
    return out_r

out["whatif_support"] = {"partner": ranges("partner_id"), "country": ranges("country"),
                         "all": {"term": [float(tr.term_in_months.quantile(0.1)), float(tr.term_in_months.quantile(0.9))],
                                 "amount": [float(np.expm1(tr.log_loan_amount.quantile(0.1))),
                                            float(np.expm1(tr.log_loan_amount.quantile(0.9)))]}}

Path("deploy/static").mkdir(exist_ok=True)
json.dump(out, open("deploy/static/data.json", "w"), indent=1, default=str)
print("saved deploy/static/data.json:", len(models), "models,", len(lists), "daily lists, monitoring reference, replay loans, budget table, what-if limits")
