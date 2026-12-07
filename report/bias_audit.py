"""Bias audit of the deployed GBDT on the test period (Jul 2016 - May 2017).

Run from the repo folder:  python report/bias_audit.py   (about 3 min; writes results/bias-*.csv)
Per group: loans, true stall rate, share flagged, precision and recall at the
deployed cut-off (0.8024). Then a retrain without the gender inputs.
"""
import sys, json, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from kit.data import load_splits, combine
from kit.evaluate import pr_auc
from deploy.gbdt import NumpyGBDT

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
p = json.load(open("deploy/final_params.json"))
params, cut = p["tree_params"], p["threshold"]

train, val, test = load_splits()
final = combine(train, val)
names = list(train.names)

def fit_predict(cols):
    m = NumpyGBDT(**params, feature_names=[names[i] for i in cols])
    t = time.time(); m.fit(final.X[:, cols], final.y, verbose=False)
    print(f"  trained in {time.time()-t:.0f}s", flush=True)
    return m.predict_risk(test.X[:, cols])

all_cols = list(range(len(names)))
risk = fit_predict(all_cols)
print("test PR-AUC (all inputs):", round(pr_auc(test.y, risk), 4), flush=True)

raw = test.raw.copy()
raw["y"], raw["flag"] = test.y, (risk >= cut).astype(int)
fs = raw.female_share
raw["gender_mix"] = np.select([fs.isna(), fs == 0, fs == 1], ["unknown", "no women", "all women"], "mixed")

def table(col, keep=None):
    g = raw if keep is None else raw[raw[col].isin(keep)]
    rows = []
    for k, d in g.groupby(col):
        tp = int(((d.flag == 1) & (d.y == 1)).sum())
        rows.append({col: k, "loans": len(d), "stall_rate": d.y.mean(), "flagged": d.flag.mean(),
                     "precision": tp / d.flag.sum() if d.flag.sum() else np.nan,
                     "recall": tp / d.y.sum() if d.y.sum() else np.nan})
    return pd.DataFrame(rows).sort_values("loans", ascending=False).round(3)

tp = int(((raw.flag == 1) & (raw.y == 1)).sum())
print("\nALL TEST", len(raw), "stall", round(raw.y.mean(), 3), "flagged", round(raw.flag.mean(), 3),
      "precision", round(tp / raw.flag.sum(), 3), "recall", round(tp / raw.y.sum(), 3))
tabs = {"gender_mix": table("gender_mix"),
        "country": table("country", raw.country.value_counts().index[:10]),
        "partner_id": table("partner_id", raw.partner_id.value_counts().index[:10])}
for k, t in tabs.items():
    print(f"\nBY {k}\n" + t.to_string(index=False))
    t.to_csv(f"{OUT}/bias-{k}.csv", index=False)

gender = [i for i, n in enumerate(names) if n.startswith("female_share")]
print("\nretrain without:", [names[i] for i in gender], flush=True)
risk_ng = fit_predict([i for i in all_cols if i not in gender])
print("test PR-AUC (no gender inputs):", round(pr_auc(test.y, risk_ng), 4))
raw["flag"] = (risk_ng >= cut).astype(int)
t = table("gender_mix"); print("BY gender_mix, no-gender model\n" + t.to_string(index=False))
t.to_csv(f"{OUT}/bias-gender_mix-nogender.csv", index=False)
