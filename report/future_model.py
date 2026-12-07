"""Experiment: can extra posting-time information improve the deployed GBDT? Validation only.

Baseline: Guo Sheng's GBDT on the kit's 321 columns.
Candidate: the same GBDT + market-context and text features, all known when a loan is posted:
  * supply_7d / supply_country_7d / supply_sector_7d: loans posted in the previous 7 days (log)
  * partner_hist / country_hist: smoothed stall rate of loans posted 45-365 days earlier
    (Kiva's funding window is 30 days, so those outcomes are known at posting time)
  * partner_hist_n: how many such loans (log)
  * text_nb: naive-Bayes log-odds of stalling from the words in the loan's `use` sentence
    (out-of-fold on train, fitted on all of train for validation)
  * weekday: day of the week the loan was posted
Run from the repo folder: python report/future_model.py   (about 5 minutes)
Second seed: SEED2=7 python report/future_model.py
Results: results/future/future-model.json (seed 42), results/future/future-model-seed7.json (other seeds).
Test data is not used.
"""
import sys, time, re, json
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from kit.data import (DATA_DIR, CUTOFF, VAL_START, TEST_START, NUMERIC, CATEGORICAL, Encoder,
                      partner_mpi, SEED)
from kit.evaluate import pr_auc, score
from deploy.gbdt import NumpyGBDT

T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

# ---------- same cleaning as kit/data.py load_loans(), but keep `use` ----------
df = pd.read_csv(DATA_DIR / "kiva_loans.csv", parse_dates=["posted_time", "disbursed_time"])
df = df[(df.posted_time < CUTOFF) & df.partner_id.notna()].copy()
df["stalled"] = (df.funded_amount < df.loan_amount).astype(int)
df["log_loan_amount"] = np.log1p(df.loan_amount)
g = df.borrower_genders.str.split(", ")
df["n_borrowers"] = g.str.len()
df["female_share"] = g.apply(lambda x: np.mean([v == "female" for v in x]) if isinstance(x, list) else np.nan)
df["paid_before_posting"] = (df.disbursed_time < df.posted_time).astype(int)
df["mpi"] = df.partner_id.map(partner_mpi())
df["partner_id"] = df.partner_id.astype(int).astype(str)
df["posted_month"] = df.posted_time.dt.month.astype(str)
df = df.sort_values("posted_time", kind="stable").reset_index(drop=True)
log("loans", len(df))

day = (df.posted_time.dt.normalize() - df.posted_time.dt.normalize().min()).dt.days.to_numpy()
n_days = day.max() + 1
train_mask = (df.posted_time < VAL_START).to_numpy()
val_mask = ((df.posted_time >= VAL_START) & (df.posted_time < TEST_START)).to_numpy()
p0 = df.stalled[train_mask].mean()

# ---------- market supply: loans posted in the previous 7 full days ----------
def prev_window_count(keys):
    """For each loan: number of loans with the same key posted in the 7 days before its posting day."""
    codes, _ = pd.factorize(keys)
    mat = np.zeros((codes.max() + 1, n_days + 1))
    np.add.at(mat, (codes, day + 1), 1)               # shift by one day: today is not counted
    cum = mat.cumsum(axis=1)
    lo = np.clip(day + 1 - 7, 0, None)
    return np.log1p(cum[codes, day] - cum[codes, lo])

df["supply_7d"] = prev_window_count(np.zeros(len(df), int))
df["supply_country_7d"] = prev_window_count(df.country.to_numpy())
df["supply_sector_7d"] = prev_window_count(df.sector.to_numpy())
df["weekday"] = df.posted_time.dt.weekday

# ---------- track record: stall rate of loans posted 45-365 days earlier ----------
def track_record(keys, lag=45, span=365, m=30):
    codes, _ = pd.factorize(keys)
    n = np.zeros((codes.max() + 1, n_days + 1)); s = n.copy()
    np.add.at(n, (codes, day + 1), 1); np.add.at(s, (codes, day + 1), df.stalled.to_numpy())
    cn, cs = n.cumsum(axis=1), s.cumsum(axis=1)
    hi = np.clip(day + 1 - lag, 0, None); lo = np.clip(day + 1 - span, 0, None)
    N = cn[codes, hi] - cn[codes, lo]; S = cs[codes, hi] - cs[codes, lo]
    return (S + m * p0) / (N + m), np.log1p(N)

df["partner_hist"], df["partner_hist_n"] = track_record(df.partner_id.to_numpy())
df["country_hist"], _ = track_record(df.country.to_numpy())
log("market features done")

# ---------- text: naive-Bayes log-odds from the `use` sentence ----------
words = df["use"].fillna("").str.lower().str.findall(r"[a-z]{3,}").apply(lambda w: sorted(set(w)))
pairs = pd.DataFrame({"doc": np.repeat(np.arange(len(df)), words.str.len()),
                      "word": np.concatenate(words.to_numpy())})

def nb_fit(docs):
    y = df.stalled.to_numpy()[docs]
    p = pairs[np.isin(pairs.doc.to_numpy(), docs)]
    p = p.assign(y=df.stalled.to_numpy()[p.doc.to_numpy()])
    t = p.groupby("word").y.agg(["sum", "count"])
    t = t[t["count"] >= 50]
    n1, n0 = y.sum(), len(y) - y.sum()
    return np.log((t["sum"] + 1) / (n1 + 2)) - np.log((t["count"] - t["sum"] + 1) / (n0 + 2))

def nb_score(weights, docs):
    p = pairs[np.isin(pairs.doc.to_numpy(), docs)]
    w = p.word.map(weights).fillna(0).to_numpy()
    out = pd.Series(w).groupby(p.doc.to_numpy()).sum()
    return out.reindex(docs, fill_value=0).to_numpy()

text = np.zeros(len(df))
tr = np.flatnonzero(train_mask)
fold = np.random.default_rng(SEED).integers(0, 5, len(tr))
for k in range(5):                                    # out-of-fold on train
    text[tr[fold == k]] = nb_score(nb_fit(tr[fold != k]), tr[fold == k])
weights = nb_fit(tr)
va = np.flatnonzero(val_mask)
text[va] = nb_score(weights, va)
df["text_nb"] = text
top = weights.sort_values()
log("text done; most 'stall' words:", list(top.index[-12:][::-1]), "most 'funded':", list(top.index[:12]))

# ---------- matrices ----------
EXTRA = ["supply_7d", "supply_country_7d", "supply_sector_7d", "weekday",
         "partner_hist", "partner_hist_n", "country_hist", "text_nb"]
enc = Encoder().fit(df[train_mask])
Xb_tr, Xb_va = enc.transform(df[train_mask]), enc.transform(df[val_mask])
y_tr, y_va = df.stalled.to_numpy()[train_mask], df.stalled.to_numpy()[val_mask]
day_va = df.posted_time[val_mask].dt.date.to_numpy()

params = json.load(open("results/gbdt-guosheng.json"))["params"]["tree_params"]
params = {**params, "n_estimators": 2000}

def run(name, cols):
    Xtr = np.hstack([Xb_tr] + ([df.loc[train_mask, cols].to_numpy(np.float32)] if cols else []))
    Xva = np.hstack([Xb_va] + ([df.loc[val_mask, cols].to_numpy(np.float32)] if cols else []))
    names = list(enc.names) + cols
    m = NumpyGBDT(**params, feature_names=names)
    m.fit(Xtr, y_tr, eval_set=(Xva, y_va), eval_metric=pr_auc, evaluate_every=25, patience=150, verbose=False)
    risk = m.predict_risk(Xva)
    s = score(y_va, risk, day_va)
    imp = pd.Series(m.feature_importances_, index=[l["name"] for l in m.layout_])
    imp = (imp / imp.sum()).sort_values(ascending=False).head(10).round(3).to_dict()
    row = {"model": name, "trees": int(m.best_iteration_), "val_pr_auc": s["pr_auc"],
           "val_top20_precision": s["top20_precision"], "top_inputs": imp}
    log(row)
    return row

import os
seed = int(os.environ.get("SEED2", "42"))
params["seed"] = seed
if seed != 42:
    rows = [run(f"GBDT, kit inputs (baseline), seed {seed}", []),
            run(f"GBDT + market context + text, seed {seed}", EXTRA)]
    json.dump(rows, open(f"results/future/future-model-seed{seed}.json", "w"), indent=1)
else:
    rows = [run("GBDT, kit inputs (baseline)", []),
            run("GBDT + market context + text", EXTRA),
            run("GBDT + market context (no text)", [c for c in EXTRA if c != "text_nb"]),
            run("GBDT + text only", ["text_nb"])]
    json.dump(rows, open("results/future/future-model.json", "w"), indent=1)
log("done")
