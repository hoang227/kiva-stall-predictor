"""Train the chosen model (gradient boosting, Guo Sheng) once and save it for the API.

Run from the repo folder:   python deploy/train_final.py
Takes a few minutes. Writes deploy/model.pkl
"""
import sys, os, json, pickle
sys.path.insert(0, ".")                 # so kit/ and deploy/ are found

from kit.data import load_loans, load_splits, combine, Encoder, partner_mpi, VAL_START
from deploy.gbdt import NumpyGBDT

# 1. Same data and splits as every notebook
df = load_loans()
train, val, test = load_splits(df)

# 2. The encoder that turns a raw loan into 321 numbers (fitted on train only, like the kit).
#    Saved as plain numbers and lists, so the API does not depend on the pandas version.
encoder = Encoder().fit(df[df.posted_time < VAL_START])
encoder_state = {"missing": list(encoder.missing),
                 "median": {k: float(v) for k, v in encoder.median.items()},
                 "mean": {k: float(v) for k, v in encoder.mean.items()},
                 "std": {k: float(v) for k, v in encoder.std.items()},
                 "levels": {c: [str(v) for v in lv] for c, lv in encoder.levels.items()},
                 "names": list(encoder.names)}

# 3. Settings and cut-off: the tuned ones if deploy/tune_gbdt.py was run, else Guo Sheng's
if os.path.exists("deploy/final_params.json"):
    saved = json.load(open("deploy/final_params.json"))
    params, threshold, chosen = saved["tree_params"], saved["threshold"], saved["chosen"]
else:
    saved = json.load(open("results/gbdt-guosheng.json"))
    params, threshold, chosen = saved["params"]["tree_params"], saved["val"]["threshold"], "baseline (Guo Sheng)"
print("using settings:", chosen)

# 4. Train once on train + val, as in his notebook's final cell
final = combine(train, val)
model = NumpyGBDT(**params, feature_names=list(train.names))
print("training on", len(final.y), "loans with", params["n_estimators"], "trees ...")
model.fit(final.X, final.y, verbose=False)

# 5. Save everything the API needs in one file
with open("deploy/model.pkl", "wb") as f:
    pickle.dump({"model": model, "encoder_state": encoder_state,
                 "mpi_by_partner": {str(int(k)): float(v) for k, v in partner_mpi().dropna().items()},
                 "threshold": float(threshold), "settings": chosen, "params": params}, f)
print("saved deploy/model.pkl")
