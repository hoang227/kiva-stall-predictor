"""Monthly test PR-AUC for all six models (slide 18 chart). Writes results/monthly-test-pr-auc.csv.

Run from the repo folder, after deploy/train_final.py:   python report/monthly_scores.py
Takes about 20-30 min (k-NN is the slow part).

Where each model's monthly scores come from:
- Logistic regression, random forest: the monthly table each notebook already prints.
- Boosted trees: the deployed model (deploy/model.pkl), rescored on test.
- SVM, k-NN, k-means: refit once on train + val with the saved final settings, using the model
  classes copied unchanged from each notebook. Each refit must reproduce the saved test PR-AUC.
"""
import ast, json, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from kit.data import load_splits, combine, SEED
from kit.evaluate import score, pr_auc

train, val, test = load_splits()
final = combine(train, val)
month = pd.to_datetime(test.day).to_period("M")
NB = Path("notebooks")


def definitions(notebook, extra=None):
    """Run only the imports, functions, classes and UPPERCASE constants of a notebook."""
    ns = {"np": np, "pd": pd, "SEED": SEED, "train": train, "score": score, "pr_auc": pr_auc, **(extra or {})}
    for cell in json.load(open(NB / notebook))["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:          # cells with notebook-only syntax
            continue
        keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))
                or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets))]
        for node in keep:
            try:
                exec(compile(ast.Module([node], []), notebook, "exec"), ns)
            except NameError:    # a worked example that needs notebook-only variables
                pass
    return ns


def saved(name):
    return json.load(open(f"results/{name}.json"))


def printed_table(notebook):
    """The monthly table a notebook printed (month, stall rate, pr_auc, recall)."""
    for cell in json.load(open(NB / notebook))["cells"]:
        if 'to_period("M")' in "".join(cell["source"]):
            text = "".join(cell["outputs"][0]["data"]["text/plain"]).splitlines()[2:]
            return {line.split()[0]: float(line.split()[2]) for line in text}


def refit(label, make, name):
    t = time.time()
    risk = make().fit(final.X, final.y).predict_risk(test.X)
    got, want = round(pr_auc(test.y, risk), 4), saved(name)["test"]["pr_auc"]
    print(f"{label}: test PR-AUC {got} (saved {want}), {time.time() - t:.0f} s")
    assert abs(got - want) < 0.0005, f"{label} does not reproduce its saved score"
    return risk


risks = {}
gbdt = pickle.load(open("deploy/model.pkl", "rb"))["model"]
risks["Boosted trees"] = gbdt.predict_risk(test.X)
assert abs(pr_auc(test.y, risks["Boosted trees"]) - saved("gbdt-guosheng")["test"]["pr_auc"]) < 0.0005

svm = definitions("svm-bhuvin.ipynb")
p = saved("svm-bhuvin")["params"]
risks["SVM ensemble"] = refit("SVM ensemble", lambda: svm["RFFEnsemble"](sigma=p["sigma"], seeds=tuple(p["seeds"])), "svm-bhuvin")

km = definitions("kmeans-niha.ipynb")
risks["k-means"] = refit("k-means", lambda: km["kmeans"](**saved("kmeans-niha")["params"]), "kmeans-niha")

knn = definitions("knn-krishna.ipynb")
risks["k-NN"] = refit("k-NN", lambda: knn["KNN"](**saved("knn-krishna")["params"]), "knn-krishna")

rows = []
for m in sorted(set(month)):
    i = np.asarray(month == m)
    row = {"month": str(m), "stall_rate": round(float(test.y[i].mean()), 4)}
    row.update({k: round(score(test.y[i], r[i], test.day[i])["pr_auc"], 4) for k, r in risks.items()})
    rows.append(row)
out = pd.DataFrame(rows)
out["Logistic regression"] = out.month.map(printed_table("logreg-hoang.ipynb"))
out["Random forest"] = out.month.map(printed_table("randomforest_Shribhakti.ipynb"))
out.to_csv("results/monthly-test-pr-auc.csv", index=False)
print(out.to_string(index=False))
