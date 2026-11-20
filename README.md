# Kiva Stall Predictor

61.501 Production Ready ML — group project (AI for Social Good).

**Problem.** Kiva field partners pay borrowers *before* a loan is posted. When a loan is never fully funded ("stalls"), the partner absorbs the shortfall: 6.2% of field-partner loans from Jan 2014 to May 2017, $24.5M unraised. We predict, at posting time, which loans will stall, so Kiva can direct promotion to the loans most at risk.

## Setup

Requires Python 3.11 or newer.

```bash
git clone <repo-url> && cd kiva-stall-predictor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Data** (not in the repo, ~200 MB). Download from Kaggle: [Data Science for Good: Kiva Crowdfunding](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding). Put these three files in `data/`:

```
data/kiva_loans.csv
data/kiva_mpi_region_locations.csv
data/loan_themes_by_region.csv
```

Data kept elsewhere? Set `KIVA_DATA_DIR=/path/to/folder` instead.

**Check it works:**

```bash
python -m kit.evaluate                 # prints "evaluate.py self-check passed"
jupyter notebook notebooks/            # open 00-baselines-logreg-hoang.ipynb, Run All (~1 min)
```

## Add your model

1. Run `git pull` to get the latest kit.
2. Copy `notebooks/00-baselines-logreg-hoang.ipynb` to `notebooks/<model>-<yourname>.ipynb`.
3. Replace section 3 with your model and its tuning grid. Set `NAME = "<model>-<yourname>"`.
4. Run All. Your scores are saved to `results/<NAME>.json`. No `predict_proba` (e.g. `LinearSVC`)? Use `decision_function`: `score()` works with any risk score where higher = riskier.
5. Commit **only your own notebook and your results file**. Push to `main`.

Not comfortable with git? Send your notebook to Hoang and he will push it.

### The rules (they make every result comparable)

- **Same data.** Get data only from `load_splits()`. Do not re-clean it in your notebook.
- **Same inputs.** Put `make_preprocessor()` first in your pipeline. Change only the model and its settings.
- **Same split.** Tune on `val` only. Score on `test` once, at the end (section 4 of the template).
- **Same scoring.** Use `score()` from `kit/evaluate.py`.
- **New feature idea?** Try it in your own notebook as an "extra experiment". If it helps, tell Hoang. He moves it into the kit so everyone gets it.
- **Before the final results table,** everyone re-runs their notebook on the final kit.
- Only Hoang edits `kit/`. This keeps one version of the shared code.

### Model ideas (pick any, or suggest your own; claim it in the group chat)

Decision tree · random forest · LightGBM · XGBoost · CatBoost · Naive Bayes · linear SVM (`LinearSVC`; kernel SVMs and k-nearest-neighbours are too slow at 600k rows). No deep learning (project rule). Add any extra package to `requirements.txt` with its exact version.

## What the kit does

| | |
|---|---|
| **Loans kept** | Field-partner loans posted 1 Jan 2014 – 26 May 2017: **632,548**, of which **39,191 stalled** (6.2%). Later loans have unknown outcomes; direct loans (no partner, 2%) are out of scope. |
| **Target** | `stalled` = 1 if `funded_amount < loan_amount`. |
| **Split (by time)** | train 2014–15 (345,630 loans, 6.5% stall) · val Jan–Jun 2016 (93,172, 6.6%) · test Jul 2016 – May 2017 (193,746, 5.5%). |
| **Inputs** | log loan amount, term, number of borrowers, female share, paid-before-posting flag, partner's regional poverty score (MPI), sector, activity, country, repayment interval, field partner, posting month. |
| **Never used (leakage)** | `funded_amount`, `funded_time`, `lender_count`, `tags`: they are filled in or change after posting. |
| **Poverty (MPI)** | Average MPI of the regions each field partner lends in (`loan_themes_by_region.csv` → `kiva_mpi_region_locations.csv`). An area average, not the borrower's own. Missing for ~15% of loans: filled with the median plus a "was missing" column. |
| **Metrics** | PR-AUC (main), precision, recall, F1 at the best-F1 cut-off chosen on val, accuracy, and daily top-k precision/recall (k = 20, 50): of the k riskiest loans posted each day, how many stall. |
| **Seed** | `SEED = 42` in `kit/data.py`. |

## Pipeline

```mermaid
flowchart LR
  A[kiva_loans.csv] --> C[clean: drop direct loans<br/>and loans after 27 May 2017]
  B[MPI + loan themes] --> D[partner poverty score]
  C --> E[features + target]
  D --> E
  E --> F[time split<br/>train / val / test]
  F --> G[make_preprocessor<br/>impute, scale, one-hot]
  G --> H[model<br/>one per member]
  H --> I[score on val<br/>tune]
  I --> J[refit on train+val<br/>score on test once]
  J --> K[results/*.json<br/>comparison table]
```

## Results so far (test, Jul 2016 – May 2017)

| Model | PR-AUC | Precision | Recall | F1 | Top-20 precision |
|---|---|---|---|---|---|
| Always funded | 0.055 | 0 | 0 | 0 | 0.025 |
| Country × sector stall rate | 0.133 | 0.157 | 0.330 | 0.213 | 0.177 |
| Logistic regression (C=1, balanced) | **0.347** | 0.286 | 0.645 | 0.396 | 0.381 |

Recreate: run `notebooks/00-baselines-logreg-hoang.ipynb`. Full table: `from kit.evaluate import results_table; results_table("test")`.

## Layout

```
kit/data.py        load, clean, features, split, preprocessor   (shared; Hoang edits)
kit/evaluate.py    score(), save_result(), results_table()      (shared; Hoang edits)
notebooks/         one notebook per model per member
results/           one JSON per model + figures
data/              raw CSVs (git-ignored)
```

## Team

Shribhakti S Vibhuti · Srikrishna Vaman · Bhuvin Sai · Swaminathan Niharica · Nguyen Minh Hoang · Guo Sheng

| Member | Contribution |
|---|---|
| Nguyen Minh Hoang | Topic and proposal; shared kit (data cleaning, features, split, evaluation); baselines; logistic regression; pipeline diagram |
