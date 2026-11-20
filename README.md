# Kiva Stall Predictor

61.501 Production Ready ML — group project (AI for Social Good).

**Problem.** Kiva field partners pay borrowers *before* a loan is posted. When a loan is never fully funded ("stalls"), the partner absorbs the shortfall: 6.2% of field-partner loans from Jan 2014 to May 2017, $24.5M unraised. We predict, at posting time, which loans will stall, so Kiva can direct promotion to the loans most at risk.

**All models are written from scratch** with numpy and pandas. No ML libraries (project rule).

**Team members: start with [GUIDE.md](GUIDE.md).**

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/hoang227/kiva-stall-predictor.git && cd kiva-stall-predictor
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

**Run:**

```bash
python -m kit.evaluate                         # self-check: prints "evaluate.py self-check passed"
jupyter nbconvert --execute --to notebook --inplace notebooks/baselines-hoang.ipynb   # ~15 s
jupyter nbconvert --execute --to notebook --inplace notebooks/logreg-hoang.ipynb      # ~2 min
```

## What the kit does

| | |
|---|---|
| **Loans kept** | Field-partner loans posted 1 Jan 2014 – 26 May 2017: **632,548**, of which **39,191 stalled** (6.2%). Later loans have unknown outcomes; direct loans (no partner, 2%) are out of scope. |
| **Target** | `stalled` = 1 if `funded_amount < loan_amount`. |
| **Split (by time)** | train 2014–15 (345,630 loans, 6.5% stall) · val Jan–Jun 2016 (93,172, 6.6%) · test Jul 2016 – May 2017 (193,746, 5.5%). |
| **Inputs** | log loan amount, term, number of borrowers, female share, paid-before-posting flag, partner's regional poverty score (MPI), sector, activity, country, repayment interval, field partner, posting month. |
| **Never used (leakage)** | `funded_amount`, `funded_time`, `lender_count`, `tags`: they are filled in or change after posting. |
| **Poverty (MPI)** | Average MPI of the regions each field partner lends in (`loan_themes_by_region.csv` → `kiva_mpi_region_locations.csv`). An area average, not the borrower's own. Missing for ~15% of loans. |
| **Encoding** | Learned on train only. Numbers: median fill + "was missing" flag, then scaled to mean 0 / sd 1. Categories: one-hot; values seen fewer than 300 times in train share an `other` column. 321 columns, float32. |
| **Metrics** | PR-AUC (main), precision, recall, F1 at the best-F1 cut-off chosen on val, accuracy, and daily top-k precision/recall (k = 20, 50). Implemented in numpy; checked against scikit-learn's values during development. |
| **Seed** | `SEED = 42` in `kit/data.py`. |

## Pipeline

```mermaid
flowchart LR
  A[kiva_loans.csv] --> C[clean: drop direct loans<br/>and loans after 27 May 2017]
  B[MPI + loan themes] --> D[partner poverty score]
  C --> E[features + target]
  D --> E
  E --> F[time split<br/>train / val / test]
  F --> G[encode<br/>fill, scale, one-hot<br/>learned on train]
  G --> H[model from scratch<br/>one per member]
  H --> I[score on val<br/>tune]
  I --> J[refit on train+val<br/>score on test once]
  J --> K[results/*.json<br/>comparison table]
```

## Results so far (test, Jul 2016 – May 2017)

| Model | PR-AUC | Precision | Recall | F1 | Top-20 precision |
|---|---|---|---|---|---|
| Always funded | 0.055 | 0 | 0 | 0 | 0.025 |
| Country × sector stall rate | 0.133 | 0.157 | 0.330 | 0.213 | 0.177 |
| Logistic regression (Newton's method, λ=1e-5, balanced) | **0.338** | 0.285 | 0.631 | 0.392 | 0.371 |

Recreate: run the two notebooks above. Full table: `from kit.evaluate import results_table; results_table("test")`.

## Layout

```
kit/data.py        load, clean, encode, split            (shared; Hoang edits)
kit/evaluate.py    score(), save_result(), results_table() (shared; Hoang edits)
notebooks/         TEMPLATE.ipynb + one notebook per model per member
results/           one JSON per model + figures
GUIDE.md           how team members use the kit
data/              raw CSVs (git-ignored)
```

## Team

Shribhakti S Vibhuti · Srikrishna Vaman · Bhuvin Sai · Swaminathan Niharica · Nguyen Minh Hoang · Guo Sheng

| Member | Contribution |
|---|---|
| Nguyen Minh Hoang | Topic and proposal; shared kit (data cleaning, encoding, split, evaluation); baselines; logistic regression; pipeline diagram; team guide |
