# Kiva Stall Predictor

61.501 Production Ready ML — group project (AI for Social Good).

**Problem.** Kiva field partners pay borrowers *before* a loan is posted. When a loan is never fully funded ("stalls"), the partner absorbs the shortfall: 6.2% of field-partner loans from Jan 2014 to May 2017, $24.5M unraised. We predict, at posting time, which loans will stall, so Kiva can direct promotion to the loans most at risk.

**All models are written from scratch** with numpy and pandas. No ML libraries (project rule).

**Team members: start with [GUIDE.md](GUIDE.md).**

## Setup

Requires Python 3.12 or newer (numpy 2.5 needs it).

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

## Results

Validation PR-AUC (Jan–Jun 2016) and test scores (Jul 2016 – May 2017). Precision, recall, F1 and accuracy use the cut-off chosen on validation. Random guessing scores the stall rate: 0.066 on validation, 0.055 on test.

| Model | Val PR-AUC | Test PR-AUC | Precision | Recall | F1 | Accuracy | Top-20 precision |
|---|---|---|---|---|---|---|---|
| Gradient-boosted trees (Guo Sheng), deployed \* | 0.418 | **0.369** | 0.307 | 0.612 | 0.409 | 0.902 | 0.397 |
| SVM, random Fourier features, 5-seed ensemble (Bhuvin) | 0.399 | **0.349** | 0.293 | 0.614 | 0.397 | 0.896 | 0.385 |
| Logistic regression, Newton's method (Hoang) | 0.373 | **0.338** | 0.285 | 0.630 | 0.392 | 0.892 | 0.371 |
| Random forest (Shribhakti) | 0.364 | **0.318** | 0.304 | 0.531 | 0.387 | 0.907 | 0.356 |
| k-nearest neighbours (Krishna) | 0.322 | **0.301** | 0.284 | 0.507 | 0.364 | 0.902 | 0.350 |
| K-means (Niha) | 0.185 | **0.190** | 0.166 | 0.484 | 0.247 | 0.836 | 0.255 |
| Baseline: country × sector stall rate | 0.159 | **0.133** | 0.157 | 0.330 | 0.213 | 0.865 | 0.177 |
| Baseline: always funded | 0.066 | **0.055** | 0 | 0 | 0 | 0.945 | 0.025 |

\* Boosted trees beat the other model types on validation. Among its versions, the plain one was kept after test scores were seen, so its test score is slightly optimistic. The other models were tested once.

Recreate: run each notebook in `notebooks/` (commands below); each writes `results/<name>.json`. Then `from kit.evaluate import results_table; results_table("test")` rebuilds this table.

## Reproduce every result

Run from the repo folder with the venv active. Prefix each notebook with `jupyter nbconvert --execute --to notebook --inplace`.

| Step | Command | Time / note |
|---|---|---|
| Self-check | `python -m kit.evaluate` | prints "evaluate.py self-check passed" |
| Baselines | `notebooks/baselines-hoang.ipynb` | ~15 s. Run first |
| Logistic regression | `notebooks/logreg-hoang.ipynb` | ~2 min |
| SVM | `notebooks/svm-bhuvin.ipynb` | ~15–20 min |
| k-NN | `notebooks/knn-krishna.ipynb` | ~15 min (neighbour search is the slow part) |
| K-means | `notebooks/kmeans-niha.ipynb` | ~1 min |
| Random forest | `notebooks/randomforest_Shribhakti.ipynb` | ~50 min grid (was run on Google Colab) |
| Boosted trees | `notebooks/gbdt-guosheng.ipynb` | ~3 min; leave `KIVA_GBDT_REPLAY_FITS` unset; expect 975 rounds, val 0.4178, test 0.3686 |
| Boosted-trees fine-tuning | `python deploy/tune_gbdt.py` | 30–60 min; writes `results/gbdt-tuning.csv`, `deploy/final_params.json` |
| Deployed model | `python deploy/train_final.py; python deploy/check_model.py; python deploy/make_dashboard_data.py` | a few minutes |
| Docker / Kubernetes | see [deploy/README.md](deploy/README.md) | |
| Report figures | `python report/make_figures.py` | seconds; writes `report/figs/` |
| Bias audit | `python report/bias_audit.py` | ~3 min; writes `results/bias-*.csv` |
| Monthly chart | `python report/monthly_scores.py; python report/plot_monthly.py` | ~15–30 min (k-NN refit is the slow part) |
| Future model (report section 9) | `python report/future_model.py; SEED2=7 python report/future_model.py` | ~5 min each; writes `results/future/future-model*.json` |

**Seeds:** `SEED = 42` in `kit/data.py`; the SVM ensemble uses seeds 42, 1, 2, 3, 4. **Hardware:** the loaded data needs about 1.5 GB of memory. Runs were done on team laptops and Google Colab (random forest); final-model timings are from an Apple M2 Pro (10 cores, 32 GB RAM). Different numpy versions or hardware can change the last digits of a score.

## Deployment

The boosted-trees model runs as a FastAPI service with a dashboard, in Docker, on Kubernetes, and as a public website: **https://kiva-stall-predictor.onrender.com** (free tier: the first visit can take about a minute to wake it). The dashboard adds what-if advice for field partners, a promotion budget simulator and live latency and drift monitoring. See [deploy/README.md](deploy/README.md) and [deploy/MONITORING.md](deploy/MONITORING.md). Every push to `main` runs GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml): self-check, Docker build, a test loan scored through the running service); Render then redeploys the public site.

## Layout

```
kit/data.py        load, clean, encode, split            (shared; Hoang edits)
kit/evaluate.py    score(), save_result(), results_table() (shared; Hoang edits)
notebooks/         TEMPLATE.ipynb + one notebook per model per member
results/           one JSON per model, bias audit tables, monthly scores + figures
report/            final report PDF, make_figures.py (figures 1-9), bias_audit.py (section 5.4),
                   monthly_scores.py + plot_monthly.py (monthly chart, slide 18),
                   future_model.py + related_work_and_future_model.md (report sections 1.1 and 9)
deploy/            final model training, FastAPI service, dashboard, Dockerfile, Kubernetes files,
                   model.pkl + static/data.json (committed for the public site), MONITORING.md
GUIDE.md           how team members use the kit
data/              raw CSVs (git-ignored)
```

## Team

Shribhakti S Vibhuti · Srikrishna Vaman · Bhuvin Sai · Swaminathan Niharica · Nguyen Minh Hoang · Guo Sheng

| Member | Contribution |
|---|---|
| Nguyen Minh Hoang | Topic and proposal, shared kit (data cleaning, encoding, split, evaluation), baselines, logistic regression, pipeline diagram, GitHub Actions CI, team guide |
| Guo Sheng | Gradient-boosted trees (histogram Newton boosting, early stopping, variants) |
| Bhuvin Sai | SVM: linear model, tuning, random-Fourier-feature RBF model, 5-seed ensemble |
| Shribhakti S Vibhuti | Random forest (binned Gini trees, tuning, error analysis) |
| Srikrishna Vaman | k-nearest neighbours, boosted-trees fine-tuning, deployment (FastAPI, dashboard, Docker, Kubernetes) |
| Swaminathan Niharica | K-means clustering model |
