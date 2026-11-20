# Kit guide

How to plug your model into the shared kit. About 10 minutes to read.

## What the kit is

The kit is two files that everyone shares:

- `kit/data.py` gives you the loans, already cleaned, turned into numbers and split by date.
- `kit/evaluate.py` scores your model the same way as everyone else's.

You write **only your model**. Because everyone uses the same data and the same scoring, our results can go side by side in one table.

```
raw CSVs ──> kit/data.py ──> train / val / test ──> YOUR MODEL ──> kit/evaluate.py ──> results/<you>.json
```

## 1. Set up (once)

1. Clone the repo: `git clone https://github.com/hoang227/kiva-stall-predictor.git`
2. Go into it: `cd kiva-stall-predictor`
3. Make an environment: `python -m venv .venv`
4. Turn it on: `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`)
5. Install the packages: `pip install -r requirements.txt`
6. Download the [Kaggle dataset](https://www.kaggle.com/datasets/kiva/data-science-for-good-kiva-crowdfunding).
7. Put these three files in a folder called `data/`:
   `kiva_loans.csv`, `kiva_mpi_region_locations.csv`, `loan_themes_by_region.csv`
8. Check it works: `python -m kit.evaluate`. It prints `evaluate.py self-check passed`.

## 2. Start your notebook

1. Run `git pull` to get the newest kit.
2. Copy `notebooks/TEMPLATE.ipynb` to `notebooks/<model>-<yourname>.ipynb`.
3. Set `NAME = "<model>-<yourname>"` in the first cell.
4. Run the first cell. It loads the data in about 10 seconds.

`notebooks/logreg-hoang.ipynb` is a finished example of the same template.

## 3. What you get

The first cell gives you three splits. Each one is cut by **posting date**, so we always train on the past and test on the future.

| Split | Loans posted | Loans | Stalled | Use it to |
|---|---|---|---|---|
| `train` | 2014 – 2015 | 345,630 | 6.5% | fit your model |
| `val` | Jan – Jun 2016 | 93,172 | 6.6% | choose your settings |
| `test` | Jul 2016 – May 2017 | 193,746 | 5.5% | score once, at the very end |

Each split has five parts:

| Part | What it is |
|---|---|
| `train.X` | numpy array, one row per loan, 321 columns. **This is your model's input.** |
| `train.y` | numpy array of 0/1. 1 = the loan **stalled** (it was never fully funded). |
| `train.names` | what each column of `X` means, e.g. `"country=Kenya"` |
| `train.day` | the posting date of each loan (used for the daily top-k scores) |
| `train.raw` | the same loans as a readable table (country, sector, ...). For exploring, not for training. |

What is inside `X`:

- **6 number columns**, scaled so each has average 0 and spread 1: loan amount (log), term in months, number of borrowers, share of female borrowers, paid-before-posting, poverty score (MPI) of the partner's region.
- **3 "was missing" columns** (0/1): some loans have no gender or poverty data. The gap is filled with a typical value and flagged here.
- **312 category columns** (0/1, "one-hot"): one column per sector, activity, country, repayment type, field partner and posting month. Exactly one column per category is 1. Rare values share an `=other` column.

Columns that reveal the answer (like `funded_amount`) are already removed. This is called **leakage**: a model that sees them looks great in testing but is useless in real life.

## 4. Write your model

**Rule from the brief: no ready-made models.** Write your model yourself with numpy (and pandas if you like). Do not import scikit-learn, LightGBM, XGBoost, PyTorch or similar.

Your model is a class with two methods:

```python
class MyModel:
    def __init__(self, **params):    # settings, e.g. depth=5
        self.params = params

    def fit(self, X, y):              # learn from train.X and train.y
        ...
        return self

    def predict_risk(self, X):       # one number per loan, higher = more likely to stall
        ...
```

`predict_risk` can return a probability, but it does not have to. Any score where higher means riskier works.

**Tips for 345,000 rows:**
- Build and debug on a small slice first: `train.X[:20_000]`, `train.y[:20_000]`. Use the full data at the end.
- Avoid Python loops over loans. Use numpy operations on whole arrays.
- The data uses about 1.5 GB of memory. Close other notebooks if you get a `MemoryError`.
- For tree models, try only a few split points per column (for example, 20 quantiles).

## 5. Tune, then test

The template already has these cells. You only fill in `grid`.

1. **Tune on val.** List the settings to try in `grid`. The cell fits each one on `train` and scores it on `val`. It keeps the best.
2. **Final test, once.** The last cell refits the best setting on train + val. It scores on `test` and saves `results/<NAME>.json`.
3. **Do not go back and re-tune after you see test scores.** That turns the test into a second validation set, and the result no longer means anything.

### What the scores mean

| Score | Meaning |
|---|---|
| **PR-AUC** | **The main score.** 0 to 1: how well your model ranks stalled loans above funded ones. Guessing scores 0.06 (the stall rate). |
| Precision | Of the loans you flag, the share that really stall. |
| Recall | Of all loans that stall, the share you flag. |
| F1 | One number that balances precision and recall. |
| Accuracy | Share of loans predicted correctly. Misleading here: "always funded" gets 94%. |
| Top-20 / top-50 | Each day, take your 20 (or 50) riskiest loans. Precision/recall among them, averaged over days. |
| Threshold | The cut-off on your risk score that turns it into "flag / don't flag". It is chosen on val to get the best F1. |

To beat: country × sector baseline, test PR-AUC **0.133**. Logistic regression: **0.338**.

## 6. Share your work

1. Commit only your notebook and your results file: `git add notebooks/<yours>.ipynb results/<NAME>.json`
2. Commit: `git commit -m "Add <model> (<your name>)"`
3. Get others' work first: `git pull`
4. Push: `git push`

Not comfortable with git? Send your notebook and results file to Hoang. He will push them.

## 7. The rules

These rules make every result comparable.

- Get data only from `load_splits()`. Do not re-clean it in your notebook.
- Do not change the columns of `X`. Change only your model and its settings.
- Choose settings on `val` only. Score on `test` once.
- Score with `score()` from the kit.
- Do not edit files in `kit/`. Hoang keeps one version of them.

## 8. Questions

**I have an idea for a new feature.** Try it in your own notebook first, as an "extra experiment". Use `train.raw` to build it and stack it onto `X` with `np.hstack`. If it helps, tell Hoang. He adds it to the kit for everyone.

**The kit changed. What do I do?** Run `git pull`, then re-run your notebook. Before the final results table, everyone re-runs once on the final kit.

**Which model should I pick?** Any model you can write yourself. Claim it in the group chat so we don't double up. Ideas:

- Perceptron or linear SVM, trained with gradient descent
- Naive Bayes
- Decision tree (limit the depth)
- Random forest (many small trees, each on a random sample of loans and columns)
- Gradient boosting (shallow trees, each one fixing the errors of the ones before)
- k-nearest neighbours (slow at this size: use a sample)

Logistic regression is taken (Hoang).

**What goes in the report?** Each model owner writes a short section and makes one slide. Include your model, the settings you tried, your val and test scores, and one example where your model is wrong, with a guess why.
