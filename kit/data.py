"""Load, clean, encode and split the Kiva loans. Every team notebook gets its data from here.

Usage:
    from kit.data import load_splits
    train, val, test = load_splits()
    train.X      # numpy array (loans x features), ready for any model
    train.y      # numpy array, 1 = stalled
    train.names  # what each column of X means
    train.raw    # the same loans as a readable table (country, sector, ...)

numpy and pandas only (project rule: no ML libraries). Only the kit owner edits this file.
"""
from pathlib import Path
from typing import NamedTuple
import os

import numpy as np
import pandas as pd

SEED = 42
DATA_DIR = Path(os.environ.get("KIVA_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))

# Loans posted on or after this date had not finished their funding window when the
# data was collected, so their outcome is unknown.
CUTOFF = "2017-05-27"
VAL_START, TEST_START = "2016-01-01", "2016-07-01"  # train 2014-15 | val Jan-Jun 2016 | test Jul 2016 - May 2017

NUMERIC = ["log_loan_amount", "term_in_months", "n_borrowers", "female_share",
           "paid_before_posting", "mpi"]
CATEGORICAL = ["sector", "activity", "country", "repayment_interval", "partner_id", "posted_month"]
MIN_COUNT = 300  # categories seen fewer times than this in train share one "other" column

# Never use these as inputs: they are filled in or changed after posting (leakage).
LEAKY = ["funded_amount", "funded_time", "lender_count", "tags"]


class Split(NamedTuple):
    X: np.ndarray       # float32, loans x features: numbers scaled, categories one-hot
    y: np.ndarray       # int, 1 = stalled (never fully funded)
    day: np.ndarray     # posting date of each loan, for the daily top-k scores
    raw: pd.DataFrame   # same loans, readable columns (for baselines and the fairness check)
    names: list         # column names of X


def partner_mpi() -> pd.Series:
    """Average poverty score (MPI) of the regions each field partner lends in.

    An area average for the partner, not the borrower's own poverty.
    """
    themes = pd.read_csv(DATA_DIR / "loan_themes_by_region.csv", usecols=["Partner ID", "mpi_region"])
    mpi = (pd.read_csv(DATA_DIR / "kiva_mpi_region_locations.csv", usecols=["LocationName", "MPI"])
           .dropna().drop_duplicates("LocationName").set_index("LocationName")["MPI"])
    themes["MPI"] = themes["mpi_region"].map(mpi)
    return themes.groupby("Partner ID")["MPI"].mean()


def load_loans() -> pd.DataFrame:
    """All kept loans as a readable table: NUMERIC + CATEGORICAL + `stalled` + `posted_time`."""
    df = pd.read_csv(DATA_DIR / "kiva_loans.csv", parse_dates=["posted_time", "disbursed_time"])
    df = df[(df.posted_time < CUTOFF) & df.partner_id.notna()].copy()  # drop unknown outcomes + direct loans

    df["stalled"] = (df.funded_amount < df.loan_amount).astype(int)
    df["log_loan_amount"] = np.log1p(df.loan_amount)
    genders = df.borrower_genders.str.split(", ")
    df["n_borrowers"] = genders.str.len()                                   # NaN when genders missing
    df["female_share"] = genders.apply(lambda g: np.mean([x == "female" for x in g]) if isinstance(g, list) else np.nan)
    df["paid_before_posting"] = (df.disbursed_time < df.posted_time).astype(int)
    df["mpi"] = df.partner_id.map(partner_mpi())                            # ~15% missing
    df["partner_id"] = df.partner_id.astype(int).astype(str)
    df["posted_month"] = df.posted_time.dt.month.astype(str)

    cols = NUMERIC + CATEGORICAL + ["stalled", "posted_time"]
    return df[cols].sort_values("posted_time").reset_index(drop=True)


class Encoder:
    """Turns the readable table into numbers. Learns everything from train only.

    Numbers: gaps filled with the train median (plus a 0/1 "was missing" column), then
    scaled to mean 0, standard deviation 1. Categories: one 0/1 column per common value,
    plus one "other" column for rare or unseen values.
    """

    def fit(self, df: pd.DataFrame) -> "Encoder":
        num = df[NUMERIC]
        self.missing = [c for c in NUMERIC if num[c].isna().any()]
        self.median = num.median()
        filled = num.fillna(self.median)
        self.mean, self.std = filled.mean(), filled.std().replace(0, 1)
        counts = {c: df[c].value_counts() for c in CATEGORICAL}
        self.levels = {c: sorted(v[v >= MIN_COUNT].index) for c, v in counts.items()}
        self.names = (NUMERIC + [f"{c}_missing" for c in self.missing]
                      + [f"{c}={v}" for c in CATEGORICAL for v in self.levels[c] + ["other"]])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = [((df[NUMERIC].fillna(self.median) - self.mean) / self.std).to_numpy(np.float32),
                 df[self.missing].isna().to_numpy(np.float32)]
        for c in CATEGORICAL:
            levels = self.levels[c]
            idx = pd.Categorical(df[c], categories=levels).codes   # -1 = rare or unseen
            onehot = np.zeros((len(df), len(levels) + 1), np.float32)
            onehot[np.arange(len(df)), np.where(idx < 0, len(levels), idx)] = 1
            parts.append(onehot)
        return np.hstack(parts)


def load_splits(df: pd.DataFrame | None = None) -> tuple[Split, ...]:
    """Time-based split: (train, val, test). Tune on val; touch test once, at the end."""
    df = load_loans() if df is None else df
    t = df.posted_time
    parts = [df[t < VAL_START], df[(t >= VAL_START) & (t < TEST_START)], df[t >= TEST_START]]
    enc = Encoder().fit(parts[0])
    return tuple(Split(enc.transform(p), p.stalled.to_numpy(), p.posted_time.dt.date.to_numpy(),
                       p.reset_index(drop=True), enc.names) for p in parts)


def combine(a: Split, b: Split) -> Split:
    """Stack two splits, e.g. combine(train, val) for the final refit before test."""
    return Split(np.vstack([a.X, b.X]), np.concatenate([a.y, b.y]), np.concatenate([a.day, b.day]),
                 pd.concat([a.raw, b.raw], ignore_index=True), a.names)
