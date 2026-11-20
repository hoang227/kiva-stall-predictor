"""Load, clean and split the Kiva loans. Every team notebook gets its data from here.

Usage:
    from kit.data import load_splits, make_preprocessor
    train, val, test = load_splits()      # each has .X, .y, .day
    model = make_pipeline(make_preprocessor(), LogisticRegression())

Only the kit owner edits this file. Try new features in your own notebook first;
if they help, they move in here so everyone gets them (see README).
"""
from pathlib import Path
from typing import NamedTuple
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_DIR = Path(os.environ.get("KIVA_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))

# Loans posted on or after this date had not finished their funding window when the
# data was collected, so their outcome is unknown.
CUTOFF = "2017-05-27"
VAL_START, TEST_START = "2016-01-01", "2016-07-01"  # train 2014-15 | val Jan-Jun 2016 | test Jul 2016 - May 2017

NUMERIC = ["log_loan_amount", "term_in_months", "n_borrowers", "female_share",
           "paid_before_posting", "mpi"]
CATEGORICAL = ["sector", "activity", "country", "repayment_interval", "partner_id", "posted_month"]
FEATURES = NUMERIC + CATEGORICAL

# Never use these as inputs: they are filled in or changed after posting (leakage).
LEAKY = ["funded_amount", "funded_time", "lender_count", "tags"]


class Split(NamedTuple):
    X: pd.DataFrame   # FEATURES columns, raw (not yet encoded)
    y: pd.Series      # 1 = stalled (never fully funded)
    day: pd.Series    # posting date, used for the daily top-k scores


def partner_mpi() -> pd.Series:
    """Average poverty score (MPI) of the regions each field partner lends in.

    An area average for the partner, not the borrower's own poverty.
    """
    themes = pd.read_csv(DATA_DIR / "loan_themes_by_region.csv", usecols=["Partner ID", "mpi_region"])
    mpi = (pd.read_csv(DATA_DIR / "kiva_mpi_region_locations.csv", usecols=["LocationName", "MPI"])
           .dropna().drop_duplicates("LocationName").set_index("LocationName").MPI)
    themes["MPI"] = themes.mpi_region.map(mpi)
    return themes.groupby("Partner ID").MPI.mean()


def load_loans() -> pd.DataFrame:
    """All kept loans, one row each: FEATURES + `stalled` + `posted_time`."""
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

    return df[FEATURES + ["stalled", "posted_time"]].sort_values("posted_time").reset_index(drop=True)


def load_splits(df: pd.DataFrame | None = None) -> tuple[Split, ...]:
    """Time-based split: (train, val, test). Tune on val; touch test once, at the end."""
    df = load_loans() if df is None else df
    t = df.posted_time
    parts = [df[t < VAL_START], df[(t >= VAL_START) & (t < TEST_START)], df[t >= TEST_START]]
    return tuple(Split(p[FEATURES], p.stalled, p.posted_time.dt.date) for p in parts)


def make_preprocessor() -> ColumnTransformer:
    """The shared encoding step. Put it first in your sklearn pipeline.

    Numbers: fill gaps with the median (plus a 'was missing' column), then scale.
    Categories: one column per value; values seen fewer than 20 times are pooled.
    """
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CATEGORICAL),
    ])
