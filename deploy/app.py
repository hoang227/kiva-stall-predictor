"""Web API + dashboard for the deployed Kiva stall model.

Run locally (from the repo folder):  uvicorn deploy.app:app --port 8000
Then open http://localhost:8000

Endpoints
  GET  /          dashboard page
  GET  /health    "ok" when the model is loaded (Kubernetes checks this)
  GET  /options   allowed values for the form (sectors, countries, ...)
  POST /predict   one loan in, risk score out
"""
import sys, pickle
from pathlib import Path
from datetime import date
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # so kit/ and deploy/ are found
from kit.data import Encoder, NUMERIC, CATEGORICAL
import deploy.gbdt                             # noqa: F401  (pickle needs the model class)

# ---- load the saved model once, at start-up ------------------------------------------
bundle = pickle.load(open(HERE / "model.pkl", "rb"))
model, threshold = bundle["model"], bundle["threshold"]
state = bundle["encoder_state"]

encoder = Encoder()                            # rebuild the kit's encoder from plain numbers
encoder.missing = state["missing"]
encoder.median = pd.Series(state["median"])
encoder.mean = pd.Series(state["mean"])
encoder.std = pd.Series(state["std"])
encoder.levels = state["levels"]
encoder.names = state["names"]


# ---- what a request looks like -------------------------------------------------------
class Loan(BaseModel):
    loan_amount: float = Field(..., gt=0, description="US dollars")
    term_in_months: float = Field(..., gt=0)
    borrower_genders: List[str] = Field(..., min_length=1, description='e.g. ["female", "male"]')
    sector: str
    activity: str
    country: str
    repayment_interval: str = "monthly"
    partner_id: Optional[str] = None          # field partner id, if known
    posted_date: Optional[date] = None        # defaults to today
    paid_before_posting: bool = True          # true for almost all field-partner loans


def to_row(loan: Loan) -> pd.DataFrame:
    """Build the same readable columns as kit/data.py load_loans(), for one loan."""
    genders = [g.strip().lower() for g in loan.borrower_genders]
    posted = loan.posted_date or date.today()
    partner = str(loan.partner_id) if loan.partner_id else "unknown"
    row = {
        "log_loan_amount": np.log1p(loan.loan_amount),
        "term_in_months": loan.term_in_months,
        "n_borrowers": len(genders),
        "female_share": np.mean([g == "female" for g in genders]),
        "paid_before_posting": int(loan.paid_before_posting),
        "mpi": bundle["mpi_by_partner"].get(partner, np.nan),
        "sector": loan.sector, "activity": loan.activity, "country": loan.country,
        "repayment_interval": loan.repayment_interval, "partner_id": partner,
        "posted_month": str(posted.month),
    }
    return pd.DataFrame([row], columns=NUMERIC + CATEGORICAL)


# ---- the app -------------------------------------------------------------------------
app = FastAPI(title="Kiva stall predictor")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def dashboard():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": "gradient boosting", "settings": bundle["settings"],
            "trees": len(model.trees_)}


@app.get("/options")
def options():
    return {c: state["levels"][c] for c in ["sector", "activity", "country", "repayment_interval", "partner_id"]}


@app.post("/predict")
def predict(loan: Loan):
    try:
        X = encoder.transform(to_row(loan))
    except Exception as e:                    # bad input should not crash the server
        raise HTTPException(status_code=400, detail=str(e))
    risk = float(model.predict_risk(X)[0])
    known = {c: getattr(loan, c) in state["levels"][c] for c in ["sector", "activity", "country"]}
    return {"risk": round(risk, 4), "flagged": risk >= threshold,
            "threshold": round(threshold, 4), "known_values": known}
