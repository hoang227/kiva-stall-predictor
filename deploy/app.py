"""Web API + dashboard for the deployed Kiva stall model.

Run locally (from the repo folder):  uvicorn deploy.app:app --port 8000
Then open http://localhost:8000

Endpoints
  GET  /                     dashboard page
  GET  /health               "ok" when the model is loaded (Kubernetes checks this)
  GET  /options              allowed values for the form (sectors, countries, ...)
  POST /predict              one loan in, risk score out
  POST /whatif               one loan in: its risk, plus how the risk changes if the loan is changed
  GET  /metrics              live monitoring: request counts, latency, flag rate, input drift
  POST /monitoring/replay    send a batch of past loans through the model (demo of drift monitoring)
  POST /monitoring/reset     clear the monitoring window
"""
import os, sys, json, time, pickle, threading
from collections import deque, Counter
from pathlib import Path
from datetime import date
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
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

# Dashboard data (made by make_dashboard_data.py): reference distributions for drift + replay loans
DATA_FILE = HERE / "static" / "data.json"
dashboard_data = json.load(open(DATA_FILE)) if DATA_FILE.exists() else {}
reference = dashboard_data.get("monitoring_reference")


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


def to_rows(loans: List[Loan]) -> pd.DataFrame:
    """Build the same readable columns as kit/data.py load_loans(), one row per loan."""
    rows = []
    for loan in loans:
        genders = [g.strip().lower() for g in loan.borrower_genders]
        posted = loan.posted_date or date.today()
        partner = str(loan.partner_id) if loan.partner_id else "unknown"
        rows.append({
            "log_loan_amount": np.log1p(loan.loan_amount),
            "term_in_months": loan.term_in_months,
            "n_borrowers": len(genders),
            "female_share": np.mean([g == "female" for g in genders]),
            "paid_before_posting": int(loan.paid_before_posting),
            "mpi": bundle["mpi_by_partner"].get(partner, np.nan),
            "sector": loan.sector, "activity": loan.activity, "country": loan.country,
            "repayment_interval": loan.repayment_interval, "partner_id": partner,
            "posted_month": str(posted.month),
        })
    return pd.DataFrame(rows, columns=NUMERIC + CATEGORICAL)


def to_row(loan: Loan) -> pd.DataFrame:
    return to_rows([loan])


def score_loans(loans: List[Loan]) -> np.ndarray:
    return model.predict_risk(encoder.transform(to_rows(loans)))


# ---- live monitoring -----------------------------------------------------------------
# Kept in memory per pod (each Kubernetes replica has its own window).
WINDOW = 1000
lock = threading.Lock()
started_at = time.time()
latency_ms = {}                                # endpoint -> deque of milliseconds
requests_total, errors_total = Counter(), Counter()
recent_inputs = deque(maxlen=WINDOW)           # what the model saw, for drift
recent_risks = deque(maxlen=WINDOW)


def monitor_values(row: dict) -> dict:
    """The inputs we watch for drift, in the same form as the reference made from the training data."""
    fs = row["female_share"]
    return {"loan amount": float(row["log_loan_amount"]),
            "term": float(row["term_in_months"]),
            "borrowers": float(row["n_borrowers"]),
            "gender mix": "all women" if fs >= 0.99 else ("no women" if fs <= 0.01 else "mixed"),
            "country": row["country"], "sector": row["sector"],
            "poverty score missing": "yes" if pd.isna(row["mpi"]) else "no"}


def record(rows: pd.DataFrame, risks: np.ndarray):
    with lock:
        for row, r in zip(rows.to_dict("records"), risks):
            recent_inputs.append(monitor_values(row))
            recent_risks.append(float(r))


def psi(ref_share: np.ndarray, cur_share: np.ndarray) -> float:
    """Population stability index: 0 = same as training; above 0.2 = clear drift."""
    eps = 1e-4
    a, b = np.clip(ref_share, eps, None), np.clip(cur_share, eps, None)
    return float(np.sum((b - a) * np.log(b / a)))


def drift_report() -> list:
    if not reference or len(recent_inputs) < 50:
        return []
    out = []
    for name, ref in reference["inputs"].items():
        values = [x[name] for x in recent_inputs]
        if ref["type"] == "numeric":
            counts = np.bincount(np.searchsorted(ref["edges"], values, side="right"),
                                 minlength=len(ref["share"]))
            labels = ref["labels"]
        else:
            cats = ref["categories"]
            idx = [cats.index(v) if v in cats else len(cats) - 1 for v in values]   # last = "other"
            counts = np.bincount(idx, minlength=len(cats))
            labels = cats
        cur = counts / counts.sum()
        value = psi(np.array(ref["share"]), cur)
        biggest = int(np.argmax(np.abs(cur - np.array(ref["share"]))))
        out.append({"input": name, "psi": round(value, 3),
                    "status": "stable" if value < 0.1 else ("watch" if value < 0.2 else "drift"),
                    "biggest_change": f"{labels[biggest]}: {ref['share'][biggest]:.0%} in training → {cur[biggest]:.0%} now"})
    return sorted(out, key=lambda r: -r["psi"])


# ---- the app -------------------------------------------------------------------------
app = FastAPI(title="Kiva stall predictor")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.middleware("http")
async def time_requests(request: Request, call_next):
    """Measure how long every API call takes (skips the static dashboard files)."""
    t = time.perf_counter()
    response = await call_next(request)
    path = request.url.path
    if not path.startswith("/static") and path != "/favicon.ico":
        ms = (time.perf_counter() - t) * 1000
        with lock:
            latency_ms.setdefault(path, deque(maxlen=WINDOW)).append(ms)
            requests_total[path] += 1
            if response.status_code >= 400:
                errors_total[path] += 1
    return response


@app.get("/")
def dashboard():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": "gradient boosting", "settings": bundle["settings"],
            "trees": len(model.trees_), "pod": os.environ.get("HOSTNAME", "local")}


@app.get("/options")
def options():
    return {c: state["levels"][c] for c in ["sector", "activity", "country", "repayment_interval", "partner_id"]}


@app.post("/predict")
def predict(loan: Loan):
    try:
        rows = to_row(loan)
        risk = float(model.predict_risk(encoder.transform(rows))[0])
    except Exception as e:                    # bad input should not crash the server
        raise HTTPException(status_code=400, detail=str(e))
    record(rows, [risk])
    known = {c: getattr(loan, c) in state["levels"][c] for c in ["sector", "activity", "country"]}
    return {"risk": round(risk, 4), "flagged": risk >= threshold,
            "threshold": round(threshold, 4), "known_values": known}


# ---- what-if advisor -------------------------------------------------------------------
TERMS = [6, 8, 10, 12, 14, 17, 20, 26, 32]
support = dashboard_data.get("whatif_support", {})


def usual_range(loan: Loan) -> tuple:
    """Terms and amounts this loan's field partner (else country) used in 2014-15 (10th-90th percentile)."""
    r = (support.get("partner", {}).get(str(loan.partner_id or "")) or support.get("country", {}).get(loan.country)
         or support.get("all") or {"term": [0, 1e9], "amount": [0, 1e9]})
    return r["term"], r["amount"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


@app.post("/whatif")
def whatif(loan: Loan):
    """Re-score changed versions of the loan that a field partner could actually choose before posting.

    These are the model's what-ifs: they show how the score moves, learned from past loans.
    They are associations, not guaranteed causal effects.
    """
    posted = loan.posted_date or date.today()
    (term_lo, term_hi), (amount_lo, _) = usual_range(loan)
    variants = [("Original loan", None, loan)]
    for share, label in [(0.5, "Split into two loans of ${:,.0f}"), (0.75, "Ask for ${:,.0f} instead")]:
        amount = max(25, round(loan.loan_amount * share / 25) * 25)
        if amount < loan.loan_amount and amount >= amount_lo:
            variants.append((label.format(amount), "amount", loan.model_copy(update={"loan_amount": amount})))
    for term in TERMS:
        # only terms this partner/country really used, and never cut a term by more than 40%
        if term != loan.term_in_months and term_lo <= term <= term_hi and term >= 0.6 * loan.term_in_months:
            variants.append((f"{term}-month term instead of {loan.term_in_months:g}", "term",
                             loan.model_copy(update={"term_in_months": term})))
    for rep in state["levels"]["repayment_interval"]:
        if rep != loan.repayment_interval:
            variants.append((f"{rep.capitalize()} repayment instead of {loan.repayment_interval}", "repayment",
                             loan.model_copy(update={"repayment_interval": rep})))
    for k in (1, 2, 3):
        month = (posted.month - 1 + k) % 12 + 1
        new_date = date(posted.year + (posted.month - 1 + k) // 12, month, 1)
        variants.append((f"Post in {MONTHS[month - 1]} instead", "timing",
                         loan.model_copy(update={"posted_date": new_date})))

    try:
        risks = score_loans([v[2] for v in variants])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    base = float(risks[0])
    record(to_row(loan), [base])

    # best single change of each kind, then all of them together
    best = {}
    for (label, kind, v), r in zip(variants[1:], risks[1:]):
        if kind and (kind not in best or r < best[kind][1]):
            best[kind] = (label, float(r), v)
    helpful = {k: b for k, b in best.items() if b[1] < base - 0.01}
    suggestions = [{"change": b[0], "kind": k, "risk": round(b[1], 4), "drop": round(base - b[1], 4),
                    "flagged": b[1] >= threshold} for k, b in sorted(helpful.items(), key=lambda kv: kv[1][1])]
    combined = None
    if len(helpful) > 1:
        update = {}
        for k, (_, _, v) in helpful.items():
            field = {"amount": "loan_amount", "term": "term_in_months",
                     "repayment": "repayment_interval", "timing": "posted_date"}[k]
            update[field] = getattr(v, field)
        r = float(score_loans([loan.model_copy(update=update)])[0])
        combined = {"change": " + ".join(b[0] for b in helpful.values()), "risk": round(r, 4),
                    "drop": round(base - r, 4), "flagged": r >= threshold}
    return {"risk": round(base, 4), "flagged": base >= threshold, "threshold": round(threshold, 4),
            "suggestions": suggestions, "combined": combined,
            "usual_range": {"term_months": [term_lo, term_hi], "min_amount": round(amount_lo)},
            "note": "Model-based what-ifs learned from past loans: they show how the score moves, not a guarantee."}


# ---- monitoring endpoints ------------------------------------------------------------
@app.get("/metrics")
def metrics():
    with lock:
        lat = {path: {"count": len(v), "p50_ms": round(float(np.percentile(v, 50)), 1),
                      "p95_ms": round(float(np.percentile(v, 95)), 1),
                      "p99_ms": round(float(np.percentile(v, 99)), 1)}
               for path, v in latency_ms.items() if path in ("/predict", "/whatif", "/monitoring/replay") and v}
        risks = np.array(recent_risks)
        flag_rate = float((risks >= threshold).mean()) if len(risks) else None
    return {"pod": os.environ.get("HOSTNAME", "local"),
            "uptime_s": round(time.time() - started_at),
            "requests": dict(requests_total), "errors": dict(errors_total),
            "latency": lat,
            "loans_in_window": len(risks), "window": WINDOW,
            "flag_rate": None if flag_rate is None else round(flag_rate, 4),
            "flag_rate_reference": reference.get("flag_rate_reference") if reference else None,
            "mean_risk": round(float(risks.mean()), 4) if len(risks) else None,
            "drift": drift_report()}


@app.post("/monitoring/replay")
def replay(period: str = "2017", n: int = 300):
    """Score a batch of real past loans, as if they had just been posted, to show drift monitoring."""
    pool = dashboard_data.get("replay_loans", {}).get(period)
    if not pool:
        raise HTTPException(status_code=404, detail=f"no replay loans for {period}")
    loans = [Loan(**x) for x in pool[:max(1, min(n, len(pool)))]]
    t = time.perf_counter()
    risks = score_loans(loans)
    ms = (time.perf_counter() - t) * 1000
    record(to_rows(loans), risks)
    return {"scored": len(loans), "period": period, "model_ms_per_loan": round(ms / len(loans), 2)}


@app.post("/monitoring/reset")
def reset():
    with lock:
        recent_inputs.clear(); recent_risks.clear()
        latency_ms.clear(); requests_total.clear(); errors_total.clear()
    return {"status": "cleared"}
