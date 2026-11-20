"""One scoring function for every model, so results are comparable. numpy and pandas only.

Usage:
    from kit.evaluate import score, save_result
    val_scores = score(val.y, risk_val, val.day)
    test_scores = score(test.y, risk_test, test.day, threshold=val_scores["threshold"])
    save_result("logreg-hoang", val_scores, test_scores, params={"lam": 0.01})

`risk` is any number per loan where higher = more likely to stall (a probability is fine).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
TOP_K = (20, 50)


def pr_curve(y_true, risk):
    """Precision, recall and the cut-off at every distinct risk value, highest cut-off first."""
    y, r = np.asarray(y_true), np.asarray(risk, dtype=float)
    order = np.argsort(-r, kind="mergesort")
    y, r = y[order], r[order]
    last = np.r_[np.flatnonzero(np.diff(r)), len(r) - 1]   # last loan of each tied group
    tp = np.cumsum(y)[last]                                # stalled loans flagged at each cut-off
    flagged = last + 1
    return tp / flagged, tp / max(y.sum(), 1), r[last]


def pr_auc(y_true, risk) -> float:
    """Area under the precision-recall curve (average precision): mean precision, weighted by recall gained."""
    precision, recall, _ = pr_curve(y_true, risk)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def best_f1_threshold(y_true, risk) -> float:
    """The cut-off with the highest F1. Pick it on validation, reuse it on test."""
    precision, recall, cutoffs = pr_curve(y_true, risk)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(cutoffs[np.argmax(f1)])


def top_k(y_true, risk, day, k) -> tuple[float, float]:
    """Each day, flag the k riskiest loans. Return (precision, recall) averaged over days.

    Recall is averaged over days that had at least one stalled loan.
    """
    df = pd.DataFrame({"y": np.asarray(y_true), "r": np.asarray(risk), "day": np.asarray(day)})
    df["rank"] = df.groupby("day")["r"].rank(ascending=False, method="first")
    df["hit"] = df["y"] * (df["rank"] <= k)
    g = df.groupby("day").agg(hit=("hit", "sum"), y=("y", "sum"), n=("y", "size"))
    precision = (g["hit"] / np.minimum(g["n"], k)).mean()
    recall = (g["hit"] / g["y"])[g["y"] > 0].mean()
    return float(precision), float(recall)


def score(y_true, risk, day, threshold: float | None = None) -> dict:
    """All project metrics. threshold=None picks the best-F1 cut-off on this data (use on val only)."""
    y = np.asarray(y_true)
    if threshold is None:
        threshold = best_f1_threshold(y, risk)
    pred = np.asarray(risk) >= threshold
    tp, fp, fn = np.sum(pred & (y == 1)), np.sum(pred & (y == 0)), np.sum(~pred & (y == 1))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    out = {
        "pr_auc": pr_auc(y, risk),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "accuracy": np.mean(pred == (y == 1)),
        "threshold": threshold,
        "stall_rate": y.mean(),
    }
    for k in TOP_K:
        out[f"top{k}_precision"], out[f"top{k}_recall"] = top_k(y, risk, day, k)
    return {k: round(float(v), 4) for k, v in out.items()}


def save_result(name: str, val: dict, test: dict, params: dict | None = None) -> Path:
    """Write results/<name>.json, so the final comparison table is built from files, not copy-paste."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps({"name": name, "params": params or {}, "val": val, "test": test}, indent=2, default=str))
    return path


def results_table(split: str = "val") -> pd.DataFrame:
    """Every saved result on one split, best PR-AUC first. Choose the winner on "val"."""
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS_DIR.glob("*.json"))]
    return pd.DataFrame([{"name": r["name"], **r[split]} for r in rows]).set_index("name").sort_values("pr_auc", ascending=False)


if __name__ == "__main__":  # self-check: python -m kit.evaluate
    y = [1, 0, 0, 1, 0, 0]
    r = [.9, .8, .1, .2, .7, .3]
    d = ["a", "a", "a", "b", "b", "b"]
    # Ranked: .9(stall) .8 .7 .3 .2(stall) .1 -> precision 1/1 at recall .5, 2/5 at recall 1.
    assert abs(pr_auc(y, r) - (0.5 * 1 + 0.5 * 2 / 5)) < 1e-9
    assert pr_auc([1, 0, 1, 0], [.5, .5, .5, .5]) == 0.5        # ties: all-or-nothing, like sklearn
    # Day a: top-1 is the stalled loan. Day b: top-1 (0.7) is funded, the stalled loan ranks last.
    assert top_k(y, r, d, 1) == (0.5, 0.5)
    assert top_k(y, r, d, 3) == (1 / 3, 1.0)
    s = score(y, r, d, threshold=0.5)
    assert (s["precision"], s["recall"], s["accuracy"]) == (round(1 / 3, 4), 0.5, 0.5)
    assert best_f1_threshold(y, r) == 0.9                         # F1: .67 at 0.9, beats .57 at 0.2
    print("evaluate.py self-check passed")
