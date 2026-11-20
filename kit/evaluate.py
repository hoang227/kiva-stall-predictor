"""One scoring function for every model, so results are comparable.

Usage:
    from kit.evaluate import score, save_result
    val_scores = score(val.y, model.predict_proba(val.X)[:, 1], val.day)
    test_scores = score(test.y, p_test, test.day, threshold=val_scores["threshold"])
    save_result("logreg-hoang", val_scores, test_scores, params={"C": 0.1})
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
TOP_K = (20, 50)


def best_f1_threshold(y_true, y_prob) -> float:
    """The probability cut-off that gives the highest F1. Pick it on validation, reuse it on test."""
    p, r, t = precision_recall_curve(y_true, y_prob)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f1[:-1])])


def top_k(y_true, y_prob, day, k) -> tuple[float, float]:
    """Each day, flag the k riskiest loans. Return (precision, recall) averaged over days.

    Recall is averaged over days that had at least one stalled loan.
    """
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob), "day": np.asarray(day)})
    df["rank"] = df.groupby("day").p.rank(ascending=False, method="first")
    g = df.assign(hit=df.y * (df["rank"] <= k), n=1).groupby("day")[["hit", "y", "n"]].sum()
    precision = (g["hit"] / np.minimum(g["n"], k)).mean()
    recall = (g["hit"] / g["y"])[g["y"] > 0].mean()
    return float(precision), float(recall)


def score(y_true, y_prob, day, threshold: float | None = None) -> dict:
    """All project metrics. threshold=None picks the best-F1 cut-off on this data (use on val only)."""
    if threshold is None:
        threshold = best_f1_threshold(y_true, y_prob)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    out = {
        "pr_auc": average_precision_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "threshold": threshold,
        "stall_rate": float(np.mean(y_true)),
    }
    for k in TOP_K:
        out[f"top{k}_precision"], out[f"top{k}_recall"] = top_k(y_true, y_prob, day, k)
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
    p = [.9, .8, .1, .2, .7, .3]
    d = ["a", "a", "a", "b", "b", "b"]
    # Day a: top-1 is the stalled loan. Day b: top-1 (0.7) is funded, the stalled loan ranks last.
    assert top_k(y, p, d, 1) == (0.5, 0.5)
    assert top_k(y, p, d, 3) == (1 / 3, 1.0)
    s = score(y, p, d, threshold=0.5)
    assert (s["precision"], s["recall"]) == (round(1 / 3, 4), 0.5)
    print("evaluate.py self-check passed")
