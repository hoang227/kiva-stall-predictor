"""Check that deploy/model.pkl loads and scores loans.   Run: python deploy/check_model.py"""
import sys, pickle
sys.path.insert(0, ".")
from kit.data import load_splits

m = pickle.load(open("deploy/model.pkl", "rb"))
_, _, test = load_splits()
print("five risk scores:", m["model"].predict_risk(test.X[:5]))
print("cut-off:", m["threshold"])
