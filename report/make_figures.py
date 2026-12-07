"""Recreate the report figures (Figures 1-9) for the Kiva Stall Predictor report.

Run from the repo root:   python report/make_figures.py
Writes PNGs to report/figs/.  Figure 10 is the GBDT notebook's own diagnostics plot
(notebooks/gbdt-guosheng.ipynb, cell 9) and is not redrawn here.

Fig 5 and 6 are read live from results/*.json.  Figs 2, 3, 4, 7, 8, 9 use numbers that the model
notebooks PRINT but do not save, so they are copied below with the notebook and cell they came from.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]   # repo root (this file lives in report/)
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)

NAVY, TEAL, ORANGE, GREY = "#1F3A5F", "#2A7F8E", "#C8641C", "#8A8F98"
COL = {"Always funded": "#B9BDC4", "Country x sector": "#8A8F98", "Logistic regression": "#2C6FB7",
       "Linear/RBF SVM": "#7A52A3", "Random forest": "#3C9A5F", "GBDT": ORANGE,
       "KNN": "#C2A13A", "K-means": "#C0507A"}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.edgecolor": "#555",
                     "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight"})

def save(fig, name):
    fig.savefig(OUT / name); plt.close(fig); print("wrote", name)

# ---------------------------------------------------------------- Fig 1: pipeline
def fig1():
    fig, ax = plt.subplots(figsize=(10.5, 4.3)); ax.set_xlim(0, 10.5); ax.set_ylim(0, 4.3); ax.axis("off")
    def box(x, y, w, h, title, body, fc="#EAF1F8", ec=NAVY, tc=NAVY, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec,
                                    lw=1.2, ls="--" if dashed else "-"))
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=8.6, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top", fontsize=7.2, color="#222", linespacing=1.35)
    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, color="#444", lw=1.2))
    w, h = 2.3, 1.7
    top, bot = 2.35, 0.2
    xs = [0.1, 2.75, 5.4, 8.05]
    box(xs[0], top, w, h, "1. Raw data", "kiva_loans.csv\nkiva_mpi_region_locations.csv\nloan_themes_by_region.csv\n(Kaggle, not in repo)")
    box(xs[1], top, w, h, "2. Clean + label", "field-partner loans only\nposted 1 Jan 2014 - 26 May 2017\nstalled = funded < requested\nleaky columns dropped")
    box(xs[2], top, w, h, "3. Features (321 cols)", "6 numeric + 3 missing flags\n312 one-hot (sector, activity,\ncountry, partner, month...)\npartner poverty score (MPI)")
    box(xs[3], top, w, h, "4. Time split", "train: 2014-15 (345,630)\nval: Jan-Jun 2016 (93,172)\ntest: Jul 2016-May 2017\n(193,746); encoder fit on train")
    box(xs[3], bot, w, h, "5. Models from scratch", "2 baselines + logistic regression,\nSVM, random forest, GBDT, KNN,\nK-means (numpy only)", fc="#FDF1E7", ec=ORANGE, tc=ORANGE)
    box(xs[2], bot, w, h, "6. Tune on validation", "choose settings and the\nclassification threshold on val\nonly; test is not used", fc="#FDF1E7", ec=ORANGE, tc=ORANGE)
    box(xs[1], bot, w, h, "7. Refit + test once", "refit on train + val,\nscore test once with the val\nthreshold; save results/*.json", fc="#FDF1E7", ec=ORANGE, tc=ORANGE)
    box(xs[0], bot, w, h, "8. Pick best by val", "comparison table -> GBDT\ndeployed: FastAPI + Docker +\nKubernetes (Section 8)", fc="#E8F4EE", ec="#2E7D4F", tc="#2E7D4F")
    for i in range(3): arrow(xs[i] + w, top + h / 2, xs[i + 1], top + h / 2)
    arrow(xs[3] + w / 2, top, xs[3] + w / 2, bot + h)
    for i in (3, 2, 1): arrow(xs[i], bot + h / 2, xs[i - 1] + w, bot + h / 2)
    save(fig, "fig1_pipeline.png")

# ---------------------------------------------------------------- Fig 2: split
def fig2():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    spans = [("Train", "Jan 2014 - Dec 2015", "345,630 loans, 6.5% stall", 0, 24, "#2C6FB7"),
             ("Val", "Jan-Jun 2016", "93,172 loans, 6.6%", 24, 6, "#E0A526"),
             ("Test", "Jul 2016 - May 2017", "193,746 loans, 5.5%", 30, 11, ORANGE)]
    for name, dates, n, st, wd, c in spans:
        a.barh(0, wd, left=st, color=c, height=0.5, edgecolor="white")
        a.text(st + wd / 2, 0, name, ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    a.text(12, -0.42, "Train: Jan 2014 - Dec 2015\n345,630 loans, 6.5% stall", ha="center", va="top", fontsize=7)
    a.text(27, 0.42, "Val: Jan-Jun 2016\n93,172 loans, 6.6%", ha="center", va="bottom", fontsize=7)
    a.text(35.5, -0.42, "Test: Jul 2016 - May 2017\n193,746 loans, 5.5%", ha="center", va="top", fontsize=7)
    a.set_xlim(0, 41); a.set_ylim(-1.1, 1.1); a.set_yticks([])
    a.set_xticks([0, 12, 24, 30, 41]); a.set_xticklabels(["Jan 14", "Jan 15", "Jan 16", "Jul 16", "May 17"], fontsize=7)
    a.spines["left"].set_visible(False); a.set_title("Time-based split (months drawn to scale)")
    months = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"]
    rate = [10.19, 5.45, 7.17, 9.53, 8.13, 5.85, 5.85, 1.53, 3.06, 0.97, 4.37]   # logreg-hoang.ipynb cell 11
    b.bar(range(11), rate, color=ORANGE); b.axhline(5.54, ls="--", c=GREY, lw=1)
    b.text(10.4, 5.9, "test average 5.5%", ha="right", fontsize=7, color=GREY)
    b.set_xticks(range(11)); b.set_xticklabels(months, fontsize=7); b.set_ylabel("stall rate (%)")
    b.set_title("Stall rate by month in the test period (Jul 16 - May 17)")
    save(fig, "fig2_split.png")

# ---------------------------------------------------------------- Fig 3: drivers
def fig3():   # svm-bhuvin.ipynb cell 8 (train split)
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.2))
    base = 6.5
    def panel(a, labels, vals, title, horiz=False):
        if horiz:
            a.barh(labels[::-1], vals[::-1], color=TEAL); a.axvline(base, ls="--", c=GREY, lw=1); a.set_xlabel("stall rate (%)")
        else:
            a.bar(labels, vals, color=TEAL); a.axhline(base, ls="--", c=GREY, lw=1); a.set_ylabel("stall rate (%)")
        a.set_title(title)
    panel(ax[0, 0], ["<=250", "250-425", "425-675", "675-1,150", ">1,150"], [0.2, 2.2, 5.8, 11.4, 13.5], "Loan amount (USD)")
    panel(ax[0, 1], ["no women", "mixed", "all women"], [13.9, 6.4, 4.1], "Female share of borrowers")
    panel(ax[1, 0], ["bullet", "irregular", "monthly"], [11.0, 2.1, 8.8], "Repayment interval")
    panel(ax[1, 1], ["Housing", "Transportation", "Retail", "Clothing", "Services", "Agriculture", "Food", "Personal Use", "Education", "Arts"],
          [13.9, 9.2, 8.4, 8.2, 6.2, 6.2, 5.1, 5.1, 1.1, 0.0], "Sector (10 of 15)", horiz=True)
    for a in ax.ravel(): a.tick_params(labelsize=7.5)
    fig.text(0.5, -0.01, "Dashed line = overall train stall rate (6.5%).", ha="center", fontsize=7.5, color="#444")
    fig.tight_layout(); save(fig, "fig3_drivers.png")

# ---------------------------------------------------------------- Fig 4: SVM ladder
def fig4():   # svm-bhuvin.ipynb cell 49
    items = [("Linear, over-regularised (lambda=0.1)", 0.3025), ("Linear, default settings", 0.3514),
             ("Linear, tuned, no class weights", 0.3705), ("Linear, tuned + class weights", 0.3719),
             ("Logistic regression (reference)", 0.3734), ("RBF (random features), typical seed", 0.3916),
             ("RBF, best sigma (6)", 0.3953), ("RBF, ensemble of 5 seeds (final)", 0.3986)]
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    cols = ["#9AA0A8" if "reference" in n else (ORANGE if "final" in n else "#7A52A3") for n, _ in items]
    ax.barh([n for n, _ in items], [v for _, v in items], color=cols)
    for i, (_, v) in enumerate(items): ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_xlim(0.28, 0.42); ax.set_xlabel("validation PR-AUC"); ax.set_title("SVM: every version, scored on validation")
    save(fig, "fig4_svm_ladder.png")

# ---------------------------------------------------------------- results helpers
NAMES = {"baseline-always-funded": "Always funded", "baseline-country-sector": "Country x sector",
         "logreg-hoang": "Logistic regression", "svm-bhuvin": "Linear/RBF SVM",
         "randomforest-Shribhakti": "Random forest", "gbdt-guosheng": "GBDT",
         "knn-krishna": "KNN", "kmeans-niha": "K-means"}
def load_results():
    r = {}
    for p in (ROOT / "results").glob("*.json"):
        j = json.loads(p.read_text()); r[NAMES[j["name"]]] = j
    return r

# ---------------------------------------------------------------- Fig 5: val vs test
def fig5():
    r = load_results(); order = sorted(r, key=lambda k: -r[k]["val"]["pr_auc"])
    fig, ax = plt.subplots(figsize=(8.4, 3.2)); x = range(len(order)); wd = 0.38
    ax.bar([i - wd / 2 for i in x], [r[k]["val"]["pr_auc"] for k in order], wd, color="#C9D3E0", label="validation (Jan-Jun 2016)")
    ax.bar([i + wd / 2 for i in x], [r[k]["test"]["pr_auc"] for k in order], wd, color=[COL[k] for k in order], label="test (Jul 2016 - May 2017)")
    for i, k in enumerate(order):
        ax.text(i - wd / 2, r[k]["val"]["pr_auc"] + 0.008, f"{r[k]['val']['pr_auc']:.3f}", ha="center", fontsize=7)
        ax.text(i + wd / 2, r[k]["test"]["pr_auc"] + 0.008, f"{r[k]['test']['pr_auc']:.3f}", ha="center", fontsize=7, fontweight="bold")
    ax.axhline(0.0554, ls="--", c=GREY, lw=1, label="test stall rate 0.055 (random guessing)")
    ax.set_xticks(list(x)); ax.set_xticklabels([k.replace(" ", "\n", 1) if len(k) > 12 else k for k in order], fontsize=7.5)
    ax.set_ylabel("PR-AUC"); ax.set_ylim(0, 0.47); ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.set_title("PR-AUC of every model, validation vs test"); save(fig, "fig5_model_comparison.png")

# ---------------------------------------------------------------- Fig 6: top-k + operating point
def fig6():
    r = load_results(); order = sorted(r, key=lambda k: -r[k]["test"]["top20_precision"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.2))
    a.barh(order[::-1], [r[k]["test"]["top20_precision"] for k in order][::-1], color=[COL[k] for k in order][::-1])
    for i, k in enumerate(order[::-1]): a.text(r[k]["test"]["top20_precision"] + 0.006, i, f"{r[k]['test']['top20_precision']:.3f}", va="center", fontsize=7.5)
    a.axvline(0.0554, ls="--", c=GREY, lw=1); a.set_xlim(0, 0.48); a.set_xlabel("precision among the 20 riskiest loans each day")
    a.set_title("(a) Daily top-20 precision, test"); a.tick_params(axis="y", labelsize=7.5)
    for k in order:
        if k == "Always funded": continue
        t = r[k]["test"]; b.scatter(t["recall"], t["precision"], s=70, color=COL[k], zorder=3)
        off = {"GBDT": (8, 10), "Linear/RBF SVM": (10, -2), "Logistic regression": (8, -14),
               "Random forest": (-6, 8), "Country x sector": (6, 4), "KNN": (-8, -12), "K-means": (6, 4)}[k]
        b.annotate(k, (t["recall"], t["precision"]), xytext=off, textcoords="offset points", fontsize=7,
                   ha="right" if k in ("Random forest", "KNN") else "left")
    b.set_xlim(0.25, 0.8); b.set_ylim(0.1, 0.36); b.set_xlabel("recall"); b.set_ylabel("precision")
    b.set_title("(b) Precision vs recall at the validation threshold, test"); fig.tight_layout(); save(fig, "fig6_topk_operating.png")

# ---------------------------------------------------------------- Fig 7: monthly
def fig7():   # logreg-hoang.ipynb cell 11, randomforest_Shribhakti.ipynb cell 14
    m = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"]
    lr = [.5058, .3051, .4276, .4593, .3891, .3660, .3357, .1523, .2586, .1251, .1933]
    rf = [.4858, .2806, .4081, .4213, .4054, .3272, .3203, .1874, .2466, .1119, .1872]
    sr = [.1019, .0545, .0717, .0953, .0813, .0585, .0585, .0153, .0306, .0097, .0437]
    fig, a = plt.subplots(figsize=(7.4, 3.0)); a.bar(range(11), sr, color="#E3E6EB", label="stall rate (left axis)")
    a.set_ylabel("stall rate"); a.set_ylim(0, 0.6); a.set_xticks(range(11)); a.set_xticklabels(m)
    a2 = a.twinx(); a2.spines["right"].set_visible(True)
    a2.plot(range(11), lr, marker="o", color=COL["Logistic regression"], label="logistic regression PR-AUC")
    a2.plot(range(11), rf, marker="s", color=COL["Random forest"], label="random forest PR-AUC")
    a2.set_ylabel("PR-AUC in that month"); a2.set_ylim(0, 0.6)
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper right")
    a.set_title("Test period by month (Jul 2016 - May 2017): quality follows the stall rate"); save(fig, "fig7_monthly.png")

# ---------------------------------------------------------------- Fig 8: logreg weights
def fig8():   # logreg-hoang.ipynb cell 13
    pos = [("country=Pakistan", 3.91), ("partner_id=357", 3.79), ("partner_id=269", 3.17), ("partner_id=219", 3.10),
           ("sector=Personal Use", 2.95), ("country=Kenya", 2.68), ("partner_id=118", 2.60), ("partner_id=125", 2.59),
           ("partner_id=139", 2.39), ("partner_id=74", 2.37)]
    neg = [("activity=Renewable Energy Products", -4.07), ("partner_id=137", -3.75), ("partner_id=119", -3.52),
           ("partner_id=394", -3.39), ("sector=Manufacturing", -3.14), ("partner_id=277", -2.91), ("country=Haiti", -2.81),
           ("country=other", -2.65), ("partner_id=329", -2.56), ("country=DR Congo", -2.56)]
    rows = pos + neg[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh([n for n, _ in rows], [v for _, v in rows], color=["#C0392B" if v > 0 else "#2C6FB7" for _, v in rows])
    ax.axvline(0, c="#333", lw=0.8); ax.set_xlabel("weight in the final logistic regression (positive = more likely to stall)")
    ax.tick_params(axis="y", labelsize=7); ax.invert_yaxis(); ax.set_title("Largest logistic-regression weights"); save(fig, "fig8_logreg_weights.png")

# ---------------------------------------------------------------- Fig 9: RF + GBDT importance
def fig9():   # randomforest_Shribhakti.ipynb cell 16; gbdt-guosheng.ipynb cell 9
    rf = [("log_loan_amount", .246), ("term_in_months", .221), ("female_share", .080), ("repayment=irregular", .039), ("mpi", .029),
          ("posted_month=2", .026), ("sector=Education", .024), ("posted_month=3", .023), ("sector=Retail", .017), ("country=El Salvador", .016)]
    gb = [("term_in_months", .2627), ("log_loan_amount", .2466), ("partner_id", .1914), ("activity", .0926), ("posted_month", .0752),
          ("country", .0541), ("female_share", .0517), ("sector", .0179), ("n_borrowers_missing", .0057), ("female_share_missing", .0012)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.3))
    a.barh([n for n, _ in rf][::-1], [v for _, v in rf][::-1], color=COL["Random forest"]); a.set_title("(a) Random forest: share of impurity reduction")
    b.barh([n for n, _ in gb][::-1], [v for _, v in gb][::-1], color=COL["GBDT"]); b.set_title("(b) GBDT: share of split gain, by input field")
    for x in (a, b): x.tick_params(labelsize=7.5)
    fig.tight_layout(); save(fig, "fig9_importances.png")

if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9): f()
