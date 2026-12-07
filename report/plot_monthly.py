"""Draw the slide 18 chart from results/monthly-test-pr-auc.csv (run report/monthly_scores.py first).
Writes results/monthly-test-pr-auc.png (1840 x 1080, transparent, slide colours)."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("results/monthly-test-pr-auc.csv")
labels = pd.PeriodIndex(d.month, freq="M").strftime("%b")
MODELS = {"Boosted trees": "#2f7d5b", "SVM ensemble": "#c8861e", "Logistic regression": "#14213d",
          "Random forest": "#7c8db5", "k-NN": "#a0527d", "k-means": "#5ba8a0"}
INK, GRID = "#4a5568", "#e2ded3"

plt.rcParams.update({"font.family": ["Inter", "Helvetica", "Arial"], "font.size": 15})
fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=200)
x = range(len(d))
ax.bar(x, d.stall_rate, width=0.75, color="#e8dcc4", label="stall rate", zorder=1)
for name, colour in MODELS.items():
    ax.plot(x, d[name], color=colour, lw=3, label=name, zorder=3)

def span(i):
    v = d.loc[i, list(MODELS)]
    return f"{labels[i]}: {v.min():.2f}–{v.max():.2f}"
top = d.loc[0, list(MODELS)].max()
ax.annotate(span(0), (0, top), xytext=(10, 6), textcoords="offset points", fontweight="bold", color="#14213d")
low = int(d.stall_rate.idxmin())
ax.text(len(d) - 0.5, 0.055, span(low), ha="right", va="bottom", fontweight="bold", color="#14213d")

ax.set_xticks(list(x), labels, color=INK)
ax.set_ylim(0, 0.6); ax.set_yticks([0.2, 0.4, 0.6]); ax.tick_params(colors=INK, length=0)
ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
h, l = ax.get_legend_handles_labels()
order = [0, 3, 6, 1, 4, 2, 5]          # legend fills column by column; this reads row by row, stall rate last
ax.legend([h[i] for i in order], [l[i] for i in order], ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08),
          frameon=False, labelcolor=INK, handlelength=1.2, columnspacing=1.5)
fig.subplots_adjust(left=0.06, right=0.98, top=0.97, bottom=0.25)
fig.savefig("results/monthly-test-pr-auc.png", transparent=True)
print("wrote results/monthly-test-pr-auc.png")
