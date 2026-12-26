"""Step 3. Table 2 and Figure 2 of the paper, from the files in results/."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
ORANGE, BLUE, GREY = "#C8500A", "#0B5FA5", "#5F5F5F"
BINS = [(30, 60, "30\u201359"), (60, 120, "60\u2013119"), (120, 240, "120\u2013239"), (240, 10 ** 9, "240+")]


def rmse(x):
    return float(np.sqrt((x ** 2).mean()))


def by_size(D):
    rows = []
    for lo, hi, label in BINS:
        q = D[(D.n >= lo) & (D.n < hi)]
        rows.append(dict(pairs=label, new=rmse(q.new - q.linked14), steady=rmse(q.steady - q.linked14), zero=rmse(q.linked14)))
    return pd.DataFrame(rows).set_index("pairs")


if __name__ == "__main__":
    S, R, T = (pd.read_csv(RESULTS / f) for f in ("simulated_outbreaks.csv", "real_outbreaks.csv", "summary.csv"))
    sim, kar = by_size(S), by_size(R[R.outbreak == "Karnataka"])
    table = pd.concat({"simulated": sim, "Karnataka": kar}, axis=1)
    table.columns = [" ".join(c) for c in table.columns]
    table.round(3).to_csv(RESULTS / "error_by_number_of_pairs.csv")
    print(table.round(3).to_string())

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 300})
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.2))
    for i, (col, colour, mark, title) in enumerate((("steady", ORANGE, "s", "Simulated outbreaks, steady version"), ("new", BLUE, "o", "Simulated outbreaks, new version"))):
        p = ax[0, i]
        p.plot([-.4, .4], [-.4, .4], color=GREY, lw=1, ls="--")
        p.scatter(S.linked14, S[col], s=7, color=colour, alpha=.35, lw=0, marker=mark)
        p.set(xlim=(-.4, .4), ylim=(-.4, .4), xlabel="Measured growth, last 14 days (per day)", ylabel="Reading (per day)", title=title)
        p.text(.04, .93, f"typical error {rmse(S[col] - S.linked14):.3f}", transform=p.transAxes, va="top", color=colour)
    p, y = ax[1, 0], np.arange(len(T))[::-1]
    p.hlines(y, T.rmse_new, T.rmse_steady, color="#C8C8C8", lw=2, zorder=1)
    p.scatter(T.rmse_steady, y, color=ORANGE, marker="s", s=34, label="Steady version", zorder=3)
    p.scatter(T.rmse_new, y, color=BLUE, marker="o", s=38, label="New version", zorder=4)
    p.scatter(T.rmse_zero, y, facecolor="none", edgecolor="black", marker="D", s=60, label="Guess no growth", zorder=5)
    p.set_yticks(y, ["Simulated", "India (new)", "Karnataka", "Hong Kong"])
    p.set(xlim=(0, .245), ylim=(-2.3, 3.5), xlabel="Typical error (per day)", title="All four tests")
    p.legend(loc="lower right")
    p, x = ax[1, 1], np.arange(4)
    p.plot(x, kar.steady, color=ORANGE, marker="s", ms=5)
    p.plot(x, kar.new, color=BLUE, marker="o", ms=5)
    p.plot(x, kar.zero, color="black", marker="D", mfc="white", ms=5, lw=1.1, ls=":")
    p.set_xticks(x, kar.index)
    p.set(ylim=(0, .125), xlabel="Pairs in the smaller view", ylabel="Typical error (per day)", title="Karnataka, by amount of tracing")
    p.text(.1, .103, "steady version", color=ORANGE)
    p.text(2.05, .043, "new version", color=BLUE, ha="right")
    p.text(-.1, .051, "guess no growth")
    for q, letter in zip(ax.flat, "abcd"):
        q.text(-.2, 1.03, letter, transform=q.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS / "figure_2.png")
