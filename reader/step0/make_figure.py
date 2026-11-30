"""Figure for docs/writeup/workshop/paper.tex from results_step0b/{step0b_results,duration_probe}.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
R = json.load(open(HERE / "results_step0b/step0b_results.json"))["views"]["all"]
P = json.load(open(HERE / "results_step0b/duration_probe.json"))["non-final words"]["models"]
P.setdefault("ens4", P.get("mean"))                      # duration_probe.py now names the four-model mean "mean"
MODELS = [("inc", "3 s\nsubj. 0\n(inc)"), ("b0", "3 s\nbroad 0\n(b0)"), ("b1", "3 s\nbroad 1\n(b1)"), ("w1", "1 s\nbroad\n(w1)"), ("ens4", "Ensemble\nmean\nof four")]
CONDS = [("B", "Real (real MEG)", "#2a78d6", "o"), ("B_shift", "Shift (+30 s)", "#eb6834", "s"),
         ("B_shift_even", "Shift-even (+30 s)", "#1baf7a", "^"), ("B_zero", "Zero", "#eda100", "D")]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharex=True)
for ax, get, ylabel, title in [
        (axes[0], lambda m, c: (R[m][c]["bacc10"], R[m][c]["ci95"]), "top-10 balanced accuracy", "(a) Word decoding"),
        (axes[1], lambda m, c: (P[m][c]["r"], P[m][c]["ci95"]), "Pearson r", "(b) Gap to next onset, read from the outputs")]:
    for j, (c, label, col, mk) in enumerate(CONDS):
        for i, (m, _) in enumerate(MODELS):
            v, (lo, hi) = get(m, c)
            x = i + (j - 1.5) * 0.17
            ax.plot([x, x], [lo, hi], color=col, lw=1.2, solid_capstyle="round", zorder=2)
            ax.plot(x, v, mk, color=col, ms=5, mec="#fcfcfb", mew=0.8, zorder=3, label=label if i == 0 else None)
    ax.set_xticks(range(len(MODELS)), [n for _, n in MODELS])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=8, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=0)
    ax.axvline(3.5, color=GRID, lw=0.8)
axes[0].axhline(0.2, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
axes[0].text(4.45, 0.205, "chance", ha="right", va="bottom", color=MUTED, fontsize=7)
axes[0].set_ylim(0.15, 0.8)
axes[1].set_ylim(-0.1, 1.0)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8, handletextpad=0.3, columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.92))
out = HERE.parents[1] / "docs/writeup/workshop"
out = out if out.exists() else HERE                      # standalone copy: write next to the script
fig.savefig(out / "fig_control.pdf")
fig.savefig(out / "fig_control.png", dpi=200)
