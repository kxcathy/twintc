#!/usr/bin/env python3
"""Figure for the build-placement prediction (P4): per graph, best uncontracted time over best
contracted time, from pageable input (host build), from pinned input with the host build only,
and from pinned input with the device build (C-Dev). Data: P15 (one session, 7 processes),
the ten compressible evaluation matrices and the 72 of set A, by edge count.

Run: uv run --with matplotlib python3 placement_plot.py   (writes fig-placement.pdf)
"""
import csv, glob
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
p15 = sorted(glob.glob(str(here.parent.parent / "h100/results/p15-*/analysis/per_graph.csv")))[-1]
rows = [r for r in csv.DictReader(open(p15)) if r["set"] in ("cohort", "A")]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5})
series = [("pinned: best uncontracted / best host-built", "pinned, host build only", "#8c8c8c", "x", 14),
          ("pageable: best uncontracted / best contracted", "pageable, host build", "#4c72b0", "o", 10),
          ("pinned: best uncontracted / best contracted", "pinned, host or device build", "#c44e52", "^", 12)]
fig, ax = plt.subplots(figsize=(3.4, 2.45))
for key, label, color, marker, size in series:
    x = [int(r["m"]) / 1e6 for r in rows]; y = [float(r[key]) for r in rows]
    wins = sum(v > 1 for v in y)
    ax.scatter(x, y, s=size, marker=marker, color=color, linewidths=0.6 if marker == "x" else 0,
               alpha=0.85, label=f"{label} ({wins}/{len(y)} win)")
ax.axhline(1.0, color="black", linewidth=0.6)
ax.axvline(4.0, color="black", linewidth=0.4, linestyle=":")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("edges (millions)")
ax.set_ylabel("best uncontracted /\nbest contracted")
ax.set_yticks([0.3, 0.5, 1, 2, 3]); ax.set_yticklabels(["0.3", "0.5", "1", "2", "3"])
ax.set_xticks([1, 2, 4, 10, 40]); ax.set_xticklabels(["1", "2", "4", "10", "40"])
from matplotlib.ticker import NullFormatter
ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
ax.legend(fontsize=6.4, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=1,
          handletextpad=0.3, borderaxespad=0.0)
fig.tight_layout(pad=0.3)
fig.savefig(here / "fig-placement.pdf")
print("wrote fig-placement.pdf from", p15)
