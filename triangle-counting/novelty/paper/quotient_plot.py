#!/usr/bin/env python3
"""Figure for the quotient law (P10, set A, 72 matrices, H100, pageable input): best uncontracted
and best contracted end-to-end time against the input edge count m (left) and the quotient arc
count e_q (right). R^2 of the log-log fit in each legend. Numbers: h100/broad/quotient_law.py.
Run: uv run --with matplotlib python3 quotient_plot.py   (writes fig-quotient.pdf)
"""
import csv, glob, math, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
here = Path(__file__).resolve().parent
p10 = sorted(glob.glob(str(here.parent.parent / "h100/results/p10-*/analysis/per_graph.csv")))[-1]
R = [r for r in csv.DictReader(open(p10)) if r["set"] == "A"]
f = lambda r, k: float(r[k])
T = {"uncontracted": lambda r: min(f(r, "native_ms"), f(r, "raw_gpu_ms")),
     "contracted": lambda r: min(f(r, "fq_cpu_ms"), f(r, "fq_gpu_ms"))}
S = {"edges $m$ (millions)": lambda r: f(r, "m") / 1e6,
     "quotient arcs $e_q$ (millions)": lambda r: f(r, "m") * f(r, "e_q/m") / 1e6}
def r2(x, y):
    x = [math.log(v) for v in x]; y = [math.log(v) for v in y]; mx, my = st.mean(x), st.mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy * sxy / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.linewidth": 0.5})
fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.75), sharey=True)
style = {"uncontracted": ("#8c8c8c", "x", 12), "contracted": ("#c44e52", "o", 8)}
for ax, (sl, s) in zip(axs, S.items()):
    for tl, t in T.items():
        x = [s(r) for r in R]; y = [t(r) for r in R]; c, mk, sz = style[tl]
        ax.scatter(x, y, s=sz, marker=mk, color=c, linewidths=0.6 if mk == "x" else 0, alpha=0.85,
                   label=f"{tl} ($R^2$={r2(x, y):.2f})")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(sl)
    ax.legend(fontsize=5.8, frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
axs[0].set_ylabel("best time (ms)")
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
axs[0].yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5])); axs[0].yaxis.set_major_formatter(FixedFormatter(["0.2", "0.5", "1", "2", "5"]))
axs[0].yaxis.set_minor_formatter(NullFormatter())
axs[0].xaxis.set_major_locator(FixedLocator([1, 2, 4, 8])); axs[0].xaxis.set_major_formatter(FixedFormatter(["1", "2", "4", "8"]))
axs[1].xaxis.set_major_locator(FixedLocator([0.05, 0.2, 1])); axs[1].xaxis.set_major_formatter(FixedFormatter(["0.05", "0.2", "1"]))
for a in axs: a.xaxis.set_minor_formatter(NullFormatter())
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(here / "fig-quotient.pdf")
print("wrote fig-quotient.pdf from", p10)
