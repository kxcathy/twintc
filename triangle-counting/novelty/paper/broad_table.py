#!/usr/bin/env python3
"""Table of the broad set (h100/broad): every census matrix with m >= 1e6 and e_q/m <= 0.8 (A)
plus a held-out gate set (B), on the desktop session and the H100 session (P10).

Reads h100/broad/analysis/summary.csv (desktop) and, if present, the analysis of the P10
session under h100/results/p10-*/analysis/summary.csv (H100). Writes tab-broad.tex.
Usage (from this directory): python3 broad_table.py
"""
import csv, glob
from pathlib import Path

here = Path(__file__).resolve().parent
h100 = here.parent.parent / "h100"
paths = {"Desktop": h100 / "broad/analysis/summary.csv"}
p10 = sorted(glob.glob(str(h100 / "results/p10-*/analysis/summary.csv")))
if p10:
    paths["H100"] = Path(p10[-1])
data = {k: {(r["set"], r["comparison"]): r for r in csv.DictReader(open(p))} for k, p in paths.items()}
# Per-vertex sessions (local.cpp): desktop h100/broad/local-analysis, H100 results/p11-*/analysis.
lpaths = {"Desktop": h100 / "broad/local-analysis/summary.csv"}
p11 = sorted(glob.glob(str(h100 / "results/p11-*/analysis/summary.csv")))
if p11:
    lpaths["H100"] = Path(p11[-1])
for k, p in lpaths.items():
    if p.exists():
        data.setdefault(k, {}).update({(r["set"], r["comparison"]): r for r in csv.DictReader(open(p))})

def cell(plat, s, comp, ci=True):
    r = data.get(plat, {}).get((s, comp))
    if r is None:
        return "--"
    if not r["ci_lo"]:
        return r["geomean"]
    v = f"{float(r['geomean']):.2f}"
    return f"{v} [{float(r['ci_lo']):.2f}, {float(r['ci_hi']):.2f}]" if ci else v

rows = [
    ("Contraction wins, A (72)", "A (all)", "contraction beats best uncontracted (medians)", False),
    (r"\quad $m\ge4$M (32)", "A, m >= 4e6", "contraction beats best uncontracted (medians)", False),
    (r"\quad $m<4$M (40)", "A, m < 4e6", "contraction beats best uncontracted (medians)", False),
    ("Best uncontr./best contr., A", "A (all)", "best uncontracted / best contracted", True),
    (r"\quad $m\ge4$M", "A, m >= 4e6", "best uncontracted / best contracted", True),
    (r"\quad $m<4$M", "A, m < 4e6", "best uncontracted / best contracted", True),
    ("Best public/oracle, A", "A (all)", "best public / oracle", False),
    ("Raw-P beats contraction, A", "A (all)", "raw_gpu_pinned beats best contracted", False),
    ("Gate right in hindsight, A+B (91)", "A+B", "gate decision matches hindsight", False),
    ("Rule/oracle, A", "A (all)", "Rule / oracle", False),
    ("Rule/oracle, B (19)", "B (all)", "Rule / oracle", False),
    ("Per-vertex: scalar/quotient, A", "A (all)", "best scalar / quotient (per-vertex)", True),
    (r"\quad $m\ge4$M", "A, m >= 4e6", "best scalar / quotient (per-vertex)", True),
]
# H100 only (12/03: the desktop platform was removed from the paper; its data stay in h100/broad).
body = "\n".join(f"{label} & {cell('H100', s, c, ci)} \\\\" for label, s, c, ci in rows)
(here / "tab-broad.tex").write_text(r"""\begin{table}[t]
\caption{Broad set (\S\ref{sec:broad}), fixed before timing. A: every census matrix with $m\ge1$M
and $e_q/m\le0.8$; B: held-out gate set. Uncontracted: Reuse and Raw. Ratios: geometric mean [95\% CI].}
\label{tab:broad}
\footnotesize\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}ll@{}}
\toprule
 & H100 node, 12 cores \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print(body)
