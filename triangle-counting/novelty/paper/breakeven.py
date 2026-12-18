#!/usr/bin/env python3
"""When does contraction pay? One row per measured condition, from committed session data.

For every compressible graph in a condition, compare the faster contracted route (new builder,
CPU or GPU finish) with the fastest uncontracted route timed in the same session; routes are
chosen by their median over processes of the per-process median. Where one process timed every
route (warm sessions), the per-graph ratio is the geometric mean of per-process ratios, as in the
main tables. In the cold session each process timed a single call, so there the ratio is one of
medians.

Usage (from this directory): python3 breakeven.py
The size rows bin set A of the broad session (P10) by edges, from its per-graph analysis.
Writes breakeven.csv (per graph) and tab-breakeven.tex (baseline, one changed condition per row).
"""
import csv, math, statistics as st
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
res = here.parent.parent / "h100"
compressible = ["msdoor", "af_shell1", "ldoor", "audikw_1", "Geo_1438", "Serena",
                "Hook_1498", "inline_1", "Fault_639", "Emilia_923"]
contracted = ["fast_quotient_cpu", "fast_quotient_gpu"]

def medians(path, threads=None):
    blocks = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        if threads is not None and int(r["threads"]) != threads:
            continue
        blocks[(r["graph"], r["arm"])][r["block"]].append(float(r["ms"]))
    per = {k: {blk: st.median(v) for blk, v in b.items()} for k, b in blocks.items()}
    return {k: st.median(p.values()) for k, p in per.items()}, per

p9 = res / "results/p9-20261202T165816Z/main/ours.csv"
p6 = res / "results/p6-20261202T145408Z/raw.csv"
p15 = res / "results/p15-20261203T152554Z/main/raw.csv"
conditions = [
    # label, platform, cores, process, input memory, data, uncontracted routes
    ("H100", "12", "warm", "pageable", medians(p9), ["native", "raw_gpu", "oriented_gpu"]),
    ("H100", "12", "warm", "pinned", medians(p9), ["native", "raw_gpu", "oriented_gpu", "raw_gpu_pinned"]),
    ("H100", "12", "cold", "pageable", medians(res / "results/p8-20261202T161408Z/cold.csv"), ["native", "raw_gpu"]),
    ("H100", "1", "warm", "pageable", medians(p6, 1), ["native"]),
    ("H100", "48", "warm", "pageable", medians(p6, 48), ["native"]),
    # P15: device-side contraction (C-Dev) from pre-pinned input, in its own session.
    ("H100", "12", "warm", "pinned+dev", medians(p15), ["native", "raw_gpu_pinned"]),
]
contracted_in = {"pinned+dev": contracted + ["gpu_build_pinned"]}

# Row labels: the baseline first, then one changed condition per row.
labels = {("12", "warm", "pageable"): "Baseline (10 graphs)",
          ("1", "warm", "pageable"): r"Cores $\to$ 1$^\dagger$",
          ("48", "warm", "pageable"): r"Cores $\to$ 48$^\dagger$",
          ("12", "cold", "pageable"): r"Process $\to$ fresh",
          ("12", "warm", "pinned"): r"Input $\to$ pinned",
          ("12", "warm", "pinned+dev"): r"Pinned, with C-Dev$^\ddagger$"}
order = [("12", "warm", "pageable"), ("1", "warm", "pageable"), ("48", "warm", "pageable"),
         ("12", "cold", "pageable"), ("12", "warm", "pinned"), ("12", "warm", "pinned+dev")]

def row(label, ratios, finishes, pays=None):
    gm = math.exp(st.mean(math.log(x) for x in ratios))
    wins = sum(x > 1 for x in ratios) if pays is None else sum(pays)
    fin = ", ".join(f"{k} {v}" for k, v in sorted(finishes.items())) or "--"
    return (f"{label} & {wins}/{len(ratios)} & {gm:.2f} & {min(ratios):.2f}--{max(ratios):.2f} & {fin} \\\\")

per_graph, cond_rows = [], {}
for plat, cores, proc, mem, (med, per), uncon in conditions:
    ratios, finishes = [], defaultdict(int)
    con = contracted_in.get(mem, contracted)
    for g in compressible:
        if not all((g, a) in med for a in con) or (g, "native") not in med:
            continue
        c = min(con, key=lambda a: med[(g, a)])
        u = min((a for a in uncon if (g, a) in med), key=lambda a: med[(g, a)])
        if proc == "cold":
            ratio = med[(g, u)] / med[(g, c)]
        else:
            ratio = math.exp(st.mean(math.log(per[(g, u)][b] / per[(g, c)][b]) for b in per[(g, c)]))
        ratios.append(ratio)
        if ratio > 1:
            finishes["CPU" if c == "fast_quotient_cpu" else "GPU"] += 1
        per_graph.append({"platform": plat, "cores": cores, "process": proc, "input": mem, "graph": g,
                          "best_contracted": c, "contracted_ms": f"{med[(g, c)]:.3f}",
                          "best_uncontracted": u, "uncontracted_ms": f"{med[(g, u)]:.3f}",
                          "uncontracted/contracted": f"{ratio:.3f}"})
    cond_rows[(cores, proc, mem)] = row(labels[(cores, proc, mem)], ratios, finishes)
rows = [cond_rows[k] for k in order]

# Graph size: set A of the broad session (P10), baseline conditions, binned by edges.
# Uncontracted there means the faster of Reuse and Raw; ratios are P10's per-graph
# geometric means of per-process ratios (h100/broad analysis). Wins use P10's own criterion,
# median contracted time below median uncontracted time ("contraction_pays"), so the rows add
# up to the 67/72 of Table tab:broad; by the per-process ratio, bcsstk39 (0.97, 4/7) would lose.
p10 = res / "results/p10-AB-20261203T093318Z/analysis/per_graph.csv"
set_a = [r for r in csv.DictReader(open(p10)) if r["set"] == "A"]
size_rows = []
for lo, hi, label in [(0, 2e6, r"$m<2$M"), (2e6, 4e6, r"$2\le m<4$M"), (4e6, math.inf, r"$m\ge4$M")]:
    ratios, finishes, pays = [], defaultdict(int), []
    for r in set_a:
        if not lo <= int(r["m"]) < hi:
            continue
        ratio = float(r["uncontracted/contracted"]); ratios.append(ratio)
        pays.append(r["contraction_pays"] == "1")
        if pays[-1]:
            finishes["GPU" if r["best_contracted"].endswith("gpu") else "CPU"] += 1
        con = {"fast_quotient_cpu": r["fq_cpu_ms"], "fast_quotient_gpu": r["fq_gpu_ms"]}
        unc = {"native": r["native_ms"], "raw_gpu": r["raw_gpu_ms"]}
        per_graph.append({"platform": "H100", "cores": "12", "process": "warm", "input": "pageable",
                          "graph": r["graph"], "best_contracted": r["best_contracted"],
                          "contracted_ms": con[r["best_contracted"]],
                          "best_uncontracted": r["best_uncontracted"],
                          "uncontracted_ms": unc[r["best_uncontracted"]],
                          "uncontracted/contracted": r["uncontracted/contracted"]})
    size_rows.append(row(r"\quad " + label, ratios, finishes, pays))

with open(here / "breakeven.csv", "w", newline="") as f:
    w = csv.DictWriter(f, per_graph[0].keys()); w.writeheader(); w.writerows(per_graph)
(here / "tab-breakeven.tex").write_text(r"""\begin{table}[t]
\caption{When contraction pays. Each row changes one condition from the baseline (12 cores, a process that has used the GPU, pageable input). Ratio: fastest uncontracted over fastest contracted time, geometric mean over graphs (fresh process: ratio of medians); range: per graph; finish: the winning contracted route. $^\dagger$Scaling session (three graphs), against Reuse. $^\ddagger$Device-build session; uncontracted: Reuse and Raw-P. Size rows: set A; wins by median time, as in Table~\ref{tab:broad}.}
\label{tab:breakeven}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrll@{}}
\toprule
Condition & Wins & Ratio & Range & Finish \\
\midrule
""" + rows[0] + r"""
\midrule
\multicolumn{5}{@{}l}{\emph{Change one condition (10 compressible evaluation matrices):}}\\
""" + "\n".join(r"\quad " + x for x in rows[1:]) + r"""
\midrule
\multicolumn{5}{@{}l}{\emph{Change graph size (set A, 72 graphs):}}\\
""" + "\n".join(size_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print("\n".join(rows + size_rows))
