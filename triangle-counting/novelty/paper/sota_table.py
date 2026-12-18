#!/usr/bin/env python3
"""Comparison with each state-of-the-art counter on the H100 node (writes tab-sota.tex, sota.csv).

For each public system (GAP: stock; TriBIT: faster of its two modes; BTC-TC: fastest of its three
configurations, chosen per graph on whole-session medians) and each graph, the per-process ratio
system / ours, where 'ours' is the per-graph best of our fixed routes (Reuse, C-CPU, C-GPU, Raw;
the oracle of the paper) or the parameter-free Rule (no hindsight). Geometric mean over graphs and
processes, 95% percentile bootstrap over processes. Sessions: P9 (cohort, ten compressible graphs)
and P10 (broad set A, 72 graphs). Also draws fig-pergraph.pdf (every set-A graph) and fig-overview.pdf
(first-page summary); the figures need matplotlib (uv run --with matplotlib).
"""
import csv, math, random, statistics as st
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
h100 = here.parent.parent / "h100"
random.seed(20261203)
SESS = {"cohort": (h100 / "results/p9-20261202T165816Z/main",
                   ["msdoor", "af_shell1", "ldoor", "audikw_1", "Geo_1438", "Serena",
                    "Hook_1498", "inline_1", "Fault_639", "Emilia_923"]),
        "broad": (h100 / "results/p10-AB-20261203T093318Z/main",
                  [l.strip().split("/")[1] for l in open(h100 / "broad/matrices-A.txt") if l.strip() and not l.startswith("#")])}
OURS = ["native", "raw_gpu", "fast_quotient_cpu", "fast_quotient_gpu"]
SYSTEMS = {"GAP": ["GAP"], "TriBIT": ["TriBIT", "TriBIT_sorted"], "BTC-TC": ["BTC_lower", "BTC_off", "BTC_auto"]}

def load(d):
    raw = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(d / "ours.csv")):
        raw[(r["graph"], r["arm"])][int(r["block"])].append(float(r["ms"]))
    for r in csv.DictReader(open(d / "gap.csv")):
        raw[(r["graph"], "GAP")][int(r["block"])].append(float(r["ms"]))
    for r in csv.DictReader(open(d / "tribit.csv")):
        raw[(r["graph"], "TriBIT" if r["mode"] == "tribit" else "TriBIT_sorted")][int(r["block"])].append(float(r["ms"]))
    for r in csv.DictReader(open(d / "btc.csv")):
        raw[(r["graph"], {"lower": "BTC_lower", "off": "BTC_off", "auto": "BTC_auto"}[r["mode"]])][int(r["block"])].append(float(r["ms"]))
    return {k: {b: st.median(v) for b, v in bl.items()} for k, bl in raw.items()}

gm = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
def boot(pb):
    bl = sorted(pb)
    est = gm([x for b in bl for x in pb[b]])
    reps = sorted(gm([x for b in (random.choice(bl) for _ in bl) for x in pb[b]]) for _ in range(10000))
    return est, reps[250], reps[9749]

res, rows = {}, []
for sname, (d, graphs) in SESS.items():
    pm = load(d)
    med = lambda g, a: st.median(pm[(g, a)].values())
    for sys_name, arms in list(SYSTEMS.items()) + [("best public", sum(SYSTEMS.values(), []))]:
        for ref in ("oracle", "simple_policy"):
            pb, wins = defaultdict(list), 0
            for g in graphs:
                s = min((a for a in arms if (g, a) in pm), key=lambda a: med(g, a))
                o = min(OURS, key=lambda a: med(g, a)) if ref == "oracle" else "simple_policy"
                rs = {b: pm[(g, s)][b] / pm[(g, o)][b] for b in set(pm[(g, s)]) & set(pm[(g, o)])}
                for b, x in rs.items():
                    pb[b].append(x)
                wins += gm(rs.values()) > 1
            e, lo, hi = boot(pb)
            res[(sname, sys_name, ref)] = (e, lo, hi, wins, len(graphs))
            rows.append({"session": sname, "system": sys_name, "ours": ref, "geomean": f"{e:.2f}",
                         "ci_lo": f"{lo:.2f}", "ci_hi": f"{hi:.2f}", "ours_faster_on": f"{wins}/{len(graphs)}"})
with open(here / "sota.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

def cell(s, sysn, ref="oracle"):
    e, lo, hi, wins, n = res[(s, sysn, ref)]
    return f"{e:.2f}$\\times$ ({wins}/{n})"
lines = []
meta = {"GAP": ("GAP~\\cite{sysgap}", "CPU", "degree orientation, merge"),
        "TriBIT": ("TriBIT~\\cite{tribit26}", "GPU", "bit-packed tiles, tensor cores"),
        "BTC-TC": ("BTC-TC~\\cite{btctc26}", "GPU", "binary tensor cores, reordering")}
for k, (name, dev, idea) in meta.items():
    lines.append(f"{name} & {dev} & {idea} & {cell('cohort', k, 'simple_policy')} & {cell('broad', k, 'simple_policy')} \\\\")
# GBBS and GKTc: separate session P13, each against our fixed routes timed in the same processes.
import glob
p13 = sorted(glob.glob(str(h100 / "results/p13-*/analysis/summary.csv")))
if p13:
    s13 = {(r["session"], r["system"]): r for r in csv.DictReader(open(p13[-1]))}
    def c13(sess, sysn):
        r = s13[(sess, sysn)]
        return f"{float(r['geomean']):.2f}$\\times$ ({r['ours_faster_on']})"
    for k, (name, idea) in {"GBBS": ("GBBS~\\cite{shun}$^\\ast$", "degree orientation, merge"),
                            "GKTc": ("GKTc~\\cite{gktc}$^\\ast$", "hash map, degree ordering")}.items():
        lines.append(f"{name} & CPU & {idea} & {c13('cohort', k)} & {c13('broad', k)} \\\\")
lines.append("\\midrule")
lines.append(f"Fastest of GAP, TriBIT, BTC-TC & & & {cell('cohort', 'best public', 'simple_policy')} & {cell('broad', 'best public', 'simple_policy')} \\\\")
lines.append(f"\\quad vs.\\ TwinTC in hindsight & & & {cell('cohort', 'best public')} & {cell('broad', 'best public')} \\\\")
(here / "tab-sota.tex").write_text(r"""\begin{table*}[t]
\caption{End-to-end time of each public counter (fastest configuration per graph) over TwinTC with the
hindsight-free Rule, as a geometric mean, with the number of graphs on which TwinTC is faster. Preprocessing and
transfers are charged to every counter. In hindsight: TwinTC's fastest fixed route per graph. $^\ast$Separate
session, against TwinTC in hindsight.}
\label{tab:sota}
\footnotesize
\begin{tabular}{@{}llllll@{}}
\toprule
System & Device & Main technique & Compressible (10) & Broad set A (72) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
print("\n".join(lines))

# ---- Figures: per-graph speedups on set A against the Rule, and the first-page summary ----------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib missing: tables written, figures skipped")
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
d, graphs = SESS["broad"]
pm = load(d)
med = lambda g, a: st.median(pm[(g, a)].values())
edges = {r["name"]: int(r["m"]) for r in csv.DictReader(open(h100 / "broad/inputs.csv"))}
graphs = sorted(graphs, key=lambda g: edges[g])
per = {}
for sys_name, arms in list(SYSTEMS.items()) + [("best public", sum(SYSTEMS.values(), []))]:
    per[sys_name] = []
    for g in graphs:
        s_ = min((a for a in arms if (g, a) in pm), key=lambda a: med(g, a))
        rs = [pm[(g, s_)][b] / pm[(g, "simple_policy")][b] for b in set(pm[(g, s_)]) & set(pm[(g, "simple_policy")])]
        per[sys_name].append(gm(rs))
with open(here / "sota_pergraph.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["graph", "m"] + list(per))
    for i, g in enumerate(graphs):
        w.writerow([g, edges[g]] + [f"{per[k][i]:.3f}" for k in per])
STY = {"GAP": ("#4c72b0", "o"), "TriBIT": ("#55a868", "^"), "BTC-TC": ("#dd8452", "s")}
fig, ax = plt.subplots(figsize=(3.33, 1.6))
x = range(1, len(graphs) + 1)
for k, (c, mk) in STY.items():
    ax.plot(x, per[k], ls="none", marker=mk, ms=2.6, mew=0, color=c, label=k)
ax.axhline(1.0, color="#555555", lw=0.6)
ax.set_yscale("log")
ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
ax.set_ylim(0.9, max(max(v) for v in per.values()) * 1.3)
ax.set_xlim(0, len(graphs) + 1)
ax.set_xlabel(f"set A matrices by edge count ({edges[graphs[0]]/1e6:.1f}M to {edges[graphs[-1]]/1e6:.1f}M)")
ax.set_ylabel("public / TwinTC")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.0, markerscale=1.5)
fig.tight_layout(pad=0.2)
fig.savefig(here / "fig-pergraph.pdf")

lab = {"GAP": "GAP (CPU)", "BTC-TC": "BTC-TC (GPU)", "TriBIT": "TriBIT (GPU)", "best public": "fastest per matrix"}
order = sorted(lab, key=lambda k: res[("broad", k, "simple_policy")][0])
fig, ax = plt.subplots(figsize=(3.33, 1.1))
for i, k in enumerate(order):
    e = res[("broad", k, "simple_policy")][0]
    lo, hi = min(per[k]), max(per[k])
    ax.barh(i, e, height=0.6, color=STY.get(k, ("#8c8c8c",))[0])
    ax.errorbar(e, i, xerr=[[e - lo], [hi - e]], color="#222222", lw=0.6, capsize=2, capthick=0.6)
    ax.text(hi * 1.08, i, f"{e:.1f}$\\times$", va="center")
ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[k] for k in order])
ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20, 50]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
ax.set_xlim(1, max(max(per[k]) for k in order) * 2.2)
ax.set_xlabel("end-to-end speedup of TwinTC")

ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.2)
fig.savefig(here / "fig-overview.pdf")
print("min per-graph:", {k: round(min(v), 2) for k, v in per.items()}, "max:", {k: round(max(v), 1) for k, v in per.items()})
