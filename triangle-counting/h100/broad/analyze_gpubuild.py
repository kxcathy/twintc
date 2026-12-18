#!/usr/bin/env python3
"""P15: where to build the quotient. Device-side contraction (gpu_build) against the host build and
the uncontracted routes, for pageable and pre-pinned input.

Per process: median of 3 rounds; per graph: geometric mean of per-process ratios; route choices per
graph on whole-session medians. Conditions:
  pageable: uncontracted = {native, raw_gpu};             contracted = {fq_cpu, fq_gpu, gpu_build}
  pinned:   uncontracted = {native, raw_gpu_pinned};      contracted = {fq_cpu, fq_gpu, gpu_build_pinned}
  host-only contracted (the paper's earlier routes) = {fq_cpu, fq_gpu}
Sets: cohort (10 compressible), A (72), B (19), A by size.

Usage: analyze_gpubuild.py P15_DIR  (writes P15_DIR/analysis/{per_graph,summary}.csv)
"""
import csv, math, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1]); out = d / "analysis"; out.mkdir(exist_ok=True)
h = Path(__file__).resolve().parent.parent
random.seed(20261204)
names = lambda p: [l.strip().split("/")[1] for l in open(p) if l.strip() and not l.startswith("#")]
cohort, A, B = names(h / "baselines/cohort10.txt"), names(h / "broad/matrices-A.txt"), names(h / "broad/matrices-B.txt")
info = {r["name"]: r for r in csv.DictReader(open(h / "broad/inputs.csv"))}
for r in csv.DictReader(open(h / "inputs.csv")):
    info.setdefault(r["name"], r)
raw = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(d / "main/raw.csv" if (d / "main/raw.csv").exists() else d / "raw.csv")):
    raw[(r["graph"], r["arm"])][int(r["block"])].append(float(r["ms"]))
pm = {k: {b: st.median(v) for b, v in bl.items()} for k, bl in raw.items()}
med = lambda g, a: st.median(pm[(g, a)].values())
gm = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
pick = lambda g, arms: min(arms, key=lambda a: med(g, a))
UP, CP = ["native", "raw_gpu"], ["fast_quotient_cpu", "fast_quotient_gpu", "gpu_build"]
UQ, CQ = ["native", "raw_gpu_pinned"], ["fast_quotient_cpu", "fast_quotient_gpu", "gpu_build_pinned"]
HOST = ["fast_quotient_cpu", "fast_quotient_gpu"]
graphs = sorted({g for g, _ in pm})

def pb(g, num, den):
    return {b: pm[(g, num)][b] / pm[(g, den)][b] for b in set(pm[(g, num)]) & set(pm[(g, den)])}

COMPS = {
    "pageable: best uncontracted / best contracted": (UP, CP),
    "pageable: best uncontracted / best host-built": (UP, HOST),
    "pinned: best uncontracted / best contracted": (UQ, CQ),
    "pinned: best uncontracted / best host-built": (UQ, HOST),
    "pinned: raw_gpu_pinned / gpu_build_pinned": (["raw_gpu_pinned"], ["gpu_build_pinned"]),
    "host GPU route / device build (pinned)": (["fast_quotient_gpu"], ["gpu_build_pinned"]),
    "host GPU route / device build (pageable)": (["fast_quotient_gpu"], ["gpu_build"]),
}
rows = []
for g in graphs:
    if not all((g, a) in pm for a in UP + CP + ["raw_gpu_pinned", "gpu_build_pinned"]):
        continue
    r = {"graph": g, "set": "cohort" if g in cohort else "A" if g in A else "B" if g in B else "?",
         "m": info[g]["m"], "e_q/m": f"{int(info[g]['e_tile']) / int(info[g]['m']):.3f}"}
    for a in UP + CP + ["raw_gpu_pinned", "gpu_build_pinned"]:
        r[a + "_ms"] = f"{med(g, a):.3f}"
    for k, (U, C) in COMPS.items():
        r[k] = f"{gm(pb(g, pick(g, U), pick(g, C)).values()):.3f}"
    r["pinned best contracted"] = pick(g, CQ); r["pageable best contracted"] = pick(g, CP)
    rows.append(r)
with open(out / "per_graph.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

R = {r["graph"]: r for r in rows}
sets = {"cohort (10)": [g for g in cohort if g in R], "A (72)": [g for g in A if g in R],
        "A, m >= 4e6": [g for g in A if g in R and int(info[g]["m"]) >= 4_000_000],
        "A, m < 4e6": [g for g in A if g in R and int(info[g]["m"]) < 4_000_000],
        "B (19)": [g for g in B if g in R]}
summ = []
for sname, gs in sets.items():
    for k, (U, C) in COMPS.items():
        blk = defaultdict(list); wins = 0
        for g in gs:
            rs = pb(g, pick(g, U), pick(g, C))
            for b, x in rs.items():
                blk[b].append(x)
            wins += med(g, pick(g, U)) > med(g, pick(g, C))
        bl = sorted(blk)
        e = gm([x for b in bl for x in blk[b]])
        reps = sorted(gm([x for b in (random.choice(bl) for _ in bl) for x in blk[b]]) for _ in range(5000))
        summ.append({"set": sname, "graphs": len(gs), "comparison": k, "geomean": f"{e:.3f}",
                     "ci_lo": f"{reps[125]:.3f}", "ci_hi": f"{reps[4874]:.3f}", "contracted_wins": f"{wins}/{len(gs)}"})
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, summ[0].keys()); w.writeheader(); w.writerows(summ)
for s in summ:
    print(s["set"], "|", s["comparison"], "|", s["geomean"], f"[{s['ci_lo']}, {s['ci_hi']}]", s["contracted_wins"])
