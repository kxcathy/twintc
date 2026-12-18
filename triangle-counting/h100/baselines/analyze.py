#!/usr/bin/env python3
"""P13: GBBS and GKTc against our fixed routes, timed in the same processes.

Per process: median of each system's rounds (GKTc: one run). Ours: per graph the fastest of our
fixed routes on whole-session medians (native, raw_gpu, fast_quotient_cpu, fast_quotient_gpu).
Ratio system / ours per process; geometric mean over graphs and processes, 95% bootstrap over
processes. Sets: the ten compressible cohort matrices and the 72 of broad set A.

Usage: analyze.py P13_DIR   (writes P13_DIR/analysis/{per_graph,summary}.csv)
"""
import csv, math, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1]); out = d / "analysis"; out.mkdir(exist_ok=True)
h100 = Path(__file__).resolve().parent.parent
random.seed(20261203)
cohort = [l.strip().split("/")[1] for l in open(h100 / "baselines/cohort10.txt") if l.strip() and not l.startswith("#")]
A = [l.strip().split("/")[1] for l in open(h100 / "broad/matrices-A.txt") if l.strip() and not l.startswith("#")]
raw = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(d / "ours.csv")):
    raw[(r["graph"], r["arm"])][int(r["block"])].append(float(r["ms"]))
failed = set()
for r in csv.DictReader(open(d / "extra.csv")):
    if not r["triangles"] or float(r["ms"]) <= 0:   # crashed or produced no count (see failed.txt)
        failed.add((r["graph"], r["system"])); continue
    raw[(r["graph"], r["system"])][int(r["block"])].append(float(r["ms"]))
pm = {k: {b: st.median(v) for b, v in bl.items()} for k, bl in raw.items()}
med = lambda g, a: st.median(pm[(g, a)].values())
gm = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
OURS = ["native", "raw_gpu", "fast_quotient_cpu", "fast_quotient_gpu"]

def ratios(g, sysname):
    o = min(OURS, key=lambda a: med(g, a))
    return {b: pm[(g, sysname)][b] / pm[(g, o)][b] for b in set(pm[(g, sysname)]) & set(pm[(g, o)])}

rows, summ = [], []
for g in sorted({g for g, _ in pm}):
    if (g, "GBBS") not in pm and (g, "GKTc") not in pm:
        continue
    row = {"graph": g, "ours_best": min(OURS, key=lambda a: med(g, a)),
           "ours_ms": f"{min(med(g, a) for a in OURS):.3f}", "native_ms": f"{med(g, 'native'):.3f}"}
    for s in ("GBBS", "GKTc"):
        if (g, s) not in pm:
            row[f"{s}_ms"] = row[f"{s}/ours"] = row[f"{s}/native"] = "failed"; continue
        row[f"{s}_ms"] = f"{med(g, s):.3f}"
        row[f"{s}/ours"] = f"{gm(ratios(g, s).values()):.3f}"
        row[f"{s}/native"] = f"{med(g, s) / med(g, 'native'):.3f}"
    rows.append(row)
with open(out / "per_graph.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for sname, gs in (("cohort", cohort), ("broad", A)):
    for s in ("GBBS", "GKTc"):
        gs_s = [g for g in gs if (g, s) in pm]
        pb = defaultdict(list); wins = 0
        for g in gs_s:
            rs = ratios(g, s)
            for b, x in rs.items():
                pb[b].append(x)
            wins += gm(rs.values()) > 1
        bl = sorted(pb)
        e = gm([x for b in bl for x in pb[b]])
        reps = sorted(gm([x for b in (random.choice(bl) for _ in bl) for x in pb[b]]) for _ in range(10000))
        summ.append({"session": sname, "system": s, "graphs": len(gs_s), "failed": len([g for g in gs if (g, s) in failed]), "geomean": f"{e:.2f}",
                     "ci_lo": f"{reps[250]:.2f}", "ci_hi": f"{reps[9749]:.2f}", "ours_faster_on": f"{wins}/{len(gs_s)}"})
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, summ[0].keys()); w.writeheader(); w.writerows(summ)
for s in summ:
    print(s)
