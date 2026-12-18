#!/usr/bin/env python3
"""Per-vertex count sessions (local.cpp): quotient vs the faster scalar version per graph.

Per process: median of 3 rounds per arm. Per graph: best scalar arm chosen on whole-session
medians; ratio = geometric mean over processes of scalar/quotient, 95% bootstrap over processes.
Cohort geomeans resample processes jointly across graphs.

Usage: analyze_local.py LOCAL_CSV BROAD_INPUTS_CSV MATRICES_A MATRICES_B COHORT_INPUTS_CSV OUT_DIR
"""
import csv, math, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path

local_csv, broad_csv, la, lb, cohort_csv, out = sys.argv[1:7]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
random.seed(20261203)
names = lambda p: [l.strip().split("/")[1] for l in open(p) if l.strip() and not l.startswith("#")]
A, B = names(la), names(lb)
info = {r["name"]: r for r in csv.DictReader(open(broad_csv))}
if Path(cohort_csv).exists():
    for r in csv.DictReader(open(cohort_csv)):
        info.setdefault(r["name"], r)
em = {g: int(r["e_tile"]) / int(r["m"]) for g, r in info.items()}
cohort6 = ["msdoor", "af_shell1", "ldoor", "audikw_1", "Geo_1438", "Serena"]
cohort10 = cohort6 + ["Hook_1498", "inline_1", "Fault_639", "Emilia_923"]
controls = ["hugetric-00010", "nd12k", "Flan_1565", "bone010"]

raw = defaultdict(lambda: defaultdict(list))
phase = defaultdict(list)
for r in csv.DictReader(open(local_csv)):
    raw[(r["graph"], r["arm"])][int(r["block"])].append(float(r["ms"]))
    if r["arm"] == "quotient_local":
        phase[r["graph"]].append((float(r["build_ms"]), float(r["count_ms"]), float(r["expand_ms"]), float(r["ms"])))
pm = {k: {b: st.median(v) for b, v in d.items()} for k, d in raw.items()}
med = lambda g, a: st.median(pm[(g, a)].values())
gm = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
graphs = sorted({g for g, _ in pm})
SC = ["scalar_local", "scalar_private_local"]

rows, ratio = [], {}
for g in graphs:
    s = min(SC, key=lambda a: med(g, a))
    common = sorted(set(pm[(g, s)]) & set(pm[(g, "quotient_local")]))
    rb = {b: pm[(g, s)][b] / pm[(g, "quotient_local")][b] for b in common}
    ratio[g] = rb
    ph = phase[g]
    rows.append({"graph": g, "set": "A" if g in A else "B" if g in B else "cohort",
                 "m": info[g]["m"] if g in info else "", "e_q/m": f"{em.get(g, float('nan')):.3f}",
                 "scalar_ms": f"{med(g, 'scalar_local'):.3f}", "scalar_private_ms": f"{med(g, 'scalar_private_local'):.3f}",
                 "quotient_ms": f"{med(g, 'quotient_local'):.3f}", "best_scalar": s,
                 "build_share": f"{st.median(p[0] / p[3] for p in ph):.2f}",
                 "scalar/quotient": f"{gm(rb.values()):.3f}", "wins": f"{sum(x > 1 for x in rb.values())}/{len(rb)}"})
with open(out / "per_graph.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

def boot(gs):
    pb = defaultdict(list)
    for g in gs:
        for b, x in ratio[g].items():
            pb[b].append(x)
    bl = sorted(pb)
    est = gm([x for b in bl for x in pb[b]])
    reps = sorted(gm([x for b in (random.choice(bl) for _ in bl) for x in pb[b]]) for _ in range(10000))
    return est, reps[250], reps[9749]

sets = {
    "A (all)": [g for g in graphs if g in A],
    "A, m >= 4e6": [g for g in graphs if g in A and int(info[g]["m"]) >= 4_000_000],
    "A, m < 4e6": [g for g in graphs if g in A and int(info[g]["m"]) < 4_000_000],
    "B (all)": [g for g in graphs if g in B],
    "cohort 6": [g for g in cohort6 if g in ratio],
    "cohort 10": [g for g in cohort10 if g in ratio],
    "controls": [g for g in controls if g in ratio],
}
srows = []
for name, gs in sets.items():
    if not gs:
        continue
    e, lo, hi = boot(gs)
    wins = sum(gm(ratio[g].values()) > 1 for g in gs)
    srows.append({"set": name, "graphs": len(gs), "comparison": "best scalar / quotient (per-vertex)",
                  "geomean": f"{e:.3f}", "ci_lo": f"{lo:.3f}", "ci_hi": f"{hi:.3f}", "wins": f"{wins}/{len(gs)}"})
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, srows[0].keys()); w.writeheader(); w.writerows(srows)
print(open(out / "summary.csv").read())
