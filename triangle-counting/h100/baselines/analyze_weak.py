#!/usr/bin/env python3
"""P14 weak scaling: t disjoint copies of a mesh on t cores.

Per (graph, route, t): median over processes of per-process medians. Weak-scaling efficiency is
T(1 core, 1 copy) / T(t cores, t copies) (1.0 = perfect); also native / contracted at each t.

Usage: analyze_weak.py P14_DIR   (writes P14_DIR/analysis/weak.csv)
"""
import csv, statistics as st, sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1]); out = d / "analysis"; out.mkdir(exist_ok=True)
raw = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(d / "raw.csv")):
    raw[(r["graph"], r["arm"], int(r["threads"]))][int(r["block"])].append(float(r["ms"]))
med = {k: st.median(st.median(v) for v in bl.values()) for k, bl in raw.items()}
rows = []
for g in sorted({k[0] for k in med}):
    ts = sorted({k[2] for k in med if k[0] == g})
    for t in ts:
        row = {"graph": g, "cores": t, "copies": t}
        for a in ("native", "fast_quotient_cpu", "fast_quotient_gpu"):
            if (g, a, t) in med:
                row[f"{a}_ms"] = f"{med[(g, a, t)]:.3f}"
                row[f"{a}_efficiency"] = f"{med[(g, a, ts[0])] / med[(g, a, t)]:.3f}"
        c = min(med[(g, a, t)] for a in ("fast_quotient_cpu", "fast_quotient_gpu") if (g, a, t) in med)
        row["native/contracted"] = f"{med[(g, 'native', t)] / c:.3f}"
        rows.append(row)
with open(out / "weak.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
