#!/usr/bin/env python3
"""P17 parts B and C: builder tile size x certification schedule, and the GPU kernel profile.

B: six cohort graphs, tile size 256..4096 (TC_TILE) x static (TC_FASTPACK=0) / dynamic (1) tile
schedule in certification; C-CPU and C-GPU arms, 3 processes x 3 rounds each. Medians per graph,
geometric mean over graphs relative to the shipped configuration (tile 1024, static). The C-GPU
query includes a pageable upload, which was noisy on this node; build time and the C-CPU query are
the clean measures. e: quotient edges relative to tile 1024 (runs are cut at tile boundaries).
C: Nsight Compute (LaunchStats, Occupancy, SpeedOfLight) for the first launch of every kernel.

Usage: analyze_ablation.py P17_DIR   (writes P17_DIR/analysis/{ablation,ablation_per_graph,ncu}.csv)
"""
import csv, math, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1]); out = d / "analysis"; out.mkdir(exist_ok=True)
gm = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
tiles, scheds = (256, 512, 1024, 2048, 4096), (0, 1)
v = defaultdict(list)
for t in tiles:
    for s in scheds:
        for r in csv.DictReader(open(d / f"ablation/t{t}-v{s}/raw.csv")):
            v[(r["graph"], t, s, r["arm"])].append((float(r["ms"]), float(r["build_ms"]), int(r["e"])))
graphs = sorted({k[0] for k in v})
med = lambda g, t, s, a, c: st.median(x[c] for x in v[(g, t, s, a)])
per, summ = [], []
for g in graphs:
    for t in tiles:
        for s in scheds:
            per.append({"graph": g, "tile": t, "schedule": "dynamic" if s else "static",
                        "build_ms": round(med(g, t, s, "fast_quotient_cpu", 1), 3),
                        "c_cpu_ms": round(med(g, t, s, "fast_quotient_cpu", 0), 3),
                        "c_gpu_ms": round(med(g, t, s, "fast_quotient_gpu", 0), 3),
                        "e_rel_1024": round(v[(g, t, s, "fast_quotient_cpu")][0][2] / v[(g, 1024, 0, "fast_quotient_cpu")][0][2], 4)})
for t in tiles:
    for s in scheds:
        rel = lambda a, c: round(gm([med(g, t, s, a, c) / med(g, 1024, 0, a, c) for g in graphs]), 3)
        es = [p["e_rel_1024"] for p in per if p["tile"] == t]
        summ.append({"tile": t, "schedule": "dynamic" if s else "static", "build_rel": rel("fast_quotient_cpu", 1),
                     "c_cpu_rel": rel("fast_quotient_cpu", 0), "c_gpu_rel": rel("fast_quotient_gpu", 0),
                     "e_rel_min": min(es), "e_rel_max": max(es)})
for name, rows in (("ablation_per_graph", per), ("ablation", summ)):
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
for r in summ: print(r)

keys = ["Duration", "Registers Per Thread", "Theoretical Occupancy", "Achieved Occupancy",
        "DRAM Throughput", "Compute (SM) Throughput", "Block Size", "Grid Size"]
ncu = []
for f in sorted(d.glob("ncu-*.csv")):
    g = f.stem[4:]
    lines = [l for l in open(f) if l.startswith('"')]
    L = defaultdict(dict)
    for r in csv.DictReader(lines):
        if r["Metric Name"] in keys:
            L[(int(r["ID"]), re.sub(r"\(.*", "", r["Kernel Name"]))][r["Metric Name"]] = r["Metric Value"]
    seen = set()
    for (i, k), m in sorted(L.items()):
        if k in seen:
            continue
        seen.add(k)
        ncu.append({"graph": g, "launch": i, "kernel": k, **{c: m.get(c, "") for c in keys}})
with open(out / "ncu.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(ncu[0])); w.writeheader(); w.writerows(ncu)
print(f"ncu: {len(ncu)} kernels")
