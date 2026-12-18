#!/usr/bin/env python3
"""P16: the graph already resident on the GPU.

Ours (device-resident) = build_ms + kernel_return_ms of gpu_build_pinned: quotient built from the
scalar CSR on the device, then counted, readback included; the upload is excluded. Raw scalar
kernel = kernel_return_ms of raw_gpu_pinned. BTC-TC = its KERNEL time (excludes its preprocessing),
fastest configuration per graph. Per process: medians; per graph: geometric mean of per-process
ratios; sets: cohort (10) and large (set A with m >= 4M, not in the cohort).

Usage: analyze_resident.py P16_DIR  (writes P16_DIR/analysis/{per_graph,summary}.csv)
"""
import csv, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1]); out = d / "analysis"; out.mkdir(exist_ok=True)
gm = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
rows, summ = [], []
for part in ("cohort", "large"):
    p = d / part
    if not (p / "ours.csv").exists():
        continue
    v = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(p / "ours.csv")):
        b = int(r["block"])
        if r["arm"] == "gpu_build_pinned":
            v[(r["graph"], "ours_resident")][b].append(float(r["build_ms"]) + float(r["kernel_return_ms"]))
            v[(r["graph"], "ours_build")][b].append(float(r["build_ms"]))
            v[(r["graph"], "ours_kernel")][b].append(float(r["kernel_return_ms"]))
            v[(r["graph"], "ours_query_pinned")][b].append(float(r["ms"]))
        elif r["arm"] == "raw_gpu_pinned":
            v[(r["graph"], "raw_kernel")][b].append(float(r["kernel_return_ms"]))
            v[(r["graph"], "raw_query_pinned")][b].append(float(r["ms"]))
    for r in csv.DictReader(open(p / "public_phases.csv")):
        if r["counter"] == "BTC" and r["phase"] == "kernel":
            v[(r["graph"], "BTC_" + r["mode"])][int(r["block"])].append(float(r["ms"]))
    pm = {k: {b: st.median(x) for b, x in bl.items()} for k, bl in v.items()}
    med = lambda g, a: st.median(pm[(g, a)].values())
    graphs = sorted({g for g, a in pm if a == "ours_resident"})
    ratios_btc, ratios_raw, wins = [], [], 0
    for g in graphs:
        btc = min((a for a in ("BTC_lower", "BTC_off", "BTC_auto") if (g, a) in pm), key=lambda a: med(g, a))
        rb = [pm[(g, btc)][b] / pm[(g, "ours_resident")][b] for b in set(pm[(g, btc)]) & set(pm[(g, "ours_resident")])]
        rr = [pm[(g, "raw_kernel")][b] / pm[(g, "ours_resident")][b] for b in set(pm[(g, "raw_kernel")]) & set(pm[(g, "ours_resident")])]
        ratios_btc += rb; ratios_raw += rr; wins += gm(rb) > 1
        rows.append({"set": part, "graph": g, "ours_resident_ms": f"{med(g, 'ours_resident'):.3f}",
                     "ours_build_ms": f"{med(g, 'ours_build'):.3f}", "ours_kernel_ms": f"{med(g, 'ours_kernel'):.3f}",
                     "btc_best": btc, "btc_kernel_ms": f"{med(g, btc):.3f}", "raw_kernel_ms": f"{med(g, 'raw_kernel'):.3f}",
                     "btc_kernel/ours_resident": f"{gm(rb):.3f}", "raw_kernel/ours_resident": f"{gm(rr):.3f}",
                     "ours_query_pinned_ms": f"{med(g, 'ours_query_pinned'):.3f}", "raw_query_pinned_ms": f"{med(g, 'raw_query_pinned'):.3f}"})
    summ.append({"set": part, "graphs": len(graphs), "btc_kernel/ours_resident geomean": f"{gm(ratios_btc):.3f}",
                 "ours faster than BTC kernel on": f"{wins}/{len(graphs)}", "raw_kernel/ours_resident geomean": f"{gm(ratios_raw):.3f}"})
with open(out / "per_graph.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, summ[0].keys()); w.writeheader(); w.writerows(summ)
for s in summ:
    print(s)
for r in rows:
    print(r["set"], r["graph"], r["ours_resident_ms"], r["btc_kernel_ms"], r["raw_kernel_ms"], r["btc_kernel/ours_resident"])
