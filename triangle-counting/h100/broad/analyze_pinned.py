#!/usr/bin/env python3
"""P17 part A: BTC-TC from pinned input, and with the graph already on the device.

BTC-TC ran in four modes per process: off/auto (pageable input, as in P10) and offpin/autopin (input
page-locked once per process, outside the timed queries, as our Raw-P and C-Dev). Its wrapper times
the scalar-CSR upload inside each query, so query - upload = BTC-TC with the graph resident on the
device, its own device-side preprocessing included. Per graph, each counter takes its fastest mode
(by median); per process (block): medians of 3 rounds; per graph: geometric mean of per-process
ratios; per set: geometric mean over graphs and the number of graphs TwinTC wins.

TwinTC routes:
  Rule      simple_policy (pageable input), the paper's headline route
  Pinned    the P4 placement rule for pinned input: C-Dev (gpu_build_pinned) iff e_q/m >= 0.08,
            else the faster host build (fast_quotient_cpu/gpu), as placement_rule.py
  Resident  gpu_build_pinned build_ms + kernel_return_ms (upload excluded), as analyze_resident.py

Usage: analyze_pinned.py P17_DIR   (writes P17_DIR/analysis/{pinned_per_graph,pinned_summary}.csv)
"""
import csv, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1]); out = d / "analysis"; out.mkdir(exist_ok=True)
h100 = Path(__file__).resolve().parent.parent
gm = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
eq = {}
for f in (h100 / "inputs.csv", h100 / "broad/inputs.csv"):
    for r in csv.DictReader(open(f)):
        eq[r["name"]] = (int(r["e_consec"]) / int(r["m"]), int(r["m"]))
THRESHOLD = 0.08

rows = []
for part in ("cohort", "large"):
    p = d / ("pinned-" + part)
    v = defaultdict(lambda: defaultdict(list))  # (graph, quantity) -> block -> values
    for r in csv.DictReader(open(p / "ours.csv")):
        g, b, a = r["graph"], int(r["block"]), r["arm"]
        v[(g, a)][b].append(float(r["ms"]))
        if a == "gpu_build_pinned":
            v[(g, "resident")][b].append(float(r["build_ms"]) + float(r["kernel_return_ms"]))
    for r in csv.DictReader(open(p / "btc.csv")):
        v[(r["graph"], "btc_" + r["mode"])][int(r["block"])].append(float(r["ms"]))
    ph = defaultdict(dict)  # (graph, mode, block, round) -> phase -> ms
    for r in csv.DictReader(open(p / "public_phases.csv")):
        if r["counter"] == "BTC":
            ph[(r["graph"], r["mode"], int(r["block"]), int(r["round"]))][r["phase"]] = float(r["ms"])
    q = {(r["graph"], r["mode"], int(r["block"]), int(r["round"])): float(r["ms"]) for r in csv.DictReader(open(p / "btc.csv"))}
    for (g, mode, b, rnd), x in ph.items():
        if mode in ("offpin", "autopin") and "upload" in x:
            v[(g, "btcres_" + mode)][b].append(q[(g, mode, b, rnd)] - x["upload"])
            v[(g, "btcup_" + mode)][b].append(x["upload"])
            v[(g, "btckern_" + mode)][b].append(x["kernel"])
    pm = {k: {b: st.median(x) for b, x in bl.items()} for k, bl in v.items()}
    med = lambda g, k: st.median(pm[(g, k)].values())
    def best(g, keys):  # fastest configuration per graph, by median over processes
        return min((k for k in keys if (g, k) in pm), key=lambda k: med(g, k))
    def ratio(g, num, den):  # geometric mean over processes of per-process ratios
        bs = sorted(set(pm[(g, num)]) & set(pm[(g, den)]))
        return gm([pm[(g, num)][b] / pm[(g, den)][b] for b in bs])
    graphs = sorted({g for g, k in pm if k == "simple_policy"})
    for g in graphs:
        e, m = eq[g]
        host = best(g, ["fast_quotient_cpu", "fast_quotient_gpu"])
        pinned = "gpu_build_pinned" if e >= THRESHOLD else host
        hind = best(g, ["gpu_build_pinned", "fast_quotient_cpu", "fast_quotient_gpu"])
        bpg, bpin = best(g, ["btc_off", "btc_auto"]), best(g, ["btc_offpin", "btc_autopin"])
        bres = best(g, ["btcres_offpin", "btcres_autopin"])
        pinmode = bpin.split("_")[1]
        up = med(g, "btcup_" + pinmode)
        mb = 4 * (m * 2 + 1) / 1e6  # scalar CSR arcs (int32), MB; offsets are small
        rows.append({
            "set": part, "graph": g, "m": m, "e_q/m": round(e, 3),
            "rule_ms": round(med(g, "simple_policy"), 3), "pinned_route": pinned, "pinned_ms": round(med(g, pinned), 3),
            "resident_ms": round(med(g, "resident"), 3), "raw_pinned_ms": round(med(g, "raw_gpu_pinned"), 3),
            "btc_pageable": bpg, "btc_pageable_ms": round(med(g, bpg), 3),
            "btc_pinned": bpin, "btc_pinned_ms": round(med(g, bpin), 3),
            "btc_pinned_upload_ms": round(up, 3), "btc_upload_GBps": round(mb / up, 1),
            "btc_resident": bres, "btc_resident_ms": round(med(g, bres), 3),
            "btc_kernel_ms": round(med(g, "btckern_" + bres.split("_")[1]), 3),
            "btc_pageable/rule": round(ratio(g, bpg, "simple_policy"), 3),
            "btc_pinned/btc_pageable": round(ratio(g, bpin, bpg), 3),
            "btc_pinned/pinned": round(ratio(g, bpin, pinned), 3),
            "btc_pinned/pinned_hindsight": round(ratio(g, bpin, hind), 3),
            "btc_pinned/rule": round(ratio(g, bpin, "simple_policy"), 3),
            "btc_resident/resident": round(ratio(g, bres, "resident"), 3),
            "btc_kernel/resident": round(ratio(g, "btckern_" + bres.split("_")[1], "resident"), 3),
        })

with open(out / "pinned_per_graph.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
cols = ["btc_pageable/rule", "btc_pinned/btc_pageable", "btc_pinned/pinned", "btc_pinned/pinned_hindsight",
        "btc_pinned/rule", "btc_resident/resident", "btc_kernel/resident"]
summ = []
for name, sel in [("cohort (10)", lambda r: r["set"] == "cohort"), ("large (30)", lambda r: r["set"] == "large"),
                  ("all (40)", lambda r: True)]:
    s = [r for r in rows if sel(r)]
    for c in cols:
        xs = [r[c] for r in s]
        summ.append({"set": name, "ratio": c, "geomean": round(gm(xs), 3), "min": min(xs), "max": max(xs),
                     "twintc_faster": f"{sum(x > 1 for x in xs)}/{len(xs)}"})
with open(out / "pinned_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(summ[0])); w.writeheader(); w.writerows(summ)
for r in summ: print(r)
