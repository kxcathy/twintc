#!/usr/bin/env python3
"""P12: consecutive build vs exact twin hashing on the H100 node.

Per graph and process: median build_ms of fast_quotient_cpu (h100-bench) and median discovery_ms
of the hash table (paired.cpp method 'table'); per graph: geometric mean over processes of
hash/ours. Quotient edges: paired.cpp 'table' (exact twin classes) vs our payload (bench e column,
consecutive runs in 1,024-ID tiles).

Usage: analyze_hash.py P12_DIR   (writes P12_DIR/analysis/{per_graph,summary}.csv)
"""
import csv, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1]); out = d / "analysis"; out.mkdir(exist_ok=True)
ours, hsh, edges = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)), {}
for r in csv.DictReader(open(d / "ours.csv")):
    ours[r["graph"]][int(r["block"])].append(float(r["build_ms"]))
    edges[(r["graph"], "ours")] = int(r["e"])
for r in csv.DictReader(open(d / "hash.csv")):
    if r["method"] == "table":
        hsh[r["graph"]][int(r["seed"])].append(float(r["discovery_ms"]))
        edges[(r["graph"], "hash")] = int(r["edges"])
gm = lambda xs: math.exp(st.mean(math.log(x) for x in xs))
rows = []
for g in sorted(ours):
    common = sorted(set(ours[g]) & set(hsh[g]))
    ratio = [st.median(hsh[g][b]) / st.median(ours[g][b]) for b in common]
    rows.append({"graph": g, "ours_build_ms": f"{st.median(st.median(ours[g][b]) for b in common):.3f}",
                 "hash_discovery_ms": f"{st.median(st.median(hsh[g][b]) for b in common):.3f}",
                 "hash/ours": f"{gm(ratio):.3f}", "wins": f"{sum(x > 1 for x in ratio)}/{len(ratio)}",
                 "ours_edges": edges[(g, "ours")], "hash_edges": edges[(g, "hash")],
                 "edges ours/hash": f"{edges[(g, 'ours')] / edges[(g, 'hash')]:.3f}"})
with open(out / "per_graph.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
r = [float(x["hash/ours"]) for x in rows]; e = [float(x["edges ours/hash"]) for x in rows]
summary = {"graphs": len(rows), "hash/ours geomean": f"{gm(r):.2f}", "hash/ours min": f"{min(r):.2f}",
           "hash/ours max": f"{max(r):.2f}", "ours faster on": f"{sum(x > 1 for x in r)}/{len(r)}",
           "edges ours/hash min": f"{min(e):.3f}", "edges ours/hash max": f"{max(e):.3f}",
           "edges ours/hash geomean": f"{gm(e):.3f}"}
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, summary.keys()); w.writeheader(); w.writerow(summary)
print(summary)
