#!/usr/bin/env python3
"""What a query's time tracks, before and after contraction (P10, set A, 72 matrices, H100).
Fits log(time) against log(m) and log(e_q) (quotient arcs, e_q = m * e_q/m) for the best
uncontracted route and the best contracted route; reports R^2 and slope, Spearman rho, the
per-edge costs by size band, and the matrices where contraction loses.
Usage: quotient_law.py P10_DIR   (prints; writes P10_DIR/analysis/quotient_law.csv)
"""
import csv, math, statistics as st, sys
from pathlib import Path
d = Path(sys.argv[1])
R = [r for r in csv.DictReader(open(d / "analysis/per_graph.csv")) if r["set"] == "A"]
f = lambda r, k: float(r[k])
bu = lambda r: min(f(r, "native_ms"), f(r, "raw_gpu_ms"))
bc = lambda r: min(f(r, "fq_cpu_ms"), f(r, "fq_gpu_ms"))
size = {"m": lambda r: f(r, "m"), "e_q": lambda r: f(r, "m") * f(r, "e_q/m")}
def ols(x, y):
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((a - mx) ** 2 for a in x); syy = sum((b - my) ** 2 for b in y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / sxx, sxy * sxy / (sxx * syy)
def rank(v):
    o = sorted(range(len(v)), key=v.__getitem__); r = [0] * len(v)
    for i, j in enumerate(o): r[j] = i
    return r
def spearman(x, y):
    return ols(rank(x), rank(y))[1] ** 0.5 * (1 if ols(rank(x), rank(y))[0] > 0 else -1)
out = []
for tn, t in [("uncontracted", bu), ("contracted", bc)]:
    for sn, s in size.items():
        x = [math.log(s(r)) for r in R]; y = [math.log(t(r)) for r in R]
        slope, r2 = ols(x, y)
        out.append((f"{tn} time vs {sn}", f"R2={r2:.2f} slope={slope:.2f} rho={spearman(x, y):.2f}"))
for lo, hi in [(0, 2e6), (2e6, 4e6), (4e6, 1e9)]:
    s = [r for r in R if lo <= f(r, "m") < hi]
    out.append((f"ns/edge m in [{lo:.0e},{hi:.0e}) n={len(s)}",
                f"uncontracted={st.median([bu(r) * 1e6 / f(r, 'm') for r in s]):.3f} "
                f"contracted={st.median([bc(r) * 1e6 / f(r, 'm') for r in s]):.3f}"))
out.append(("losses (graph m e_q/m ratio)", "; ".join(f"{r['graph']} {r['m']} {r['e_q/m']} {bu(r)/bc(r):.2f}"
                                                      for r in R if bu(r) < bc(r))))
with open(d / "analysis/quotient_law.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["quantity", "value"]); w.writerows(out)
for k, v in out: print(k, "|", v)
