#!/usr/bin/env python3
"""Placement rule for pinned input (P15): build on the device iff e_q/m >= t, else on the host.
The threshold t is fitted on the ten compressible evaluation matrices only and tested on the 70
other matrices of set A (held out). Also reports the per-band counts quoted in the paper.
Usage: placement_rule.py P15_DIR   (prints; writes P15_DIR/analysis/placement_rule.csv)
"""
import csv, math, sys
from pathlib import Path
d = Path(sys.argv[1])
R = [r for r in csv.DictReader(open(d / "analysis/per_graph.csv")) if r["set"] in ("cohort", "A")]
f = lambda r, k: float(r[k]); gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
host = lambda r: min(f(r, "fast_quotient_cpu_ms"), f(r, "fast_quotient_gpu_ms"))
dev = lambda r: f(r, "gpu_build_pinned_ms")
def ev(rows, t):
    picks = [(dev(r) if float(r["e_q/m"]) >= t else host(r), min(host(r), dev(r))) for r in rows]
    return sum(p == b for p, b in picks), len(rows), gm([p / b for p, b in picks])
coh = [r for r in R if r["set"] == "cohort"]; A = [r for r in R if r["set"] == "A"]
xs = sorted({float(r["e_q/m"]) for r in coh}); cands = [0.0] + [(a + b) / 2 for a, b in zip(xs, xs[1:])] + [1.0]
t = min(cands, key=lambda c: (-ev(coh, c)[0], ev(coh, c)[2]))
out = [("fitted threshold", round(t, 4)), ("cohort right/regret", ev(coh, t)), ("held-out A right/regret", ev(A, t)),
       ("held-out A always device", ev(A, 0.0)), ("held-out A always host", ev(A, 9.0))]
for lo, hi in [(0, .05), (.05, .1), (.1, .2), (.2, 1)]:
    s = [r for r in R if lo <= float(r["e_q/m"]) < hi]
    out.append((f"device faster, e_q/m in [{lo},{hi})", f"{sum(dev(r) < host(r) for r in s)}/{len(s)}"))
with open(d / "analysis/placement_rule.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["quantity", "value"]); w.writerows(out)
for k, v in out: print(k, v)
