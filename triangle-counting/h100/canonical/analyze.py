#!/usr/bin/env python3
"""M2 statistics for the canonical local session (one interleaved session, 7 fresh processes).

Every ratio is paired by process (block): within a block, each arm's value is the median of its
three measured rounds, GAP's the median of its three trials, TriBIT's the median of its rounds.
Confidence intervals are percentile bootstraps over blocks (7 blocks -> 1716 distinct resamples)
of the geometric mean of the per-block ratios. Cohort geomeans resample blocks jointly across
graphs, so they keep any block-level correlation.

Usage: analyze.py SESSION_DIR INPUTS_CSV OUT_DIR [ONLY]   (ONLY: comma list of graphs to keep)
Writes per_graph.csv, ladder.csv, regret.csv, cohort.csv, noise.csv; prints a summary.
"""
import csv, math, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path

session, inputs_csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
out.mkdir(parents=True, exist_ok=True)
B = 10000
random.seed(20261202)

gold = {r["name"]: int(r["triangles"]) for r in csv.DictReader(open(inputs_csv))}
census = {r["name"]: int(r["e_consec"]) / int(r["m"]) for r in csv.DictReader(open(inputs_csv))}

# ---- load, per-block medians -------------------------------------------------------------
raw = defaultdict(lambda: defaultdict(list))      # (graph, arm) -> block -> [ms]
phase = defaultdict(lambda: defaultdict(list))    # (graph, arm) -> field -> [values]
bad = 0
for r in csv.DictReader(open(session / "ours.csv")):
    g, a, b = r["graph"], r["arm"], int(r["block"])
    if gold[g] and int(r["triangles"]) != gold[g]:
        bad += 1
    raw[(g, a)][b].append(float(r["ms"]))
    for f in ("build_ms", "select_ms", "upload_ms", "kernel_return_ms", "cleanup_ms"):
        phase[(g, a)][f].append(float(r[f]))
    phase[(g, a)]["ms"].append(float(r["ms"]))
    phase[(g, a)]["route"].append(r["route"])
for r in csv.DictReader(open(session / "gap.csv")):
    raw[(r["graph"], "GAP")][int(r["block"])].append(float(r["ms"]))
for r in csv.DictReader(open(session / "tribit.csv")):
    raw[(r["graph"], "TriBIT" if r["mode"] == "tribit" else "TriBIT_sorted")][int(r["block"])].append(float(r["ms"]))

BTC = {"lower": "BTC_lower", "off": "BTC_off", "auto": "BTC_auto"}
if (session / "btc.csv").exists():
    for r in csv.DictReader(open(session / "btc.csv")):
        raw[(r["graph"], BTC[r["mode"]])][int(r["block"])].append(float(r["ms"]))
pm = {k: {b: st.median(v) for b, v in d.items()} for k, d in raw.items() if only is None or k[0] in only}
graphs = list(dict.fromkeys(g for g, _ in pm))
arms = sorted({a for _, a in pm})
public = [a for a in ["GAP", "TriBIT", "TriBIT_sorted", *BTC.values()] if a in arms]
ours = [a for a in arms if a not in public]
blocks = sorted({b for d in pm.values() for b in d})
med = lambda g, a: st.median(pm[(g, a)].values())

# Fixed per-graph choices made on the whole-session medians (stated as hindsight in the paper).
best_public = {g: min((a for a in public if (g, a) in pm), key=lambda a: med(g, a)) for g in graphs}
# TC_ORACLE_EXCLUDE: routes left out of the oracle (selectors, ablations, or routes with a different
# input assumption such as a pre-pinned CSR). They are still reported per graph.
import os
oracle_excluded = set(filter(None, os.environ.get("TC_ORACLE_EXCLUDE", "").split(",")))
oracle = {g: min((a for a in ours if (g, a) in pm and a not in oracle_excluded), key=lambda a: med(g, a)) for g in graphs}
old_routes = ["native", "cpu_policy", "quotient_cpu", "quotient_gpu", "compact_gpu", "raw_gpu"]
oracle_old = {g: min((a for a in old_routes if (g, a) in pm), key=lambda a: med(g, a)) for g in graphs}

def ratios(g, num, den):
    """Per-block num/den, num and den are arm names or callables(g)->arm."""
    n = num(g) if callable(num) else num
    d = den(g) if callable(den) else den
    common = sorted(set(pm[(g, n)]) & set(pm[(g, d)]))
    return [pm[(g, n)][b] / pm[(g, d)][b] for b in common], common

def gm(xs):
    return math.exp(st.mean(math.log(x) for x in xs))

def boot_ci(per_block):
    """per_block: dict block -> list of ratios (one per graph); geomean over graphs, bootstrap blocks."""
    bl = sorted(per_block)
    est = gm([x for b in bl for x in per_block[b]])
    reps = []
    for _ in range(B):
        pick = [random.choice(bl) for _ in bl]
        reps.append(gm([x for b in pick for x in per_block[b]]))
    reps.sort()
    return est, reps[int(0.025 * B)], reps[int(0.975 * B) - 1]

def graph_ci(g, num, den):
    rs, bl = ratios(g, num, den)
    est, lo, hi = boot_ci({b: [r] for b, r in zip(bl, rs)})
    return est, lo, hi, sum(r > 1 for r in rs), len(rs)

fmt = lambda e, lo, hi: f"{e:.2f} [{lo:.2f}, {hi:.2f}]"

# ---- per graph: headline comparisons -----------------------------------------------------
rows = []
for g in graphs:
    row = {"graph": g, "e_consec/m": f"{census[g]:.3f}", "oracle": oracle[g], "best_public": best_public[g]}
    for a in ours + public:
        if (g, a) in pm:
            row[f"{a}_ms"] = f"{med(g, a):.2f}"
    for label, num, den in (("public/oracle", best_public[g], oracle[g]),
                            ("public/native", best_public[g], "native"),
                            ("native/oracle", "native", oracle[g]),
                            ("public/policy", best_public[g], "policy")):
        if (g, den) in pm and (g, num) in pm:
            e, lo, hi, wins, n = graph_ci(g, num, den)
            row[label] = fmt(e, lo, hi); row[label + "_wins"] = f"{wins}/{n}"
    rows.append(row)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(out / "per_graph.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

# ---- ablation ladder: native -> old build -> new build -> GPU finish -----------------------
ladder_arms = ["quotient_cpu", "fast_quotient_cpu", "quotient_gpu", "fast_quotient_gpu"]
lrows = []
for g in graphs:
    row = {"graph": g, "native_ms": f"{med(g, 'native'):.2f}"}
    for a in ladder_arms:
        if (g, a) in pm:
            e, lo, hi, wins, n = graph_ci(g, "native", a)
            row[f"native/{a}"] = fmt(e, lo, hi); row[f"{a}_wins"] = f"{wins}/{n}"
    for a in ("fast_quotient_cpu", "fast_quotient_gpu"):
        old = a.replace("fast_", "")
        if (g, a) in pm and (g, old) in pm:
            e, lo, hi, wins, n = graph_ci(g, old, a)
            row[f"{old}/{a}"] = fmt(e, lo, hi)
    for a in ("fast_quotient_cpu", "fast_quotient_gpu"):
        p = phase.get((g, a))
        if p:
            row[f"{a}_build_share"] = f"{st.median(b / t for b, t in zip(p['build_ms'], p['ms'])):.2f}"
    lrows.append(row)
keys = list(dict.fromkeys(k for r in lrows for k in r))
with open(out / "ladder.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(lrows)

# ---- regret of the deployed selector and the CPU policy ----------------------------------
rrows = []
for g in graphs:
    row = {"graph": g, "oracle": oracle[g], "oracle_old_build": oracle_old[g]}
    for sel in ("policy", "cpu_policy"):
        if (g, sel) not in pm:
            continue
        routes = sorted(set(phase[(g, sel)]["route"]))
        row[f"{sel}_routes"] = "+".join(routes)
        for ref, label in ((oracle, "oracle"), (oracle_old, "oracle_old_build")):
            e, lo, hi, wins, n = graph_ci(g, sel, ref[g])
            row[f"{sel}/{label}"] = fmt(e, lo, hi)
    rrows.append(row)
keys = list(dict.fromkeys(k for r in rrows for k in r))
with open(out / "regret.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rrows)

# ---- cohort geomeans (compressible vs controls), blocks resampled jointly -----------------
compressible = [g for g in graphs if census[g] <= 0.5]
controls = [g for g in graphs if census[g] > 0.5]
crows = []
for label, num, den in (("best public / oracle", lambda g: best_public[g], lambda g: oracle[g]),
                        ("best public / native", lambda g: best_public[g], "native"),
                        ("native / fast_quotient_gpu", "native", "fast_quotient_gpu"),
                        ("native / fast_quotient_cpu", "native", "fast_quotient_cpu"),
                        ("native / quotient_cpu (old build)", "native", "quotient_cpu"),
                        ("quotient_cpu / fast_quotient_cpu (build gain)", "quotient_cpu", "fast_quotient_cpu"),
                        ("native / cpu_policy (gate cost)", "native", "cpu_policy"),
                        ("best public / policy", lambda g: best_public[g], "policy"),
                        ("policy / oracle (regret)", "policy", lambda g: oracle[g])):
    for set_name, gs in (("compressible", compressible), ("controls", controls)):
        per_block = defaultdict(list)
        try:
            for g in gs:
                rs, bl = ratios(g, num, den)
                for b, r in zip(bl, rs):
                    per_block[b].append(r)
        except KeyError:
            continue
        if per_block:
            e, lo, hi = boot_ci(per_block)
            crows.append({"comparison": label, "set": set_name, "graphs": len(gs), "geomean [95% CI]": fmt(e, lo, hi)})
with open(out / "cohort.csv", "w", newline="") as f:
    w = csv.DictWriter(f, crows[0].keys()); w.writeheader(); w.writerows(crows)

# ---- noise: spread of process medians per arm --------------------------------------------
nrows = []
for a in ours + public:
    cvs = [st.pstdev(pm[(g, a)].values()) / st.mean(pm[(g, a)].values()) for g in graphs if (g, a) in pm]
    spans = [max(pm[(g, a)].values()) / min(pm[(g, a)].values()) for g in graphs if (g, a) in pm]
    if cvs:
        nrows.append({"arm": a, "median_cv": f"{st.median(cvs):.3f}", "worst_cv": f"{max(cvs):.3f}",
                      "median_max/min": f"{st.median(spans):.3f}", "worst_max/min": f"{max(spans):.3f}"})
with open(out / "noise.csv", "w", newline="") as f:
    w = csv.DictWriter(f, nrows[0].keys()); w.writeheader(); w.writerows(nrows)

print(f"blocks={len(blocks)} graphs={len(graphs)} wrong_counts={bad}")
for name in ("cohort.csv", "noise.csv", "per_graph.csv", "ladder.csv", "regret.csv"):
    print(f"--- {name}"); print(open(out / name).read())
