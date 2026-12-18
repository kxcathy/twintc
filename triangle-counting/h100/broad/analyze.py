#!/usr/bin/env python3
"""Analysis of the broad local session (A: 72 compressible census matrices, B: held-out gate set).

Same statistics as canonical/analyze.py: per process, the median of the 3 rounds; per graph, the
geometric mean of per-process ratios with a percentile bootstrap over the 7 processes; cohort
geomeans resample processes jointly across graphs. Route choices (best contracted, best
uncontracted, oracle, best public) are made per graph from whole-session medians (hindsight).

  contracted   = fast_quotient_cpu, fast_quotient_gpu
  uncontracted = native, raw_gpu
  Rule         = simple_policy (64-arc sampled gate at 0.8, then GPU finish or raw GPU)

Usage: analyze.py SESSION_DIR INPUTS_CSV MATRICES_A MATRICES_B OUT_DIR
Writes per_graph.csv, summary.csv, gate.csv; prints them.
"""
import csv, math, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path

session, inputs_csv, list_a, list_b, out = map(Path, sys.argv[1:6])
out.mkdir(parents=True, exist_ok=True)
B = 10000
random.seed(20261203)
names = lambda p: [l.strip().split("/")[1] for l in open(p) if l.strip() and not l.startswith("#")]
A, Bset = names(list_a), names(list_b)
info = {r["name"]: r for r in csv.DictReader(open(inputs_csv))}
em = {g: int(r["e_tile"]) / int(r["m"]) for g, r in info.items()}

raw = defaultdict(lambda: defaultdict(list))
routes = defaultdict(list)
bad = []
for r in csv.DictReader(open(session / "ours.csv")):
    g = r["graph"]
    if int(info[g]["triangles"]) != int(r["triangles"]):
        bad.append((g, r["arm"], r["triangles"]))
    raw[(g, r["arm"])][int(r["block"])].append(float(r["ms"]))
    routes[(g, r["arm"])].append(r["route"])
for r in csv.DictReader(open(session / "gap.csv")):
    raw[(r["graph"], "GAP")][int(r["block"])].append(float(r["ms"]))
if (session / "tribit.csv").exists():
    for r in csv.DictReader(open(session / "tribit.csv")):
        raw[(r["graph"], "TriBIT" if r["mode"] == "tribit" else "TriBIT_sorted")][int(r["block"])].append(float(r["ms"]))
BTC = {"lower": "BTC_lower", "off": "BTC_off", "auto": "BTC_auto"}
if (session / "btc.csv").exists():
    for r in csv.DictReader(open(session / "btc.csv")):
        raw[(r["graph"], BTC[r["mode"]])][int(r["block"])].append(float(r["ms"]))
pm = {k: {b: st.median(v) for b, v in d.items()} for k, d in raw.items()}
med = lambda g, a: st.median(pm[(g, a)].values())
gm = lambda xs: math.exp(st.mean(math.log(x) for x in xs))

CON, UNC = ["fast_quotient_cpu", "fast_quotient_gpu"], ["native", "raw_gpu"]
PUB = ["GAP", "TriBIT", "TriBIT_sorted", *BTC.values()]
# raw_gpu_pinned (H100 run only) assumes input already in pinned memory; reported separately,
# never part of the oracle, as in the paper.
graphs = [g for g in A + Bset if all((g, a) in pm for a in CON + UNC + ["simple_policy"])]
missing = [g for g in A + Bset if g not in graphs]
pick = lambda g, arms: min((a for a in arms if (g, a) in pm), key=lambda a: med(g, a))

def per_block(g, num, den):
    common = sorted(set(pm[(g, num)]) & set(pm[(g, den)]))
    return {b: pm[(g, num)][b] / pm[(g, den)][b] for b in common}

def boot(blocks_to_ratios):
    bl = sorted(blocks_to_ratios)
    est = gm([x for b in bl for x in blocks_to_ratios[b]])
    reps = sorted(gm([x for b in (random.choice(bl) for _ in bl) for x in blocks_to_ratios[b]]) for _ in range(B))
    return est, reps[int(0.025 * B)], reps[int(0.975 * B) - 1]

rows = []
for g in graphs:
    c, u, pub = pick(g, CON), pick(g, UNC), pick(g, PUB)
    oracle = pick(g, CON + UNC)
    r_nat = per_block(g, "native", c); r_unc = per_block(g, u, c)
    r_rule = per_block(g, "simple_policy", oracle); r_pub = per_block(g, pub, oracle)
    rule_routes = sorted(set(routes[(g, "simple_policy")]))
    rows.append({
        "graph": g, "set": "A" if g in A else "B", "group": info[g]["group"], "kind": info[g]["kind"],
        "n": info[g]["n"], "m": info[g]["m"], "e_q/m": f"{em[g]:.3f}",
        "native_ms": f"{med(g, 'native'):.3f}", "raw_gpu_ms": f"{med(g, 'raw_gpu'):.3f}",
        "fq_cpu_ms": f"{med(g, 'fast_quotient_cpu'):.3f}", "fq_gpu_ms": f"{med(g, 'fast_quotient_gpu'):.3f}",
        "rule_ms": f"{med(g, 'simple_policy'):.3f}", "best_public": pub, "public_ms": f"{med(g, pub):.3f}",
        "best_contracted": c, "best_uncontracted": u,
        "native/contracted": f"{gm(r_nat.values()):.3f}", "native/contracted_wins": f"{sum(x > 1 for x in r_nat.values())}/{len(r_nat)}",
        "uncontracted/contracted": f"{gm(r_unc.values()):.3f}", "uncontracted/contracted_wins": f"{sum(x > 1 for x in r_unc.values())}/{len(r_unc)}",
        "rule_route": "+".join(rule_routes), "rule/oracle": f"{gm(r_rule.values()):.3f}",
        "public/oracle": f"{gm(r_pub.values()):.3f}",
        "pinned/contracted": f"{gm(per_block(g, 'raw_gpu_pinned', c).values()):.3f}" if (g, "raw_gpu_pinned") in pm else "",
        "contraction_pays": int(med(g, u) > med(g, c)),
        "rule_contracts": int(any(x.startswith("simple_contract") for x in rule_routes)),
        "rule_mixed": int(len(rule_routes) > 1),
    })
with open(out / "per_graph.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)

def cohort(gs, num, den):
    pb = defaultdict(list)
    for g in gs:
        for b, x in per_block(g, num(g), den(g)).items():
            pb[b].append(x)
    return boot(pb)

R = {r["graph"]: r for r in rows}
sets = {
    "A (all)": [g for g in graphs if g in A],
    "A, e_q/m <= 0.5": [g for g in graphs if g in A and em[g] <= 0.5],
    "A, 0.5 < e_q/m <= 0.8": [g for g in graphs if g in A and em[g] > 0.5],
    "A, m >= 4e6": [g for g in graphs if g in A and int(info[g]["m"]) >= 4_000_000],
    "A, m < 4e6": [g for g in graphs if g in A and int(info[g]["m"]) < 4_000_000],
    "B (all)": [g for g in graphs if g in Bset],
    "A+B": graphs,
}
comps = [
    ("native / best contracted", lambda g: "native", lambda g: R[g]["best_contracted"]),
    ("best uncontracted / best contracted", lambda g: R[g]["best_uncontracted"], lambda g: R[g]["best_contracted"]),
    ("native / fast_quotient_gpu", lambda g: "native", lambda g: "fast_quotient_gpu"),
    ("native / fast_quotient_cpu", lambda g: "native", lambda g: "fast_quotient_cpu"),
    ("best public / oracle", lambda g: R[g]["best_public"], lambda g: pick(g, CON + UNC)),
    ("best public / native", lambda g: R[g]["best_public"], lambda g: "native"),
    ("Rule / oracle", lambda g: "simple_policy", lambda g: pick(g, CON + UNC)),
    ("native / Rule", lambda g: "native", lambda g: "simple_policy"),
]
if all((g, "raw_gpu_pinned") in pm for g in graphs):
    comps.append(("raw_gpu_pinned / best contracted", lambda g: "raw_gpu_pinned", lambda g: R[g]["best_contracted"]))
srows = []
for sname, gs in sets.items():
    if not gs:
        continue
    for label, num, den in comps:
        e, lo, hi = cohort(gs, num, den)
        srows.append({"set": sname, "graphs": len(gs), "comparison": label, "geomean": f"{e:.3f}", "ci_lo": f"{lo:.3f}", "ci_hi": f"{hi:.3f}"})
    pays = sum(R[g]["contraction_pays"] for g in gs)
    nat = sum(float(R[g]["native/contracted"]) > 1 for g in gs)
    srows.append({"set": sname, "graphs": len(gs), "comparison": "contraction beats best uncontracted (medians)", "geomean": f"{pays}/{len(gs)}", "ci_lo": "", "ci_hi": ""})
    srows.append({"set": sname, "graphs": len(gs), "comparison": "contraction beats native (geomean of per-process ratios)", "geomean": f"{nat}/{len(gs)}", "ci_lo": "", "ci_hi": ""})
    if all(R[g]["pinned/contracted"] for g in gs):
        pin = sum(float(R[g]["pinned/contracted"]) < 1 for g in gs)
        srows.append({"set": sname, "graphs": len(gs), "comparison": "raw_gpu_pinned beats best contracted", "geomean": f"{pin}/{len(gs)}", "ci_lo": "", "ci_hi": ""})
    agree = sum(R[g]["rule_contracts"] == R[g]["contraction_pays"] for g in gs)
    srows.append({"set": sname, "graphs": len(gs), "comparison": "gate decision matches hindsight", "geomean": f"{agree}/{len(gs)}", "ci_lo": "", "ci_hi": ""})
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, srows[0].keys()); w.writeheader(); w.writerows(srows)

# Gate: the Rule's decision against hindsight (does the best contracted route beat the best
# uncontracted one?) and against the census share (e_q/m < 0.8).
grows = []
for g in sorted(graphs, key=lambda g: em[g]):
    r = R[g]
    grows.append({"graph": g, "set": r["set"], "e_q/m": r["e_q/m"], "rule_route": r["rule_route"],
                  "rule_contracts": r["rule_contracts"], "census_says_contract": int(em[g] < 0.8),
                  "contraction_pays": r["contraction_pays"], "rule/oracle": r["rule/oracle"]})
with open(out / "gate.csv", "w", newline="") as f:
    w = csv.DictWriter(f, grows[0].keys()); w.writeheader(); w.writerows(grows)

agree_census = sum(r["rule_contracts"] == r["census_says_contract"] for r in grows)
agree_best = sum(r["rule_contracts"] == r["contraction_pays"] for r in grows)
print(f"graphs={len(graphs)} missing={missing} wrong_counts={len(bad)} {bad[:5]}")
print(f"gate agrees with census share on {agree_census}/{len(grows)}, with hindsight on {agree_best}/{len(grows)}; mixed decisions on {sum(r['rule_mixed'] for r in rows)}")
print(open(out / "summary.csv").read())
