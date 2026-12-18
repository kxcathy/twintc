#!/usr/bin/env python3
"""One table of the 99-graph placement sessions on three platforms (paper Table tab:platforms).

Sessions: P15 (H100), P18 (H200), R2 (desktop). Run analyze_gpubuild.py and
placement_rule.py on each first. Per platform this reports
  - median effective pinned scalar upload rate over the ten calibration graphs
    (CSR bytes / upload time of gpu_build_pinned, median of block medians,
    exactly as analyze_r2.py computes it),
  - the fitted placement threshold and its held-out result (placement_rule.csv),
  - the H100 cutoff 0.08 applied to that platform's held-out set A,
  - whether the 64-arc gate's decision (from P10, it depends only on the graph)
    matches hindsight on A + B, where hindsight = the session's best contracted
    route beats its best uncontracted route from pageable memory,
  - contraction's wins and geometric mean on the 32 set-A matrices with m >= 4M.

usage: cross_platform.py OUT.csv P10_DIR NAME=SESSION_DIR ...
"""
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def gmean(xs):
    return math.exp(statistics.mean(map(math.log, xs)))


def raw_path(session):
    for p in (session / 'main' / 'raw.csv', session / 'raw.csv'):
        if p.exists():
            return p
    raise FileNotFoundError(session)


def upload_rate(session, cohort):
    blocks = defaultdict(lambda: defaultdict(list))
    for r in read(raw_path(session)):
        if r['arm'] == 'gpu_build_pinned' and r['graph'] in cohort:
            blocks[r['graph']][r['block']].append(float(r['bytes']) / float(r['upload_ms']) / 1e6)
    per_graph = [statistics.median(statistics.median(v) for v in b.values()) for b in blocks.values()]
    assert len(per_graph) == len(cohort)
    return statistics.median(per_graph)


def fixed_cutoff(per_graph, cutoff):
    """H100 cutoff on held-out A: right count and regret, end to end, pinned input."""
    right, regret = 0, []
    for r in per_graph:
        if r['set'] != 'A':
            continue
        # same route sets as placement_rule.py: host = better host-built finish
        host = min(float(r['fast_quotient_cpu_ms']), float(r['fast_quotient_gpu_ms']))
        dev = float(r['gpu_build_pinned_ms'])
        pick = dev if float(r['e_q/m']) >= cutoff else host
        right += pick == min(host, dev)
        regret.append(pick / min(host, dev))
    return right, len(regret), gmean(regret)


def main():
    out, p10 = sys.argv[1], Path(sys.argv[2])
    gate = {r['graph']: r['rule_contracts'] == '1' for r in read(p10 / 'analysis' / 'gate.csv')}
    key = 'pageable: best uncontracted / best contracted'
    set_a = {r['graph'] for r in read(p10 / 'analysis' / 'gate.csv') if r['set'] == 'A'}
    rows = []
    for arg in sys.argv[3:]:
        name, session = arg.split('=', 1)
        session = Path(session)
        pg = read(session / 'analysis' / 'per_graph.csv')
        rule = {r['quantity']: r['value'] for r in read(session / 'analysis' / 'placement_rule.csv')}
        cohort = {r['graph'] for r in pg if r['set'] == 'cohort'}
        assert len(cohort) == 10
        held = eval(rule['held-out A right/regret'])
        fx = fixed_cutoff(pg, 0.08)
        ab = [r for r in pg if r['graph'] in gate]  # A + B; two of set A are labelled cohort here
        assert len(ab) == len(gate) == 91
        gate_right = sum(gate[r['graph']] == (float(r[key]) > 1) for r in ab)
        large = [float(r[key]) for r in ab if gate[r['graph']] and r['graph'] in set_a and int(r['m']) >= 4_000_000]
        rows.append(dict(
            platform=name,
            pinned_upload_gb_s=f'{upload_rate(session, cohort):.1f}',
            fitted_threshold=rule['fitted threshold'],
            heldout_right=f'{held[0]}/{held[1]}', heldout_regret=f'{held[2]:.3f}',
            h100_cutoff_right=f'{fx[0]}/{fx[1]}', h100_cutoff_regret=f'{fx[2]:.3f}',
            gate_right=f'{gate_right}/91',
            large_wins=f'{sum(x > 1 for x in large)}/{len(large)}', large_geomean=f'{gmean(large):.2f}',
        ))
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
