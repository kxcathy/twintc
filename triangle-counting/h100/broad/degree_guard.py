#!/usr/bin/env python3
"""Offline check of a max-degree guard on the P10 Rule (added after review; paper §6.9, degree guard).

Guard: when the gate declines contraction and d_max >= GUARD * d_avg
(d_avg = 2m/n, both from the row offsets in O(n)), finish with Reuse
instead of the raw GPU route. No new timings: the guarded route's time is
P10's native (Reuse) time for the same graph.

usage: degree_guard.py P10_DIR METIS_DIR [GUARD]
writes P10_DIR/analysis/degree_guard.csv and prints the regret summary.
"""
import csv
import math
import os
import sys


def max_degree(path):
    """Largest neighbour count in a METIS .graph file (header line skipped)."""
    best = 0
    with open(path) as f:
        f.readline()
        for line in f:
            if line.startswith('%'):
                continue
            best = max(best, len(line.split()))
    return best


def gmean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def main():
    p10, metis = sys.argv[1], sys.argv[2]
    guard = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
    rows = list(csv.DictReader(open(os.path.join(p10, 'analysis', 'per_graph.csv'))))
    out = []
    for r in rows:
        n, m = int(r['n']), int(r['m'])
        dmax = max_degree(os.path.join(metis, r['graph'] + '.graph'))
        skew = dmax / (2 * m / n)
        regret = float(r['rule/oracle'])
        oracle = float(r['rule_ms']) / regret
        rerouted = r['rule_contracts'] == '0' and skew >= guard
        guarded = float(r['native_ms']) / oracle if rerouted else regret
        out.append(dict(graph=r['graph'], set=r['set'], dmax=dmax, skew=f'{skew:.1f}',
                        rule_contracts=r['rule_contracts'], rerouted=int(rerouted),
                        rule_over_oracle=f'{regret:.3f}', guarded_over_oracle=f'{guarded:.3f}'))
    with open(os.path.join(p10, 'analysis', 'degree_guard.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    declined = sorted((float(o['skew']), o['graph'], o['rerouted']) for o in out if o['rule_contracts'] == '0')
    print('declined graphs by skew (top 6):', declined[::-1][:6])
    for s in ('A', 'B', None):
        sel = [o for o in out if s is None or o['set'] == s]
        print(s or 'all', len(sel), 'rerouted', sum(o['rerouted'] for o in sel),
              'rule/oracle %.3f -> %.3f' % (gmean([float(o['rule_over_oracle']) for o in sel]),
                                            gmean([float(o['guarded_over_oracle']) for o in sel])))


if __name__ == '__main__':
    main()
