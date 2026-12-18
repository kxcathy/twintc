"""Summarize population.csv: how often does twin contraction shrink a graph?

Usage: python3 summarize.py population.csv [figure.pdf]
Prints a Markdown summary; optionally draws CDFs of e_q/m (needs Matplotlib).
"""
import csv
import statistics as st
import sys
from collections import defaultdict

DOMAINS = [  # coarse grouping of SuiteSparse "kind" strings
    ("structural / FEM", ("structural", "2d/3d", "acoustic", "thermal", "materials",
                          "electromagnetic", "model reduction", "computational fluid")),
    ("optimization / control", ("optimization", "optimal control", "economic", "statistical")),
    ("graph / network", ("graph", "power network", "circuit", "chemical")),
]


def domain(kind):
    k = kind.casefold()
    for name, keys in DOMAINS:
        if any(x in k for x in keys): return name
    return "other"


def frac(xs, t):
    return sum(x <= t for x in xs) / len(xs) if xs else float("nan")


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    ok = [r for r in rows if r["status"] == "ok" and int(r["m"]) > 0]
    fail = [r for r in rows if r["status"] != "ok"]
    empty = [r for r in rows if r["status"] == "ok" and int(r["m"]) == 0]
    for r in ok:
        n, m = int(r["n"]), int(r["m"])
        r["qn"] = int(r["q_consec"]) / n
        r["em"] = int(r["e_consec"]) / m
        r["et"] = int(r["e_tile"]) / m
        r["eg"] = int(r["e_global"]) / m
        r["wq"] = int(r["wedge_consec"]) / max(int(r["wedge"]), 1)
        r["dom"] = domain(r["kind"])
    print(f"Population rows {len(rows)}: measured {len(ok)}, edgeless {len(empty)}, failed {len(fail)}\n")
    print("| Group | N | median q/n | median e_q/m | e_q/m ≤ 0.8 | ≤ 0.5 | ≤ 0.25 | global e/m ≤ 0.8 | median wedge ratio |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    groups = defaultdict(list)
    for r in ok: groups[r["dom"]].append(r)
    for name, rs in [("all", ok)] + sorted(groups.items()):
        em = [r["em"] for r in rs]
        print(f"| {name} | {len(rs)} | {st.median(r['qn'] for r in rs):.3f} | {st.median(em):.3f} | "
              f"{frac(em, .8):.1%} | {frac(em, .5):.1%} | {frac(em, .25):.1%} | "
              f"{frac([r['eg'] for r in rs], .8):.1%} | {st.median(r['wq'] for r in rs):.3f} |")
    tile_loss = [r["et"] - r["em"] for r in ok]
    print(f"\nTile split (1,024 IDs) raises e_q/m by at most {max(tile_loss):.4f} (median {st.median(tile_loss):.5f}).")
    gap = [r for r in ok if r["em"] > 0.8 >= r["eg"]]
    print(f"Matrices compressible only after reordering (consec > 0.8 ≥ global): {len(gap)} ({len(gap)/len(ok):.1%}).")
    big = [r for r in ok if int(r["m"]) >= 1_000_000]
    if big:
        print(f"Among {len(big)} matrices with ≥10^6 edges: e_q/m ≤ 0.8 in {frac([r['em'] for r in big], .8):.1%}, "
              f"≤ 0.5 in {frac([r['em'] for r in big], .5):.1%}.")
    if fail:
        print("\nFailures:", ", ".join(f"{r['group']}/{r['name']}" for r in fail[:20]),
              "…" if len(fail) > 20 else "")
    if len(sys.argv) > 2:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
        for ax, key, title in ((axes[0], "em", "Consecutive runs (our method)"),
                               (axes[1], "eg", "All true twins (any order)")):
            for name, rs in [("all", ok)] + sorted(groups.items()):
                xs = sorted(r[key] for r in rs)
                ax.step(xs, [(i + 1) / len(xs) for i in range(len(xs))], where="post",
                        label=f"{name} ({len(xs)})", lw=1.8 if name == "all" else 1.0)
            ax.axvline(0.8, color="0.6", ls=":", lw=0.8)
            ax.set_xlabel("quotient edges / original edges"); ax.set_title(title, fontsize=9)
            ax.set_xlim(0, 1.0)
        axes[0].set_ylabel("fraction of matrices")
        axes[1].legend(fontsize=6, loc="upper left")
        fig.tight_layout(); fig.savefig(sys.argv[2])


if __name__ == "__main__":
    main()
