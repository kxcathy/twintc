"""Brute-force check of census.cpp on random small graphs with planted twins.

Usage: python3 check.py /path/to/census [trials]
"""
import random
import subprocess
import sys


def closed(adj, u):
    return frozenset(adj[u] | {u})


def quotient(adj, cls):
    return len({(min(cls[u], cls[v]), max(cls[u], cls[v]))
                for u in adj for v in adj[u] if cls[u] != cls[v]})


def expect(n, edges, tile):
    adj = {u: set() for u in range(n)}
    for u, v in edges:
        adj[u].add(v); adj[v].add(u)
    out = [n, len(edges)]
    for t in (0, tile):
        cls, c = [], -1
        for u in range(n):
            join = u > 0 and (t == 0 or u % t) and closed(adj, u) == closed(adj, u - 1)
            c += 0 if join else 1
            cls.append(c)
        out += [c + 1, quotient(adj, cls)]
    ids, cls = {}, []
    for u in range(n):
        cls.append(ids.setdefault(closed(adj, u), len(ids)))
    out += [len(ids), quotient(adj, cls)]
    out.append(sum(len(adj[u]) * (len(adj[u]) - 1) // 2 for u in adj))
    return out


def random_graph(rng):
    # Lift a random base graph by cliques of random width, sometimes shuffled.
    q = rng.randint(1, 12)
    widths = [rng.choice([1, 1, 2, 3, 4]) for _ in range(q)]
    base = [(a, b) for a in range(q) for b in range(a + 1, q) if rng.random() < 0.3]
    start = [0]
    for w in widths: start.append(start[-1] + w)
    n = start[-1]
    edges = set()
    for a in range(q):
        for i in range(start[a], start[a + 1]):
            for j in range(i + 1, start[a + 1]): edges.add((i, j))
    for a, b in base:
        for i in range(start[a], start[a + 1]):
            for j in range(start[b], start[b + 1]): edges.add((i, j))
    perm = list(range(n))
    if rng.random() < 0.3: rng.shuffle(perm)
    return n, sorted({(min(perm[i], perm[j]), max(perm[i], perm[j])) for i, j in edges})


def main():
    exe, trials = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    rng = random.Random(20261130)
    for t in range(trials):
        n, edges = random_graph(rng)
        # Tile 1024 never splits these small graphs, so tile == consecutive here.
        mm = [f"%%MatrixMarket matrix coordinate real symmetric\n{n} {n} {len(edges) + n}\n"]
        mm += [f"{u + 1} {u + 1} 4.0\n" for u in range(n)]           # diagonal is dropped
        mm += [f"{v + 1} {u + 1} {rng.choice([-1.5, 2.0])}\n" for u, v in edges]
        mm.append(f"{1} {n} 0.0\n" if n > 1 and (0, n - 1) not in edges else "")
        if mm[-1]: mm[1] = f"{n} {n} {len(edges) + n + 1}\n"           # explicit zero ignored
        got = list(map(int, subprocess.run([exe], input="".join(mm), capture_output=True,
                                           text=True, check=True).stdout.split(",")))
        want = expect(n, edges, 1024)
        if got[:9] != want:
            print("MISMATCH", t, n, edges, got, want); sys.exit(1)
    print(f"ok: {trials} random lifted graphs")


if __name__ == "__main__":
    main()
