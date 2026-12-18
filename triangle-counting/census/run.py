"""SuiteSparse applicability census for consecutive true-twin contraction.

Population: every square, pattern-symmetric matrix in the SuiteSparse catalogue
(ssstats.csv) with at most --max-nnz stored nonzeros. Each archive is streamed
from sparse.tamu.edu through tar into census.cpp; nothing is kept on disk.
Locally cached archives (--cache dirs) are used first. Output rows append to
the CSV, so an interrupted run resumes where it stopped.

Usage: python3 run.py ssstats.csv census_exe out.csv [--max-nnz N] [--jobs J] [--cache DIR ...]
"""
import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FIELDS = ["group", "name", "kind", "n", "m", "q_consec", "e_consec", "q_tile", "e_tile",
          "q_global", "e_global", "wedge", "wedge_consec", "status"]


def population(stats, max_nnz):
    rows = list(csv.reader(open(stats)))[2:]
    return [r for r in rows if r[2] == r[3] and float(r[9]) == 1.0 and int(r[4]) <= max_nnz]


def one(r, exe, caches):
    group, name = r[0], r[1]
    member = f"{name}/{name}.mtx"
    local = next((c / f"{name}.tar.gz" for c in caches if (c / f"{name}.tar.gz").is_file()), None)
    if local:
        src = f"cat {local!s}"
    else:
        src = f"curl -fsSL --retry 3 --max-time 1800 https://sparse.tamu.edu/MM/{group}/{name}.tar.gz"
    cmd = f"set -o pipefail; {src} | tar -xzOf - {member} | {exe}"
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    base = [group, name, r[11]]
    if p.returncode != 0 or not p.stdout.strip():
        return base + [""] * 10 + [f"fail rc={p.returncode} {p.stderr.strip()[:80]}"]
    return base + p.stdout.strip().split(",") + ["ok"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stats"); ap.add_argument("exe"); ap.add_argument("out")
    ap.add_argument("--max-nnz", type=float, default=2e7)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--cache", nargs="*", default=[])
    ap.add_argument("--local-only", action="store_true", help="skip matrices not in --cache")
    a = ap.parse_args()
    pop = population(a.stats, a.max_nnz)
    if a.local_only:
        pop = [r for r in pop if any((Path(c) / f"{r[1]}.tar.gz").is_file() for c in a.cache)]
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(r["group"], r["name"]) for r in csv.DictReader(open(out)) if r["status"] == "ok"}
    todo = [r for r in pop if (r[0], r[1]) not in done]
    # Small matrices first so partial results already cover most of the population.
    todo.sort(key=lambda r: int(r[4]))
    caches = [Path(c) for c in a.cache]
    print(f"population {len(pop)}, done {len(done)}, todo {len(todo)}", file=sys.stderr)
    new = not out.exists()
    with open(out, "a", newline="", buffering=1) as f:
        w = csv.writer(f)
        if new: w.writerow(FIELDS)
        with ThreadPoolExecutor(a.jobs) as ex:
            for k, row in enumerate(ex.map(lambda r: one(r, a.exe, caches), todo), 1):
                w.writerow(row)
                if k % 50 == 0: print(f"{k}/{len(todo)}", file=sys.stderr)


if __name__ == "__main__":
    main()
