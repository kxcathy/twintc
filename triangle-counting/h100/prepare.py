"""Download, census, convert and reference-count SuiteSparse inputs for the H100 runs.

Usage:
  python3 prepare.py MATRICES.txt OUTDIR [--gap /path/to/gap/tc] [--census /path/to/census]

MATRICES.txt holds one Group/Name per line (# comments allowed). For each matrix:
  1. download https://sparse.tamu.edu/MM/Group/Name.tar.gz into OUTDIR (skipped if present);
  2. run the census tool (consecutive/tile/global twin contraction) on the .mtx;
  3. convert to Name.sg (+ METIS Name.graph) with novelty/frontier/stiffness/prepare.cpp,
     which checks the shape and nonzero count against the catalogue;
  4. count triangles with the pinned GAP tc binary as an independent reference.
Writes OUTDIR/inputs.csv (metadata + census + digests + gold) and OUTDIR/manifest.csv
(name,path,gold) for run.sh. Re-running skips finished matrices.
"""
import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
front = here.parent / "novelty" / "frontier"
stats_path = here.parent / "census" / "ssstats.csv"
FIELDS = ["group", "name", "kind", "n", "m", "q_consec", "e_consec", "q_tile", "e_tile", "q_global",
          "e_global", "wedge", "wedge_consec", "archive_sha256", "sg_sha256", "triangles"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def symmetric_view(mtx):
    """The converter reads symmetric storage only. Some pattern-symmetric SuiteSparse matrices are
    stored as 'general' (or complex 'Hermitian'), with explicit zeros that make the nonzero pattern slightly unsymmetric.
    Rewrite those in place as the symmetrized nonzero pattern (as the census reads them): the
    union of nonzero off-diagonal entries as undirected edges, plus the nonzero diagonal. Returns
    (edges, expected full nonzero count for the converter), or None if the file was symmetric."""
    with open(str(mtx), "rb") as f:
        head = f.readline()
    if b"general" not in head and b"hermitian" not in head.lower():
        return None
    pattern = b"pattern" in head
    tmp = Path(str(mtx) + ".sym")
    with open(str(mtx), "rb") as src:
        src.readline()
        line = src.readline()
        while line.startswith(b"%"):
            line = src.readline()
        n = int(line.split()[0])
        edges, diag = set(), []
        for line in src:
            p = line.split()
            if len(p) < 2 or (not pattern and all(float(x) == 0.0 for x in p[2:])):
                continue
            u, v = int(p[0]), int(p[1])
            if u == v:
                diag.append(u)
            else:
                edges.add(max(u, v) * (n + 1) + min(u, v))
    with open(str(tmp), "wb") as dst:
        dst.write(b"%%MatrixMarket matrix coordinate pattern symmetric\n")
        dst.write(b"%d %d %d\n" % (n, n, len(edges) + len(diag)))
        dst.writelines(b"%d %d\n" % (k // (n + 1), k % (n + 1)) for k in sorted(edges))
        dst.writelines(b"%d %d\n" % (i, i) for i in diag)
    tmp.replace(mtx)
    return len(edges), 2 * len(edges) + len(diag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrices"); ap.add_argument("out")
    # GAP tc pinned at sbeamer/gapbs 941462c (build: git clone; git checkout 941462c; make tc).
    # /tmp copies do not survive a reboot, so prefer the git-ignored .merge-scratch build.
    gap_default = next((p for p in (os.environ.get("TC_GAP"), here.parent.parent / ".merge-scratch/gapbs/tc",
                                    "/tmp/ft-tc-gap/tc") if p and Path(p).exists()), "tc")
    ap.add_argument("--gap", default=str(gap_default))
    ap.add_argument("--census", default=None, help="census binary (built if omitted)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    catalog = {f"{r[0]}/{r[1]}": r for r in list(csv.reader(open(stats_path)))[2:]}
    wanted = [l.split("#")[0].strip() for l in open(a.matrices)]
    wanted = [w for w in wanted if w]
    converter = out / "prepare-sg"
    if not converter.exists():
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", front / "stiffness" / "prepare.cpp", "-o", converter],
                       check=True)
    census = Path(a.census) if a.census else out / "census"
    if not census.exists():
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-march=native", here.parent / "census" / "census.cpp",
                        "-o", census], check=True)
    done = {}
    info = out / "inputs.csv"
    if info.exists():
        done = {r["name"]: r for r in csv.DictReader(open(info))}
    rows = []
    for m in wanted:
        group, name = m.split("/")
        if name in done:
            rows.append(done[name]); continue
        meta = catalog[m]
        archive = out / f"{name}.tar.gz"
        if not archive.exists():
            subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "3600",
                            f"https://sparse.tamu.edu/MM/{m}.tar.gz", "-o", archive], check=True)
        with tempfile.TemporaryDirectory(dir=out) as tmp, tarfile.open(archive) as tar:
            mtx = Path(tmp) / "matrix.mtx"
            with tar.extractfile(f"{name}/{name}.mtx") as src, mtx.open("wb") as dst:
                while chunk := src.read(1 << 22):
                    dst.write(chunk)
            with mtx.open("rb") as f:
                cen = subprocess.run([census], stdin=f, capture_output=True, text=True, check=True).stdout.strip().split(",")
            sym = symmetric_view(mtx)
            if sym and sym[0] != int(cen[1]):
                raise SystemExit(f"{name}: symmetrized edges {sym[0]} differ from the census m={cen[1]}")
            subprocess.run([converter, mtx, out / name, meta[2], str(sym[1]) if sym else meta[4]], check=True,
                           stdout=subprocess.DEVNULL)
        sg = out / f"{name}.sg"
        run = subprocess.check_output([a.gap, "-a", "-n", "1", "-f", sg], text=True,
                                      env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8")})
        gold = re.search(r"(\d+) triangles", run).group(1)
        row = dict(zip(FIELDS, [group, name, meta[11], *cen, sha256(archive), sha256(sg), gold]))
        rows.append(row)
        print(f"prepared {m}: n={cen[0]} m={cen[1]} e_consec/m={int(cen[3]) / max(int(cen[1]), 1):.3f} triangles={gold}",
              flush=True)
        with info.open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
    with info.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
    with (out / "manifest.csv").open("w") as f:
        for r in rows:
            f.write(f"{r['name']},{(out / (r['name'] + '.sg')).resolve()},{r['triangles']}\n")
    print(f"wrote {info} and {out / 'manifest.csv'} ({len(rows)} matrices)")


if __name__ == "__main__":
    sys.exit(main())
