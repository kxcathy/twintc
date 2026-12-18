#!/usr/bin/env python3
# Python 3.6 compatible: the Nano5 node's python3 rejected the walrus operator.
"""inputs.py fetch|convert OUTDIR
fetch   (login node, network only): download the frozen cohort's SuiteSparse archives
        and check their SHA-256 against ../inputs.csv.
convert (inside a job; CPU work): convert each archive to .sg, check the .sg SHA-256,
        and write OUTDIR/inputs.csv and OUTDIR/manifest.csv from the committed
        reference counts, so neither GAP nor the census runs on the login node."""
import csv, hashlib, os, shutil, subprocess, sys, tarfile, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

h100 = Path(__file__).resolve().parent.parent
if len(sys.argv) != 3 or sys.argv[1] not in ("fetch", "convert"):
    sys.exit(__doc__)
mode, out = sys.argv[1], Path(sys.argv[2]).resolve()
# TC_REF: reference table in h100/ (default inputs.csv; broad/inputs.csv for P10).
ref = {r["name"]: r for r in csv.DictReader(open(str(h100 / os.environ.get("TC_REF", "inputs.csv"))))}
# TC_LIST picks the matrix list in h100/ (default cohort.txt; matrices.txt = all 14 candidates;
# broad/matrices.txt = the P10 broad set).
names = [l.split("#")[0].strip().split("/")[-1] for l in open(h100 / os.environ.get("TC_LIST", "cohort.txt"))]
names = [n for n in names if n]
out.mkdir(parents=True, exist_ok=True)

def digest(p):
    h = hashlib.sha256()
    with open(str(p), "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

if mode == "fetch":
    for n in names:
        p, part = out / f"{n}.tar.gz", out / f"{n}.tar.gz.part"
        if not p.exists():
            subprocess.run(["curl", "-fLsS", "--retry", "3", "-o", str(part),
                            f"https://sparse.tamu.edu/MM/{ref[n]['group']}/{n}.tar.gz"], check=True)
            part.rename(p)
        if digest(p) != ref[n]["archive_sha256"]:
            sys.exit(f"archive digest differs for {n}: delete {p} and fetch again")
        print("ok", p, flush=True)
    sys.exit(0)
catalog = {f"{r[0]}/{r[1]}": r for r in list(csv.reader(open(h100.parent / "census/ssstats.csv")))[2:]}
tool = out / "prepare-sg"
if not tool.exists():
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3",
                    str(h100.parent / "novelty/frontier/stiffness/prepare.cpp"), "-o", str(tool)], check=True)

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

def convert(n):
    sg = out / f"{n}.sg"
    if not sg.exists():
        meta = catalog[f"{ref[n]['group']}/{n}"]
        with tempfile.TemporaryDirectory(dir=str(out)) as tmp, tarfile.open(str(out / f"{n}.tar.gz")) as tar:
            mtx = Path(tmp) / "m.mtx"
            with tar.extractfile(f"{n}/{n}.mtx") as s, mtx.open("wb") as d:
                shutil.copyfileobj(s, d, 1 << 22)
            sym = symmetric_view(mtx)
            if sym and sym[0] != int(ref[n]["m"]):
                raise SystemExit("{}: symmetrized edges {} differ from m={}".format(n, sym[0], ref[n]["m"]))
            subprocess.run([str(tool), str(mtx), str(Path(tmp) / n), meta[2], str(sym[1]) if sym else meta[4]],
                           check=True, stdout=subprocess.DEVNULL)
            (Path(tmp) / f"{n}.sg").rename(sg)
    if digest(sg) != ref[n]["sg_sha256"]:
        raise SystemExit(f"converted digest differs for {n}")
    print("ready", sg, flush=True)

# One converter process per matrix (the converter is single-threaded).
with ThreadPoolExecutor(max_workers=min(len(names), os.cpu_count() or 1)) as pool:
    list(pool.map(convert, names))
with (out / "inputs.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, list(ref[names[0]]))
    w.writeheader()
    w.writerows(ref[n] for n in names)
(out / "manifest.csv").write_text("".join(f"{n},{out / (n + '.sg')},{ref[n]['triangles']}\n" for n in names))
print("wrote", out / "inputs.csv", "and", out / "manifest.csv")
