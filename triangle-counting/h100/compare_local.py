"""Go/no-go check before spending H100 budget: our routes vs. public counters, locally.

Usage:
  python3 compare_local.py INPUTS_DIR OUT_DIR --bench BIN [--gap TC] [--tribit TRIBIT] [--blocks 3]
                           [--threads 8] [--places '{0},{2},...'] [--arms native,...] [--only a,b]
Defaults match the local i7-12700K (8 P-cores). On Nano5 pass --threads/--places for the
allocated cores (e.g. --places cores) and --only for the frozen cohort.

INPUTS_DIR is a prepare.py output (inputs.csv + Name.sg). For every matrix:
  * our driver, all forced routes, BLOCKS fresh processes x 3 rounds (8 P-cores);
  * GAP tc (pinned 941462c), its own per-trial timer, BLOCKS processes x 3 trials;
  * TriBIT (sm_89 port, adapter from novelty/frontier/hybrid-public/extra-gpu), both
    variants, BLOCKS processes x 3 rounds, from host CSR (converted .sg -> .bin).
Timing boundaries: our driver and the TriBIT adapter start from a resident host CSR and
end with the count on the host. GAP's timer starts from its own resident symmetric CSR
and excludes load. This is a screening comparison; the paper's tables use the full
public protocol.
Writes OUT_DIR/{ours.csv,gap.csv,tribit.csv,summary.csv} and prints the summary.
"""
import argparse
import csv
import os
import re
import statistics as st
import subprocess
from pathlib import Path


PLACES = "{0},{2},{4},{6},{8},{10},{12},{14}"
ARMS = "native,cpu_policy,quotient_cpu,quotient_gpu,compact_gpu,raw_gpu"
ENV = {}


def sg_to_bin(sg, out):
    """GAP .sg (bool directed, int64 arcs, int64 n, int64 offsets, int32 cols) -> TriBIT .bin.
    Standard library only, so it runs on a node python3 without numpy."""
    if out.exists():
        return
    import struct, sys
    from array import array
    assert sys.byteorder == "little"
    with open(str(sg), "rb") as f:
        directed = f.read(1)
        arcs, n = struct.unpack("<qq", f.read(16))
        off = array("q"); off.fromfile(f, n + 1)
        col = f.read(4 * arcs)
    assert directed == b"\x00" and off[-1] == arcs and len(col) == 4 * arcs
    assert off[-1] < 2 ** 31, "offsets do not fit TriBIT's int32"
    with open(str(out), "wb") as f:
        f.write(struct.pack("<QQ", n, arcs))
        array("i", off).tofile(f)
        f.write(col)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs"); ap.add_argument("out")
    ap.add_argument("--bench", required=True); ap.add_argument("--gap"); ap.add_argument("--tribit")
    ap.add_argument("--btc", help="BTC-TC host-CSR wrapper (novelty/frontier/hybrid-gpu-public/btc.cu)")
    ap.add_argument("--btc-modes", default="lower,off,auto",
                    help="BTC-TC wrapper modes (autopin/offpin: input page-locked once per process)")
    ap.add_argument("--gap-variant", action="append", default=[], metavar="NAME=PATH",
                    help="extra GAP tc builds (e.g. relabeling forced on/off), timed like --gap")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--places", default=PLACES)
    ap.add_argument("--arms", default=ARMS)
    ap.add_argument("--only", default="", help="comma-separated matrix names to run (default: all)")
    a = ap.parse_args()
    ENV.update({**os.environ, "OMP_NUM_THREADS": str(a.threads), "OMP_DYNAMIC": "FALSE",
                "OMP_PROC_BIND": "true", "OMP_PLACES": a.places})
    inp, out = Path(a.inputs), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    graphs = list(csv.DictReader(open(inp / "inputs.csv")))
    if a.only:
        keep = set(a.only.split(","))
        graphs = [g for g in graphs if g["name"] in keep]
        assert len(graphs) == len(keep), f"missing inputs: {keep - {g['name'] for g in graphs}}"
    ours = open(out / "ours.csv", "w"); ours.write(
        "graph,block,rep,threads,arm,route,triangles,ms,build_ms,select_ms,upload_ms,kernel_return_ms,cleanup_ms,bytes,q,e\n")
    gap_file, tri_file = open(out / "gap.csv", "w", newline=""), open(out / "tribit.csv", "w", newline="")
    gapf = csv.writer(gap_file); gapf.writerow(["graph", "block", "trial", "ms"])
    trif = csv.writer(tri_file); trif.writerow(["graph", "mode", "block", "round", "ms"])
    btc_file = open(out / "btc.csv", "w", newline="")
    btcf = csv.writer(btc_file); btcf.writerow(["graph", "mode", "block", "round", "ms"])
    # Phase lines the wrappers print after each timed query (absent from older wrapper builds).
    gapv_file = open(out / "gap_variants.csv", "w", newline="")
    gapvf = csv.writer(gapv_file); gapvf.writerow(["graph", "variant", "block", "trial", "ms"])
    gap_variants = [v.split("=", 1) for v in a.gap_variant]
    extra_file = open(out / "public_phases.csv", "w", newline="")
    extraf = csv.writer(extra_file); extraf.writerow(["graph", "counter", "mode", "block", "round", "phase", "ms"])
    for b in range(1, a.blocks + 1):
        for g in graphs[(b - 1) % len(graphs):] + graphs[:(b - 1) % len(graphs)]:
            name, gold, sg = g["name"], g["triangles"], inp / (g["name"] + ".sg")
            r = subprocess.run([a.bench, name, str(sg), gold, str(b), "3", a.arms], env=ENV,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            if r.returncode: print(f"ours FAILED {name}: {r.stderr.strip()[:200]}")
            ours.write(r.stdout); ours.flush()
            if a.gap:
                r = subprocess.run([a.gap, "-n", "3", "-f", str(sg)], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                assert f"{gold} triangles" in r.stdout or "Verification" not in r.stdout
                for t, ms in enumerate(re.findall(r"Trial Time:\s+([\d.]+)", r.stdout)):
                    gapf.writerow([name, b, t, float(ms) * 1000])
            for vname, vpath in gap_variants:
                r = subprocess.run([vpath, "-n", "3", "-f", str(sg)], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                if r.returncode: print(f"gap variant {vname} FAILED {name}: rc={r.returncode}")
                for t, ms in enumerate(re.findall(r"Trial Time:\s+([\d.]+)", r.stdout)):
                    gapvf.writerow([name, vname, b, t, float(ms) * 1000])
            if a.tribit:
                binf = inp / (name + ".bin"); sg_to_bin(sg, binf)
                for mode in ("tribit", "tribit_sorted"):
                    r = subprocess.run([a.tribit, str(binf), mode, gold, "3"], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
                    q = re.findall(r"QUERY (\d+) (\d+) ([\d.]+)", r.stdout)
                    if r.returncode or not q: print(f"tribit FAILED {name} {mode}: rc={r.returncode} {r.stderr.strip()[:200]}")
                    for rnd, cnt, ms in q:
                        if int(rnd) > 0: trif.writerow([name, mode, b, rnd, ms])
                    for rnd, ms in re.findall(r"^PREP (\d+) ([\d.]+)$", r.stdout, re.M):
                        if int(rnd) > 0: extraf.writerow([name, "TriBIT", mode, b, rnd, "host_prep", ms])
            if a.btc:
                # Three frozen BTC-TC configurations; each call is a warm-up (round -1) plus 3 timed queries.
                binf = inp / (name + ".bin"); sg_to_bin(sg, binf)
                for mode in a.btc_modes.split(","):
                    try:
                        r = subprocess.run([a.btc, str(binf), mode], env=ENV, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, universal_newlines=True, timeout=900)
                        out_text, rc = r.stdout, r.returncode
                    except subprocess.TimeoutExpired:
                        out_text, rc = "timeout", -1
                    q = re.findall(r"^RESULT,([a-z]+),(-?\d+),(\d+),([.\d]+)$", out_text, re.M)
                    ok = rc == 0 and [int(x[1]) for x in q] == [-1, 0, 1, 2] and all(x[2] == gold for x in q)
                    with open(out / "btc.log", "a") as log:
                        log.write(f"\n## {name} {mode} block {b} rc={rc}\n{out_text[-4000:]}")
                    if not ok:
                        print(f"btc FAILED {name} {mode}: rc={rc}"); continue
                    for _, rnd, cnt, ms in q:
                        if int(rnd) >= 0: btcf.writerow([name, mode, b, rnd, ms])
                    for _, rnd, ms in re.findall(r"^KERNEL,([a-z]+),(-?\d+),([.\d]+)$", out_text, re.M):
                        if int(rnd) >= 0: extraf.writerow([name, "BTC", mode, b, rnd, "kernel", ms])
                    for _, rnd, ms in re.findall(r"^UPLOAD,([a-z]+),(-?\d+),([.\d]+)$", out_text, re.M):
                        if int(rnd) >= 0: extraf.writerow([name, "BTC", mode, b, rnd, "upload", ms])
            gap_file.flush(); tri_file.flush(); btc_file.flush(); extra_file.flush(); gapv_file.flush()
            print(f"block {b} {name} done", flush=True)
    for f in (ours, gap_file, tri_file, btc_file, extra_file, gapv_file): f.close()
    summarize(out, graphs, a.arms)


def summarize(out, graphs, arms_csv=ARMS):
    med = lambda xs: st.median(xs) if xs else float("nan")
    def by(path, key, val):
        d = {}
        for r in csv.DictReader(open(path)):
            d.setdefault(key(r), []).append(float(r[val]))
        return d
    o = by(out / "ours.csv", lambda r: (r["graph"], r["arm"]), "ms")
    gp = by(out / "gap.csv", lambda r: r["graph"], "ms")
    tb = by(out / "tribit.csv", lambda r: (r["graph"], r["mode"]), "ms")
    arms = arms_csv.split(",")
    rows = []
    for g in graphs:
        n = g["name"]
        mine = {a: med(o.get((n, a), [])) for a in arms}
        pub = {"gap": med(gp.get(n, [])), "tribit": min(med(tb.get((n, m), [])) for m in ("tribit", "tribit_sorted"))}
        best_ours = min(mine, key=mine.get); best_pub = min(pub, key=lambda k: pub[k] if pub[k] == pub[k] else 1e18)
        rows.append({"graph": n, "e_consec/m": f"{int(g['e_consec']) / int(g['m']):.3f}",
                     **{a: f"{mine[a]:.2f}" for a in arms}, **{k: f"{v:.2f}" for k, v in pub.items()},
                     "best_ours": best_ours, "best_public": best_pub,
                     "speedup_vs_public": f"{pub[best_pub] / mine[best_ours]:.2f}",
                     **({"quotient_cpu_vs_native": f"{mine['native'] / mine['quotient_cpu']:.2f}"}
                        if "native" in mine and "quotient_cpu" in mine else {})})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)


if __name__ == "__main__":
    main()
