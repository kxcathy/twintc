#!/usr/bin/env bash
# R2 (desktop, i7-12700K + RTX 4060 Ti): the H100 P15 session on a second platform.
# Question: does the placement threshold (device build iff e_q/m >= 0.08
# on the H100) and the gate carry over to another GPU, CPU and PCIe link?
# Routes: native (Reuse), fast_quotient_cpu/gpu (C-CPU, C-GPU), raw_gpu (Raw), raw_gpu_pinned (Raw-P),
# gpu_build (C-Dev from pageable), gpu_build_pinned (C-Dev); same arms as P15.
# Graphs: the ten compressible evaluation matrices ($scratch/h100-inputs) and the 91 broad-set
# matrices A + B ($scratch/broad-inputs; msdoor and af_shell1 counted once): 99 graphs.
# Protocol: 7 fresh processes x 3 rounds, 8 P-cores, graph order rotated per process (run.sh).
# Every count is checked against the reference. Run on an otherwise idle machine:
#   bash triangle-counting/h100/broad/desktop-gpubuild.sh
# Output: broad/desktop-gpubuild-session/ (commit it as is). TC_BLOCKS=1 for a quick dry run
# into another directory: TC_OUT=/tmp/r2-dry TC_BLOCKS=1 bash ...
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); h100="$here/.."; root="$h100/../.."
scratch="$root/.merge-scratch"
rev=$(git -C "$root" rev-parse --short HEAD)
bin="$scratch/bin/h100-bench-$rev"
out=${TC_OUT:-$here/desktop-gpubuild-session}
[ ! -e "$out" ] || { echo "$out exists; use a fresh directory" >&2; exit 1; }
[ -x "$bin" ] || TC_GPU_ARCH=sm_89 "$h100/build.sh" "$bin"
"$bin" fixtures > /dev/null && "$bin" fastcheck 100 > /dev/null || { echo "fixtures/fastcheck failed" >&2; exit 1; }
manifest=$(mktemp)
python3 - "$h100" "$scratch" > "$manifest" <<'PY'
import csv, sys
h, s = sys.argv[1], sys.argv[2]
names = lambda f: [l.strip().split("/")[1] for l in open(h + "/" + f) if l.strip() and not l.startswith("#")]
cohort = names("baselines/cohort10.txt")
gold = {r["name"]: r["triangles"].strip() for r in csv.DictReader(open(h + "/inputs.csv"))}
gold_b = {r["name"]: r["triangles"].strip() for r in csv.DictReader(open(h + "/broad/inputs.csv"))}
for g in cohort:
    print("%s,%s/h100-inputs/%s.sg,%s" % (g, s, g, gold[g]))
for g in names("broad/matrices-A.txt") + names("broad/matrices-B.txt"):
    if g not in cohort:
        print("%s,%s/broad-inputs/%s.sg,%s" % (g, s, g, gold_b[g]))
PY
while IFS=, read -r g path gold; do [ -s "$path" ] || { echo "missing input $path" >&2; exit 1; }; done < "$manifest"
echo "graphs: $(wc -l < "$manifest")"
TC_BLOCKS=${TC_BLOCKS:-7} TC_THREADS=8 TC_PLACES="{0},{2},{4},{6},{8},{10},{12},{14}" \
TC_ARMS=native,fast_quotient_cpu,fast_quotient_gpu,raw_gpu,raw_gpu_pinned,gpu_build,gpu_build_pinned \
  "$h100/run.sh" "$bin" "$manifest" "$out" main
cp "$manifest" "$out/manifest.csv"
sed -i "s/^host: .*/host: desktop/" "$out/env.txt"   # the public repository keeps no hostnames
sed -i "s@$root@REPO@g" "$out/manifest.csv"
{ echo "load at end: $(cut -d' ' -f1-3 /proc/loadavg)"
  nvidia-smi --query-gpu=name,pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current --format=csv; } >> "$out/env.txt"
[ ! -s "$out/failures.txt" ] || { echo "FAILURES:"; cat "$out/failures.txt"; }
echo "R2 done: $out"
