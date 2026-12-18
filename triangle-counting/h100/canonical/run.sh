#!/usr/bin/env bash
# Canonical local session (12/02): frozen 8-graph cohort, every in-house arm plus GAP and
# TriBIT, 7 fresh processes, in one interleaved session; then the FEM hash-grouping control.
# All comparisons in the paper's local tables come from this one session.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); h100="$here/.."; root="$h100/../.."
scratch="$root/.merge-scratch"; inputs="$scratch/h100-inputs"
rev=$(git -C "$root" rev-parse --short HEAD)
bin="$scratch/bin/h100-bench-$rev"
out="$here/session"
arms=native,cpu_policy,policy,quotient_cpu,quotient_gpu,compact_gpu,raw_gpu,fast_quotient_cpu,fast_quotient_gpu
cohort=msdoor,af_shell1,ldoor,audikw_1,Geo_1438,Serena,hugetric-00010,nd12k
if [ ! -d "$out" ]; then
[ -x "$bin" ] || TC_GPU_ARCH=sm_89 "$h100/build.sh" "$bin"
envf=$(mktemp)
{ date -Iseconds; hostname; echo "git: $(git -C "$root" rev-parse HEAD)"; echo "arms: $arms"; echo "cohort: $cohort"
  echo "blocks: 7 rounds: 3 threads: 8 OMP_PLACES: {0},{2},...,{14}"
  sha256sum "$bin" "$scratch/gapbs/tc" "$scratch/tribit/build/tribit"
  lscpu | grep -E 'Model name|^CPU\(s\)|MHz'; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
  echo "load at start: $(cut -d' ' -f1-3 /proc/loadavg)"; } > "$envf"
python3 "$h100/compare_local.py" "$inputs" "$out" --bench "$bin" --gap "$scratch/gapbs/tc" \
  --tribit "$scratch/tribit/build/tribit" --blocks 7 --threads 8 --arms "$arms" --only "$cohort"
{ cat "$envf"; echo "load at end: $(cut -d' ' -f1-3 /proc/loadavg)"; date -Iseconds; } > "$out/env.txt"
fi

# FEM hash-grouping control (M3): direct, consecutive (scan2), hash table, sorted hash, cap32
# on the same resident-CSR boundary; perm 1 relabels vertices randomly (consecutive should lose).
cache="$scratch/hash-fem-inputs"; mkdir -p "$cache"
for g in msdoor af_shell1 ldoor audikw_1; do
  # The reader takes symmetric pattern matrices without self-loops: drop values and the
  # diagonal and explicit zeros (as stiffness/prepare.cpp does for the gold counts), and
  # rewrite the entry count.
  if [ ! -f "$cache/$g.mtx" ]; then
    tar -xzOf "$inputs/$g.tar.gz" "$g/$g.mtx" | awk '/^%/{next} !d{d=1;n=$1;next} $1!=$2 && (NF<3 || $3+0!=0){print $1, $2}' > "$cache/$g.body"
    { echo "%%MatrixMarket matrix coordinate pattern symmetric"; n=$(awk '!/^%/{print $1; exit}' < <(tar -xzOf "$inputs/$g.tar.gz" "$g/$g.mtx"))
      echo "$n $n $(wc -l < "$cache/$g.body")"; cat "$cache/$g.body"; } > "$cache/$g.mtx"; rm "$cache/$g.body"
  fi
done
novel="$h100/../novelty/hash"
TC_PAIR_BUILD="$scratch/hash-build" "$novel/paired.sh" build
gold() { python3 -c "import csv,sys;print(next(r['triangles'] for r in csv.DictReader(open('$h100/inputs.csv')) if r['name']==sys.argv[1]))" "$1"; }
args=(); for g in msdoor af_shell1 ldoor audikw_1; do args+=("$g:$(gold $g)"); done
TC_PAIR_BUILD="$scratch/hash-build" TC_CACHE="$cache" TC_PERMS="0 1" "$novel/paired.sh" bench "${args[@]}" > "$here/hash-fem.csv"
echo "done: $(wc -l < "$out/ours.csv") ours rows, $(wc -l < "$here/hash-fem.csv") hash rows"
