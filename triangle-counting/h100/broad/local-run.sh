#!/usr/bin/env bash
# Per-vertex triangle counts (local.cpp) on the broad set A, the 19 held-out B matrices and the
# 14 evaluation matrices: scalar (atomics), scalar (per-thread counters) and quotient, on 8 P-cores,
# 5 fresh processes x 3 rounds, graph order rotated per process. Every call checks sum = 3 x gold,
# and each process checks that all three arms agree vertex by vertex.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); h100="$here/.."; root="$h100/../.."
scratch="$root/.merge-scratch"
rev=$(git -C "$root" rev-parse --short HEAD)
bin="$scratch/bin/local-$rev"
out="$here/local-session"
[ -x "$bin" ] || TC_MAIN=local.cpp TC_GPU_ARCH=sm_89 "$h100/build.sh" "$bin"
[ ! -d "$out" ] || { echo "$out exists; use a fresh directory" >&2; exit 1; }
mkdir -p "$out"
"$bin" check 200 > "$out/check.txt"
export OMP_NUM_THREADS=8 OMP_PLACES="{0},{2},{4},{6},{8},{10},{12},{14}" OMP_PROC_BIND=close
# name,path,gold for every graph
{ awk -F, 'NR>1{print $2","d"/"$2".sg,"$NF}' d="$scratch/broad-inputs" "$here/inputs.csv"
  awk -F, 'NR>1{print $2","d"/"$2".sg,"$NF}' d="$scratch/h100-inputs" "$h100/inputs.csv"; } > "$out/manifest.csv"
{ date -Iseconds; hostname; echo "git: $(git -C "$root" rev-parse HEAD)"; sha256sum "$bin"
  echo "blocks: 5 rounds: 3 threads: 8"; echo "load at start: $(cut -d' ' -f1-3 /proc/loadavg)"; } > "$out/env.txt"
echo "graph,block,rep,threads,arm,ms,build_ms,count_ms,expand_ms,triangles" > "$out/local.csv"
mapfile -t rows < "$out/manifest.csv"
N=${#rows[@]}
for block in 1 2 3 4 5; do
  for ((i = 0; i < N; ++i)); do
    IFS=, read -r g path gold <<< "${rows[$(( (i + block * 17) % N ))]}"
    "$bin" "$g" "$path" "$gold" "$block" 3 >> "$out/local.csv" || echo "FAILED $g block $block" | tee -a "$out/failed.txt"
  done
  echo "block $block done"
done
echo "load at end: $(cut -d' ' -f1-3 /proc/loadavg)" >> "$out/env.txt"
echo "done: $(($(wc -l < "$out/local.csv") - 1)) rows"
