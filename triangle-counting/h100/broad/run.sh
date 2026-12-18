#!/usr/bin/env bash
# Broad local session (12/03): every census matrix with m >= 1e6 and e_q/m <= 0.8 (A, 72 matrices)
# plus a held-out gate set (B, 19 matrices), same protocol as the canonical session:
# 7 fresh processes x 3 rounds, 8 P-cores, GAP and TriBIT in the same processes.
# Lists: matrices-A.txt, matrices-B.txt (fixed before any timing). Inputs: prepare.py output.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); h100="$here/.."; root="$h100/../.."
scratch="$root/.merge-scratch"; inputs="$scratch/broad-inputs"
rev=$(git -C "$root" rev-parse --short HEAD)
bin="$scratch/bin/h100-bench-$rev"
out="$here/session"
arms=native,raw_gpu,fast_quotient_cpu,fast_quotient_gpu,simple_policy
only=$(grep -hv '^#' "$here/matrices-A.txt" "$here/matrices-B.txt" | cut -d/ -f2 | paste -sd,)
[ -x "$bin" ] || TC_GPU_ARCH=sm_89 "$h100/build.sh" "$bin"
[ ! -d "$out" ] || { echo "$out exists; use a fresh directory" >&2; exit 1; }
envf=$(mktemp)
{ date -Iseconds; hostname; echo "git: $(git -C "$root" rev-parse HEAD)"; echo "arms: $arms"
  echo "blocks: 7 rounds: 3 threads: 8 OMP_PLACES: {0},{2},...,{14}"
  sha256sum "$bin" "$scratch/gapbs/tc" "$scratch/tribit/build/tribit"
  lscpu | grep -E 'Model name|^CPU\(s\)|MHz'; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
  echo "load at start: $(cut -d' ' -f1-3 /proc/loadavg)"; } > "$envf"
python3 "$h100/compare_local.py" "$inputs" "$out" --bench "$bin" --gap "$scratch/gapbs/tc" \
  --tribit "$scratch/tribit/build/tribit" --blocks 7 --threads 8 --arms "$arms" --only "$only"
{ cat "$envf"; echo "load at end: $(cut -d' ' -f1-3 /proc/loadavg)"; date -Iseconds; } > "$out/env.txt"
cp "$inputs/inputs.csv" "$here/inputs.csv"
echo "done: $(wc -l < "$out/ours.csv") ours rows"
