#!/usr/bin/env bash
# Run the forced-route grid from a manifest (name,path,gold per line; gold 0 = use first arm).
#
#   run.sh BIN MANIFEST OUTDIR main      # all arms at TC_THREADS workers
#   run.sh BIN MANIFEST OUTDIR scaling   # CPU arms over TC_THREAD_LIST
#
# Each block starts a fresh process per graph, rotating graph order, like the
# earlier studies. OUTDIR must not exist. Settings (env):
#   TC_BLOCKS=7  TC_ROUNDS=3  TC_THREADS=8  TC_THREAD_LIST="1 2 4 8 16 32"
#   TC_ARMS (comma list; default depends on mode)
#   TC_PLACES  OpenMP places; default OMP_PLACES=cores with OMP_PROC_BIND=close
#   TC_LOCK    optional flock path to serialize against other timing jobs
set -euo pipefail
bin=$(realpath "${1:?binary}")
manifest=$(realpath "${2:?manifest}")
out=${3:?new output directory}
mode=${4:-main}
blocks=${TC_BLOCKS:-7}
rounds=${TC_ROUNDS:-3}
mkdir -p "$(dirname "$out")"
mkdir "$out"
case $mode in
  main)    arms=${TC_ARMS:-native,cpu_policy,quotient_cpu,quotient_gpu,compact_gpu,raw_gpu}; teams=${TC_THREADS:-8};;
  scaling) arms=${TC_ARMS:-native,quotient_cpu}; teams=${TC_THREAD_LIST:-1 2 4 8 16 32};;
  *) echo "mode must be main or scaling" >&2; exit 2;;
esac
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=close
export OMP_PLACES=${TC_PLACES:-cores}
if [[ -n ${TC_LOCK:-} ]]; then exec 9>"$TC_LOCK"; flock -x 9; fi

{   # record the environment next to the data
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "mode: $mode arms: $arms teams: $teams"
  echo "blocks: $blocks rounds: $rounds OMP_PLACES: $OMP_PLACES"
  echo "binary sha256: $(sha256sum "$bin" | cut -d' ' -f1)"
  echo "git: $(git -C "$(dirname "$0")" rev-parse HEAD 2>/dev/null || echo none)"
  lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|NUMA node' || true
  nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv 2>/dev/null || echo "no GPU"
  nvcc --version 2>/dev/null | tail -1 || true
} > "$out/env.txt"

echo 'graph,block,rep,threads,arm,route,triangles,ms,build_ms,select_ms,upload_ms,kernel_return_ms,cleanup_ms,bytes,q,e' > "$out/raw.csv"
mapfile -t rows < <(grep -v '^\s*$' "$manifest")
for ((b = 1; b <= blocks; b++)); do
  for t in $teams; do
    for ((i = 0; i < ${#rows[@]}; i++)); do
      IFS=, read -r g path gold <<< "${rows[(i + b - 1) % ${#rows[@]}]}"
      OMP_NUM_THREADS=$t "$bin" "$g" "$path" "$gold" "$b" "$rounds" "$arms" >> "$out/raw.csv" \
        || echo "$g,$b,$t,FAILED" >> "$out/failures.txt"
    done
  done
done
echo "done: $(($(wc -l < "$out/raw.csv") - 1)) rows in $out/raw.csv"
