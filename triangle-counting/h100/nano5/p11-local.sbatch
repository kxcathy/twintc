#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 40:00
#SBATCH -J tc-p11
# P11 (billed, 1 GPU + 12 cores; CPU work only): per-vertex triangle counts (h100/local.cpp) on the
# broad set (A + B, 91 matrices), scalar (atomics), scalar (per-thread counters) and quotient,
# 5 fresh processes x 3 rounds, graph order rotated per process. Needs P10's converted inputs.
# Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p11-local.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p11-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'; } > "$out/env.txt" 2>&1
TC_MAIN=local.cpp bash "$h100_dir/build.sh" "$bin_dir/local" > "$out/build.txt" 2>&1 || { echo "BUILD FAILED"; tail -30 "$out/build.txt"; exit 1; }
sha256sum "$bin_dir/local" >> "$out/env.txt"
"$bin_dir/local" check 200 > "$out/check.txt" 2>&1 || { echo "CHECK FAILED"; cat "$out/check.txt"; exit 1; }
export OMP_NUM_THREADS=$(nproc) OMP_PLACES=cores OMP_PROC_BIND=close
awk -F, 'NR>1{print $2","d"/"$2".sg,"$NF}' d="$inputs" "$h100_dir/broad/inputs.csv" > "$out/manifest.csv"
echo "graph,block,rep,threads,arm,ms,build_ms,count_ms,expand_ms,triangles" > "$out/local.csv"
mapfile -t rows < "$out/manifest.csv"
N=${#rows[@]}
for block in 1 2 3 4 5; do
  for ((i = 0; i < N; ++i)); do
    IFS=, read -r g path gold <<< "${rows[$(( (i + block * 17) % N ))]}"
    "$bin_dir/local" "$g" "$path" "$gold" "$block" 3 >> "$out/local.csv" || echo "FAILED $g block $block" | tee -a "$out/failed.txt"
  done
  echo "block $block done: $SECONDS s"
done
echo "rows: $(($(wc -l < "$out/local.csv") - 1)); P11 finished in $SECONDS s"
