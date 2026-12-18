#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=4
#SBATCH -c 48
#SBATCH -t 20:00
#SBATCH -J tc-p14
# P14 weak scaling (billed for 4 GPUs: Nano5 grants at most 12 CPUs per GPU; one GPU is used).
# The input at t cores is t disjoint copies of one mesh (TC_REPLICATE=t, built in memory, untimed),
# so the work per core and the twin structure (s, e_q/m) stay fixed while the graph grows.
# Meshes: msdoor and af_shell1 (broad set A). Cores 1, 2, 4, 8, 12, 24, 48 (close binding; 25-48
# on the second socket), 5 fresh processes x 3 rounds. Needs P10's inputs; rebuilds h100-bench.
# Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p14-weak.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p14-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; numactl -H 2>/dev/null; lscpu | grep -E 'Model name|NUMA|Socket'; } > "$out/env.txt" 2>&1
# Uses the h100-bench that P13 built (it includes TC_REPLICATE); grep -c avoids a SIGPIPE under pipefail.
[[ $(grep -c TC_REPLICATE "$bin_dir/h100-bench" || true) -gt 0 ]] || { echo "h100-bench lacks TC_REPLICATE; run P13 first"; exit 1; }
sha256sum "$bin_dir/h100-bench" >> "$out/env.txt"
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE
echo "graph,block,rep,threads,arm,route,triangles,ms,build_ms,select_ms,upload_ms,kernel_return_ms,cleanup_ms,bytes,q,e" > "$out/raw.csv"
for b in 1 2 3 4 5; do
  for t in 1 2 4 8 12 24 48; do
    for g in msdoor af_shell1; do
      gold=$(awk -F, -v g="$g" '$2==g{print $NF}' "$h100_dir/broad/inputs.csv" | tr -d '\r')
      TC_REPLICATE=$t OMP_NUM_THREADS=$t "$bin_dir/h100-bench" "$g" "$inputs/$g.sg" "$gold" "$b" 3 native,fast_quotient_cpu,fast_quotient_gpu >> "$out/raw.csv" \
        || echo "FAILED $g t=$t b=$b" >> "$out/failed.txt"
    done
  done
  echo "block $b done: $SECONDS s"
done
echo "rows: $(($(wc -l < "$out/raw.csv") - 1)); P14 finished in $SECONDS s"
