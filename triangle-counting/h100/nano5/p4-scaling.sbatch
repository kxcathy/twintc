#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -t 30:00
#SBATCH -J tc-p4
# P4 CPU strong scaling (billed while the GPU is held), submitted from nano5/:
#   TC_ACCOUNT=... sbatch -A "$TC_ACCOUNT" -p dev -c 12 p4-scaling.sbatch
# Native and both quotient CPU builds on ldoor, audikw_1 and hugetric-00010
# (fixed in docs/H100-PLAN.md), 1 core up to the allocation, cores bound close.
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p4-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$(dirname "$out")"
cpus=$(nproc)
list=""; for t in 1 2 4 8 16 32 64; do (( t < cpus )) && list+="$t "; done; list+="$cpus"
manifest=$TC_WORK/results/p4-manifest.csv
grep -E "^(${scaling_graphs//,/|})," "$inputs/manifest.csv" > "$manifest"
TC_BLOCKS=7 TC_THREAD_LIST="$list" TC_ARMS=native,quotient_cpu,fast_quotient_cpu \
  "$h100_dir/run.sh" "$bin_dir/h100-bench" "$manifest" "$out" scaling
