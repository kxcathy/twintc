#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=4
#SBATCH -c 48
#SBATCH -t 30:00
#SBATCH -J tc-p6
# P6 CPU strong scaling to 48 cores (billed for 4 GPUs: Nano5 grants at most 12 CPUs per GPU;
# only the first visible GPU is used, by the fast_quotient_gpu arm). Submit from nano5/:
#   TC_ACCOUNT=... sbatch -A "$TC_ACCOUNT" -p dev p6-scaling48.sbatch
# Three compressible graphs (ldoor, audikw_1 = largest compressible, Serena) and the
# incompressible control hugetric-00010; 1..48 cores, cores bound close, 7 fresh processes.
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p6-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$(dirname "$out")"
cpus=$(nproc)
list=""; for t in 1 2 4 8 12 16 24 32; do (( t < cpus )) && list+="$t "; done; list+="$cpus"
manifest=$TC_WORK/results/p6-manifest.csv
grep -E "^(ldoor|audikw_1|Serena|hugetric-00010)," "$inputs/manifest.csv" > "$manifest"
TC_BLOCKS=7 TC_THREAD_LIST="$list" TC_ARMS=native,quotient_cpu,fast_quotient_cpu,fast_quotient_gpu \
  "$h100_dir/run.sh" "$bin_dir/h100-bench" "$manifest" "$out" scaling
# Where the 48 cores landed (sockets / NUMA nodes) decides how to read the curve.
{ hostname; echo "nproc: $cpus"; taskset -cp $$; numactl --show 2>/dev/null; numactl -H 2>/dev/null; lscpu | grep -E 'NUMA|Socket'; } > "$out/placement.txt" 2>&1
cp "$manifest" "$out/"
