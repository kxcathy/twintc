#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -t 45:00
#SBATCH -J tc-p3
# P3 main grid (billed), submitted from nano5/ so the env.sh path below resolves:
#   TC_ACCOUNT=... sbatch -A "$TC_ACCOUNT" -p dev -c 12 p3-main.sbatch
# Frozen cohort x every arm x 7 fresh processes, plus GAP and TriBIT, at all allocated cores.
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p3-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$(dirname "$out")"
# Same arms as the local canonical session (../canonical/run.sh), so the two platforms compare directly.
arms=native,cpu_policy,policy,quotient_cpu,quotient_gpu,compact_gpu,raw_gpu,fast_quotient_cpu,fast_quotient_gpu
python3 "$h100_dir/compare_local.py" "$inputs" "$out" --bench "$bin_dir/h100-bench" --gap "$bin_dir/gap-tc" \
  --tribit "$bin_dir/tribit" --blocks 7 --threads "$(nproc)" --places cores --only "$cohort" --arms "$arms"
{ hostname; nproc; taskset -cp $$; nvidia-smi --query-gpu=name,pci.bus_id --format=csv; sha256sum "$bin_dir"/*; } > "$out/env.txt" 2>&1
