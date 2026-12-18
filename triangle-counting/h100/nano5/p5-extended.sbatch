#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -t 60:00
#SBATCH -J tc-p5
# P5 (billed): all 14 H100 candidates (the frozen 8 plus 6 secondary inputs) x the 9 canonical
# arms x 7 fresh processes, with GAP, TriBIT and, if it built, BTC-TC in the same processes.
# Run setup-extra.sh first, then a build-only P1. Submit from nano5/:
#   TC_ACCOUNT=... sbatch -A "$TC_ACCOUNT" -p dev -c 12 p5-extended.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p5-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$(dirname "$out")"
TC_LIST=matrices.txt python3 "$nano5_dir/inputs.py" convert "$inputs" > "$TC_WORK/results/p5-inputs.txt" 2>&1 \
  || { tail -20 "$TC_WORK/results/p5-inputs.txt"; exit 1; }
arms=native,cpu_policy,policy,quotient_cpu,quotient_gpu,compact_gpu,raw_gpu,fast_quotient_cpu,fast_quotient_gpu
btc=(); [[ -x $bin_dir/btc ]] && btc=(--btc "$bin_dir/btc")
python3 "$h100_dir/compare_local.py" "$inputs" "$out" --bench "$bin_dir/h100-bench" --gap "$bin_dir/gap-tc" \
  --tribit "$bin_dir/tribit" ${btc[@]+"${btc[@]}"} --blocks 7 --threads "$(nproc)" --places cores --only "$extended" --arms "$arms"
cp "$TC_WORK/results/p5-inputs.txt" "$out/inputs.txt"
{ hostname; nproc; taskset -cp $$; nvidia-smi --query-gpu=name,pci.bus_id --format=csv; sha256sum "$bin_dir"/*; } > "$out/env.txt" 2>&1
