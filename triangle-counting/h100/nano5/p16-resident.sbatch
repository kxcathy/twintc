#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 45:00
#SBATCH -J tc-p16
# P16 (billed, 1 GPU + 12 cores): the graph already resident on the GPU. In the same processes as
# BTC-TC (three configurations; its KERNEL time excludes its preprocessing), time our device-side
# contraction from pinned input; its build_ms + kernel_return_ms is the device-resident cost
# (quotient built from the scalar CSR on the device, then counted). Also raw_gpu_pinned (its
# kernel_return_ms is the scalar GPU kernel) and fast_quotient_gpu, native. Graphs: the ten
# compressible cohort matrices and the 32 of set A with m >= 4M (msdoor, af_shell1 once), 5 blocks.
# Uses the h100-bench built by P15. Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p16-resident.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p16-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'; } > "$out/env.txt" 2>&1
[[ $(grep -c gpu_build_pinned "$bin_dir/h100-bench" || true) -gt 0 ]] || { echo "h100-bench lacks gpu_build; run P15 first"; exit 1; }
sha256sum "$bin_dir/h100-bench" "$bin_dir/btc" >> "$out/env.txt"
arms=native,fast_quotient_gpu,raw_gpu_pinned,gpu_build_pinned
cohort=$(grep -v '^#' "$h100_dir/baselines/cohort10.txt" | sed 's@.*/@@' | paste -sd, -)
large=$(python3 - "$h100_dir" <<'PY'
import csv, sys
h = sys.argv[1]
c = {l.strip().split("/")[1] for l in open(h + "/baselines/cohort10.txt") if l.strip() and not l.startswith("#")}
R = {r["name"]: r for r in csv.DictReader(open(h + "/broad/inputs.csv"))}
A = [l.strip().split("/")[1] for l in open(h + "/broad/matrices-A.txt") if l.strip() and not l.startswith("#")]
print(",".join(g for g in A if int(R[g]["m"]) >= 4000000 and g not in c))
PY
)
python3 "$h100_dir/compare_local.py" "$TC_WORK/cohort-inputs" "$out/cohort" --bench "$bin_dir/h100-bench" --btc "$bin_dir/btc" \
  --blocks 5 --threads "$(nproc)" --places cores --only "$cohort" --arms "$arms" | grep -E 'FAILED|block 5' || true
echo "cohort done: $SECONDS s"
python3 "$h100_dir/compare_local.py" "$inputs" "$out/large" --bench "$bin_dir/h100-bench" --btc "$bin_dir/btc" \
  --blocks 5 --threads "$(nproc)" --places cores --only "$large" --arms "$arms" | grep -E 'FAILED|block 5' || true
echo "P16 finished in $SECONDS s"
