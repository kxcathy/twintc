#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 60:00
#SBATCH -J tc-p18
# P18 (billed, 1 GPU + 12 cores): the P15 session on an H200 node (partition normal2), as a third
# platform for the placement threshold (H100 P15: device build iff e_q/m >= 0.08) and the gate.
# Same 99 graphs (ten compressible cohort matrices + the 91 of A + B; msdoor and af_shell1 once),
# same routes, 7 fresh processes x 3 rounds. Binaries are built on this node into $TC_WORK/bin-h200
# (-march=native; the H100 binaries are left alone). Every count is checked against the reference.
# Inputs: p17-prep.sh (cohort) and p18-prep.sh (broad) on the login node first.
# Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p normal2 p18-h200.sbatch
export TC_BIN=${TC_BIN:-/work/$USER/tc-h100/bin-h200}
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p18-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out" "$bin_dir"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'
  nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv; } > "$out/env.txt" 2>&1
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q H200 || { echo "NOT AN H200 NODE"; cat "$out/env.txt"; exit 1; }

cin=$TC_WORK/p17-cohort bin_in=$TC_WORK/p18-broad
TC_REF=inputs.csv TC_LIST=baselines/cohort10.txt python3 "$nano5_dir/inputs.py" convert "$cin" > "$out/convert.txt" 2>&1 \
  && TC_REF=broad/inputs.csv TC_LIST=broad/matrices.txt python3 "$nano5_dir/inputs.py" convert "$bin_in" >> "$out/convert.txt" 2>&1 \
  || { echo "CONVERT FAILED (did p17-prep.sh and p18-prep.sh finish?)"; tail "$out/convert.txt"; exit 1; }
cat "$cin/manifest.csv" > "$out/manifest.csv"
cohort_re=$(cut -d, -f1 "$cin/manifest.csv" | paste -sd'|' -)
grep -v -E "^($cohort_re)," "$bin_in/manifest.csv" >> "$out/manifest.csv"
[[ $(wc -l < "$out/manifest.csv") -eq 99 ]] || { echo "MANIFEST HAS $(wc -l < "$out/manifest.csv") GRAPHS, EXPECTED 99"; exit 1; }
echo "inputs: $SECONDS s"

"$h100_dir/build.sh" "$bin_dir/h100-bench" > "$out/build.txt" 2>&1 || { echo "BUILD FAILED"; tail -40 "$out/build.txt"; exit 1; }
sha256sum "$bin_dir/h100-bench" >> "$out/env.txt"
"$bin_dir/h100-bench" fastcheck 100 > "$out/checks.txt" 2>&1 || { echo "FASTCHECK FAILED"; cat "$out/checks.txt"; exit 1; }
echo "build and checks: $SECONDS s"

TC_BLOCKS=7 TC_THREADS=$(nproc) TC_ARMS=native,fast_quotient_cpu,fast_quotient_gpu,raw_gpu,raw_gpu_pinned,gpu_build,gpu_build_pinned \
  "$h100_dir/run.sh" "$bin_dir/h100-bench" "$out/manifest.csv" "$out/main" main | tail -1
[[ ! -s $out/main/failures.txt ]] || { echo "FAILURES:"; cat "$out/main/failures.txt"; }
echo "P18 finished in $SECONDS s"
