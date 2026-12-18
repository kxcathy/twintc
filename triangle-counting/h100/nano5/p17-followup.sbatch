#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 60:00
#SBATCH -J tc-p17
# P17 (billed, 1 GPU + 12 cores): follow-up experiments, one session.
#  A. Pinned public baseline: BTC-TC with its input CSR page-locked once per
#     process (modes offpin/autopin), next to its pageable modes (off/auto) and our routes in the same
#     processes. The wrapper also times its own upload, so query - upload = BTC-TC with the scalar
#     graph already on the device, its own preprocessing included. Graphs: the ten compressible
#     cohort matrices and the other 30 of set A with m >= 4M (as P16), 5 blocks x 3 rounds.
#  B. Builder ablation: tile size 256..4096 x static/dynamic
#     certification schedule (TC_FASTPACK=0/1), contracted CPU and GPU finish, six cohort graphs,
#     3 blocks x 3 rounds. Every count is still checked against the reference.
#  C. GPU profile: ptxas register/smem report for every kernel (build.txt) and, if
#     the node permits performance counters, Nsight Compute launch/occupancy/throughput sections.
# Inputs: run p17-prep.sh on the login node first (downloads into $TC_WORK/p17-cohort and p17-large;
# this job converts them). Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p17-followup.sbatch
# TC_PARTS (default "A B C") runs a subset; TC_SKIP_BUILD=1 reuses the binaries of an earlier P17 job
# (inputs already converted, so conversion is only checked). Example, after a run that ended in A:
#   TC_PARTS="B C" TC_SKIP_BUILD=1 sbatch -A "$TC_ACCOUNT" -p dev -t 30:00 p17-followup.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
parts=" ${TC_PARTS:-A B C} "
has() { [[ $parts == *" $1 "* ]]; }
out=$TC_WORK/results/p17-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'
  nvidia-smi --query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv; } > "$out/env.txt" 2>&1

# ---- inputs: convert (and check digests) before spending time on builds
cin=$TC_WORK/p17-cohort lin=$TC_WORK/p17-large
TC_REF=inputs.csv TC_LIST=baselines/cohort10.txt python3 "$nano5_dir/inputs.py" convert "$cin" > "$out/convert.txt" 2>&1 \
  && TC_REF=broad/inputs.csv TC_LIST=broad/matrices-A-large.txt python3 "$nano5_dir/inputs.py" convert "$lin" >> "$out/convert.txt" 2>&1 \
  || { echo "CONVERT FAILED (did p17-prep.sh finish?)"; tail "$out/convert.txt"; exit 1; }
[[ $(wc -l < "$cin/manifest.csv") -eq 10 && $(wc -l < "$lin/manifest.csv") -eq 30 ]] || { echo "INPUTS INCOMPLETE"; exit 1; }
echo "inputs: $SECONDS s"

# ---- build: rebuild everything (BTC-TC wrapper changed), then one driver per extra tile size
tiles="256 512 2048 4096"
if [[ ${TC_SKIP_BUILD:-0} == 1 ]]; then
  for f in h100-bench btc $(printf 'h100-bench-t%s ' $tiles); do [[ -x $bin_dir/$f ]] || { echo "TC_SKIP_BUILD: $f missing"; exit 1; }; done
  echo "parts:$parts; reusing binaries" >> "$out/env.txt"; sha256sum "$bin_dir"/* >> "$out/env.txt"
else
bash "$nano5_dir/build-node.sh" > "$out/build.txt" 2>&1 || { echo "BUILD FAILED"; tail -40 "$out/build.txt"; exit 1; }
[[ -x $bin_dir/btc ]] || { echo "BTC-TC missing"; tail -40 "$out/build.txt"; exit 1; }
for t in $tiles; do
  TC_TILE=$t "$h100_dir/build.sh" "$bin_dir/h100-bench-t$t" > "$out/build-t$t.txt" 2>&1 &
done
wait
for t in $tiles; do [[ -x $bin_dir/h100-bench-t$t ]] || { echo "TILE $t BUILD FAILED"; tail -20 "$out/build-t$t.txt"; exit 1; }; done
sha256sum "$bin_dir"/* >> "$out/env.txt"
"$bin_dir/h100-bench" fastcheck 100 > "$out/checks.txt" 2>&1 || { echo "FASTCHECK FAILED"; cat "$out/checks.txt"; exit 1; }
for t in $tiles; do
  "$bin_dir/h100-bench-t$t" fastcheck 30 >> "$out/checks.txt" 2>&1 || { echo "FASTCHECK FAILED (tile $t)"; tail "$out/checks.txt"; exit 1; }
done
# ptxas resource usage (registers, shared memory, spills) of every kernel we launch
front=$repo_dir/triangle-counting/novelty/frontier
for src in "$h100_dir/gpu_build.cu" "$front/hybrid/device.cu" "$front/native-width/device.cu" \
           "$front/native-width/offset-device.cu" "$front/small-transfer/device.cu"; do
  echo "== $src"
  nvcc -O3 -std=c++17 -arch="$TC_GPU_ARCH" -ccbin "${CUDA_HOST_CXX:-g++}" -Xptxas -v -c "$src" -o /dev/null 2>&1 || echo "ptxas report failed"
done > "$out/ptxas.txt"
fi
echo "builds and checks: $SECONDS s"

# ---- A. pinned BTC-TC against our routes (same processes)
if has A; then
arms=native,raw_gpu,raw_gpu_pinned,fast_quotient_cpu,fast_quotient_gpu,gpu_build_pinned,simple_policy
cohort=$(grep -v '^#' "$h100_dir/baselines/cohort10.txt" | sed 's@.*/@@' | paste -sd, -)
large=$(grep -v '^#' "$h100_dir/broad/matrices-A-large.txt" | sed 's@.*/@@' | paste -sd, -)
python3 "$h100_dir/compare_local.py" "$cin" "$out/pinned-cohort" --bench "$bin_dir/h100-bench" \
  --btc "$bin_dir/btc" --btc-modes off,auto,offpin,autopin --blocks 5 --threads "$(nproc)" --places cores \
  --only "$cohort" --arms "$arms" | grep -E 'FAILED|block 5' || true
echo "A cohort done: $SECONDS s"
python3 "$h100_dir/compare_local.py" "$lin" "$out/pinned-large" --bench "$bin_dir/h100-bench" \
  --btc "$bin_dir/btc" --btc-modes off,auto,offpin,autopin --blocks 5 --threads "$(nproc)" --places cores \
  --only "$large" --arms "$arms" | grep -E 'FAILED|block 5' || true
echo "A large done: $SECONDS s"
fi

# ---- B. tile size x certification schedule
if has B; then
abl=msdoor,af_shell1,ldoor,audikw_1,Geo_1438,Serena
grep -E "^($(tr , '|' <<< "$abl"))," "$cin/manifest.csv" > "$out/ablation-manifest.csv" || true
[[ $(wc -l < "$out/ablation-manifest.csv") -eq 6 ]] || { echo "ablation manifest incomplete"; cat "$out/ablation-manifest.csv"; }
for t in 256 512 1024 2048 4096; do
  b=$bin_dir/h100-bench-t$t; [[ $t == 1024 ]] && b=$bin_dir/h100-bench
  for v in 0 1; do
    TC_FASTPACK=$v TC_BLOCKS=3 TC_THREADS=$(nproc) TC_ARMS=fast_quotient_cpu,fast_quotient_gpu \
      "$h100_dir/run.sh" "$b" "$out/ablation-manifest.csv" "$out/ablation/t$t-v$v" main | tail -1
  done
done
echo "B done: $SECONDS s"
fi

# ---- C. Nsight Compute (optional; skipped if counters are not permitted)
if has C; then
ncu_bin=$(command -v ncu || ls -d /usr/local/cuda*/bin/ncu "$(dirname "$(command -v nvcc)")"/ncu 2>/dev/null | head -1 || true)
if [[ -n $ncu_bin && -x $ncu_bin ]]; then
  for g in audikw_1 msdoor; do
    IFS=, read -r name path gold < <(grep "^$g," "$cin/manifest.csv") || { echo "ncu: $g not in manifest"; continue; }
    OMP_NUM_THREADS=$(nproc) OMP_PLACES=cores OMP_PROC_BIND=close timeout 600 "$ncu_bin" --csv --page details \
      --section LaunchStats --section Occupancy --section SpeedOfLight --launch-count 80 \
      "$bin_dir/h100-bench" "$name" "$path" "$gold" 1 1 fast_quotient_gpu,gpu_build_pinned,raw_gpu_pinned \
      > "$out/ncu-$g.csv" 2> "$out/ncu-$g.err" || echo "ncu $g failed (rc $?), see ncu-$g.err"
  done
else
  echo "ncu not found" | tee "$out/ncu-missing.txt"
fi
fi
echo "P17 finished in $SECONDS s"
