#!/usr/bin/env bash
# Runs inside the P1 allocation. Argument: output directory.
source "$(dirname "$0")/env.sh"
out=${1:?output directory}
cpus=$(nproc)
{
  date -Is; hostname; echo "nproc: $cpus"; taskset -cp $$
  nvidia-smi --query-gpu=name,pci.bus_id,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max,clocks.max.sm --format=csv
  nvidia-smi topo -m; lscpu; numactl -H 2>/dev/null || true; free -g; nvcc --version | tail -2; "${CXX:-g++}" --version | head -1
} > "$out/hardware.txt" 2>&1
start=$SECONDS
python3 "$nano5_dir/inputs.py" convert "$inputs" > "$out/inputs.txt" 2>&1 || { tail -20 "$out/inputs.txt"; exit 1; }
echo "inputs: $((SECONDS - start)) s"
start=$SECONDS
bash "$nano5_dir/build-node.sh" > "$out/build.txt" 2>&1 || { echo "BUILD FAILED; last lines of $out/build.txt:"; tail -40 "$out/build.txt"; exit 1; }
echo "build: $((SECONDS - start)) s"
"$bin_dir/h100-bench" fixtures | tee "$out/checks.txt"
"$bin_dir/h100-bench" fastcheck 100 | tee -a "$out/checks.txt"
# BTC-TC smoke test on msdoor (one block, all three modes); its result decides whether P5 includes it.
if [[ -x $bin_dir/btc ]]; then
  python3 "$h100_dir/compare_local.py" "$inputs" "$out/btc-smoke" --bench "$bin_dir/h100-bench" --btc "$bin_dir/btc" \
    --blocks 1 --threads "$cpus" --places cores --only msdoor --arms native | grep -E 'FAILED|done' || true
  echo "btc smoke rows: $(($(wc -l < "$out/btc-smoke/btc.csv") - 1)) (9 = all three modes passed)"
  grep -i -E 'error|what' "$out/btc-smoke/btc.log" | head -5 || true
else
  echo "btc: not built (see build.txt)"; grep -A3 'BTC-TC BUILD FAILED\|== btc' "$out/build.txt" | tail -25
fi
# TC_BUILD_ONLY=1: stop after the build and correctness checks (a few minutes) to debug the build cheaply.
if [[ ${TC_BUILD_ONLY:-0} == 1 ]]; then echo "build-only run finished in $SECONDS s"; exit 0; fi
manifest=$out/smoke-manifest.csv
grep -E '^(msdoor|audikw_1),' "$inputs/manifest.csv" > "$manifest"
arms=native,cpu_policy,quotient_cpu,quotient_gpu,compact_gpu,raw_gpu,fast_quotient_cpu,fast_quotient_gpu,policy
TC_BLOCKS=1 TC_THREADS=$cpus TC_ARMS=$arms "$h100_dir/run.sh" "$bin_dir/h100-bench" "$manifest" "$out/interleaved" main
TC_BLOCKS=1 TC_THREADS=$cpus TC_ARMS=$arms TC_SCHEDULE=grouped "$h100_dir/run.sh" "$bin_dir/h100-bench" "$manifest" "$out/grouped" main
python3 "$h100_dir/compare_local.py" "$inputs" "$out/public" --bench "$bin_dir/h100-bench" --gap "$bin_dir/gap-tc" \
  --tribit "$bin_dir/tribit" --blocks 1 --threads "$cpus" --places cores --only msdoor,audikw_1 \
  --arms native,quotient_gpu,fast_quotient_gpu
OMP_NUM_THREADS=$cpus OMP_PLACES=cores OMP_PROC_BIND=close "$bin_dir/buildprof" "$inputs/audikw_1.sg" 3 > "$out/buildprof-audikw_1.txt"
echo "P1 worker finished in $SECONDS s"
