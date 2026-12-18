#!/usr/bin/env bash
# P1 smoke test (billed): one GPU, TC_CPUS cores, about 20 minutes (includes converting the cohort).
#   TC_ACCOUNT=... bash p1-smoke.sh
#   TC_ACCOUNT=... TC_BUILD_ONLY=1 bash p1-smoke.sh   # build + checks only, a few minutes
# Records the hardware and the wallet before and after, builds on the node,
# runs the correctness checks and times two graphs with every arm and the
# public counters, under both arm schedules.
source "$(dirname "$0")/env.sh"
need_account
cpus=${TC_CPUS:-12}  # Nano5 dev: at most 12 CPUs per GPU
out=$TC_WORK/results/p1-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
if command -v wallet >/dev/null; then wallet "$TC_ACCOUNT" > "$out/wallet-before.txt" 2>&1 || true; fi
TC_BUILD_ONLY=${TC_BUILD_ONLY:-0} srun --export=ALL -A "$TC_ACCOUNT" -p "$TC_PARTITION" -N1 -n1 -c "$cpus" --gpus-per-node=1 -t 40:00 \
  bash "$nano5_dir/p1-worker.sh" "$out" 2>&1 | tee "$out/log.txt"
if command -v wallet >/dev/null; then wallet "$TC_ACCOUNT" > "$out/wallet-after.txt" 2>&1 || true; fi
echo "results in $out"
