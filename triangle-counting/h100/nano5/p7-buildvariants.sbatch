#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 50:00
#SBATCH -J tc-p7
# P7 (billed, 1 GPU + 12 cores): rebuild, verify and profile the fastpack builder variants
# (fastpack::variant bits: 1 dynamic certification schedule, 2 vector twin test, 4 emit arena),
# then time the post-hoc simple_policy arm against the 9 canonical arms on all 14 graphs.
# Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p7-buildvariants.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p7-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'; } > "$out/env.txt" 2>&1
bash "$nano5_dir/build-node.sh" > "$out/build.txt" 2>&1 || { echo "BUILD FAILED"; tail -40 "$out/build.txt"; exit 1; }
sha256sum "$bin_dir"/* >> "$out/env.txt"
# Correctness: every variant must reproduce hybrid::pack bit for bit on the random lifted graphs.
for v in 0 2 7; do
  echo "variant $v" >> "$out/checks.txt"
  TC_FASTPACK=$v "$bin_dir/h100-bench" fastcheck 200 >> "$out/checks.txt" 2>&1 || { echo "FASTCHECK FAILED for variant $v"; cat "$out/checks.txt"; exit 1; }
done
cat "$out/checks.txt"
# Phase profile of all 8 variants (also checked against hybrid::pack every round).
for g in msdoor ldoor audikw_1 Serena Hook_1498 hugetric-00010; do
  for t in 1 4 12; do
    OMP_NUM_THREADS=$t OMP_PLACES=cores OMP_PROC_BIND=close TC_VARIANTS=0,1,2,3,4,5,6,7 \
      "$bin_dir/buildprof" "$inputs/$g.sg" 5 | sed "s/^/$g,/" | grep -v '^[^,]*,round' >> "$out/variants.csv" \
      || { echo "buildprof FAILED on $g at $t threads"; exit 1; }
  done
  echo "$g done"
done
sed -i '1i graph,round,variant,threads,stream_ms,pack_ms,cert_ms,emit_ms,scatter_ms' "$out/variants.csv"
echo "P7 finished: $(($(wc -l < "$out/variants.csv") - 1)) rows (expected 720)"

# simple_policy (bench.cpp) in the same processes as the 9 canonical arms, all 14 graphs, 7 blocks.
arms=native,cpu_policy,policy,quotient_cpu,quotient_gpu,compact_gpu,raw_gpu,fast_quotient_cpu,fast_quotient_gpu,simple_policy
python3 "$h100_dir/compare_local.py" "$inputs" "$out/selector" --bench "$bin_dir/h100-bench" \
  --blocks 7 --threads "$(nproc)" --places cores --only "$extended" --arms "$arms" | grep -E 'FAILED|block 7' || true
echo "selector rows: $(($(wc -l < "$out/selector/ours.csv") - 1)) (expected 2940)"
