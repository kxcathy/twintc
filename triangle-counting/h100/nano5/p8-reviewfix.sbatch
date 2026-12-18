#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 60:00
#SBATCH -J tc-p8
# P8 (billed, 1 GPU + 12 cores): measurements asked for by the 12/03 mock review.
#  1. main grid on all 14 graphs: native (route recorded), native_noreuse (the suffix path without
#     its consecutive-row reuse), both contracted routes and raw GPU, with GAP, TriBIT and BTC-TC
#     in the same processes; TriBIT host preparation and BTC-TC kernel times are recorded too;
#  2. cold single queries: a fresh process per call, no warm-up, CUDA context created beforehand.
# Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p8-reviewfix.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p8-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'; } > "$out/env.txt" 2>&1
bash "$nano5_dir/build-node.sh" > "$out/build.txt" 2>&1 || { echo "BUILD FAILED"; tail -40 "$out/build.txt"; exit 1; }
[[ -x $bin_dir/btc ]] || { echo "BTC-TC did not build"; grep -A5 '== btc' "$out/build.txt"; exit 1; }
sha256sum "$bin_dir"/* >> "$out/env.txt"
"$bin_dir/h100-bench" fastcheck 100 > "$out/checks.txt" 2>&1 || { echo "FASTCHECK FAILED"; cat "$out/checks.txt"; exit 1; }
echo "build and checks: $SECONDS s"

arms=native,native_noreuse,fast_quotient_cpu,fast_quotient_gpu,raw_gpu
python3 "$h100_dir/compare_local.py" "$inputs" "$out/main" --bench "$bin_dir/h100-bench" --gap "$bin_dir/gap-tc" \
  --tribit "$bin_dir/tribit" --btc "$bin_dir/btc" --blocks 7 --threads "$(nproc)" --places cores \
  --only "$extended" --arms "$arms" | grep -E 'FAILED|block 7' || true
echo "main rows: $(($(wc -l < "$out/main/ours.csv") - 1)) (expected 1470); $SECONDS s"

# Cold single queries: 5 fresh processes per graph and route, one timed call each.
export OMP_NUM_THREADS=$(nproc) OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE TC_COLD=1
echo 'graph,block,rep,threads,arm,route,triangles,ms,build_ms,select_ms,upload_ms,kernel_return_ms,cleanup_ms,bytes,q,e' > "$out/cold.csv"
while IFS=, read -r g path gold; do
  for rep in 1 2 3 4 5; do
    for a in native fast_quotient_cpu fast_quotient_gpu raw_gpu; do
      "$bin_dir/h100-bench" "$g" "$path" "$gold" "$rep" 1 "$a" >> "$out/cold.csv" || echo "$g,$a,$rep,FAILED" >> "$out/cold-failures.txt"
    done
  done
done < <(grep -E "^(${extended//,/|})," "$inputs/manifest.csv")
echo "cold rows: $(($(wc -l < "$out/cold.csv") - 1)) (expected 280); P8 finished in $SECONDS s"
