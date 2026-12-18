#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 90:00
#SBATCH -J tc-p9
# P9 (billed, 1 GPU + 12 cores): one H100 session with everything the second mock review asked
# for, so the paper's H100 table comes from a single session.
#  1. all 14 graphs x 13 routes (the 9 canonical ones, simple_policy, native_noreuse,
#     raw_gpu_pinned, oriented_gpu) with GAP (stock, relabeling forced on, forced off),
#     TriBIT and BTC-TC in the same processes, 7 blocks x 3 rounds;
#  2. order sensitivity: natural, degree, RCM and random orders of all 14 graphs (CPU only).
# Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p9-headline.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p9-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'; } > "$out/env.txt" 2>&1
bash "$nano5_dir/build-node.sh" > "$out/build.txt" 2>&1 || { echo "BUILD FAILED"; tail -40 "$out/build.txt"; exit 1; }
[[ -x $bin_dir/btc ]] || { echo "BTC-TC did not build"; exit 1; }
# GAP with its relabeling heuristic replaced by a constant (Hybrid() in src/tc.cc).
gapv=()
for mode in on off; do
  d=$TC_WORK/src/gapbs-relabel-$mode
  rm -rf "$d"; cp -r "$TC_WORK/src/gapbs" "$d"
  if [[ $mode == on ]]; then val=true; else val=false; fi
  sed -i "s/if (WorthRelabelling(g))/if ($val)/" "$d/src/tc.cc"
  if grep -q "if ($val)" "$d/src/tc.cc" && make -C "$d" clean tc CXX="${CXX:-g++}" >> "$out/build.txt" 2>&1; then
    cp "$d/tc" "$bin_dir/gap-tc-relabel-$mode"; gapv+=(--gap-variant "relabel_$mode=$bin_dir/gap-tc-relabel-$mode")
  else
    echo "GAP relabel-$mode variant not built (pattern missing or build failed)"
  fi
done
"${CXX:-g++}" -O3 -std=c++17 -march=native "$h100_dir/reorder.cpp" -o "$bin_dir/reorder" >> "$out/build.txt" 2>&1
sha256sum "$bin_dir"/* >> "$out/env.txt"
"$bin_dir/h100-bench" fastcheck 100 > "$out/checks.txt" 2>&1 || { echo "FASTCHECK FAILED"; cat "$out/checks.txt"; exit 1; }
echo "build and checks: $SECONDS s"

arms=native,cpu_policy,policy,quotient_cpu,quotient_gpu,compact_gpu,raw_gpu,fast_quotient_cpu,fast_quotient_gpu,simple_policy,native_noreuse,raw_gpu_pinned,oriented_gpu
python3 "$h100_dir/compare_local.py" "$inputs" "$out/main" --bench "$bin_dir/h100-bench" --gap "$bin_dir/gap-tc" \
  ${gapv[@]+"${gapv[@]}"} --tribit "$bin_dir/tribit" --btc "$bin_dir/btc" --blocks 7 --threads "$(nproc)" \
  --places cores --only "$extended" --arms "$arms" | grep -E 'FAILED|block 7' || true
echo "main rows: $(($(wc -l < "$out/main/ours.csv") - 1)) (expected 3822); $SECONDS s"

echo 'graph,order,n,m,q,e_q' > "$out/orders.csv"
while IFS=, read -r g path gold; do
  "$bin_dir/reorder" "$path" "$g" >> "$out/orders.csv" || echo "reorder FAILED on $g"
done < <(grep -E "^(${extended//,/|})," "$inputs/manifest.csv")
echo "order rows: $(($(wc -l < "$out/orders.csv") - 1)) (expected 56); P9 finished in $SECONDS s"
