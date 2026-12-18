#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 90:00
#SBATCH -J tc-p10
# P10 (billed, 1 GPU + 12 cores): the broad local session (h100/broad/) on the H100 node.
#   A: every census matrix with m >= 1e6 and e_q/m <= 0.8 (72); B: held-out gate set (19).
#   Routes: native, raw_gpu, fast_quotient_cpu/gpu, simple_policy (Rule), raw_gpu_pinned;
#   GAP, TriBIT and BTC-TC in the same processes; 7 blocks x 3 rounds.
# Before submitting (login node, not billed):
#   TC_REF=broad/inputs.csv TC_LIST=broad/matrices.txt bash setup.sh && TC_REF=broad/inputs.csv TC_LIST=broad/matrices.txt bash setup-extra.sh
# Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p10-broad.sbatch
# TC_SET=A or TC_SET=B runs one half (to fit a shorter partition limit); default both.
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p10-${TC_SET:-AB}-$(date -u +%Y%m%dT%H%M%SZ)
binputs=$inputs   # setup.sh with TC_LIST=broad/matrices.txt fetches the broad archives here
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'; } > "$out/env.txt" 2>&1
[[ -x $bin_dir/h100-bench && -x $bin_dir/btc ]] || bash "$nano5_dir/build-node.sh" > "$out/build.txt" 2>&1 \
  || { echo "BUILD FAILED"; tail -40 "$out/build.txt"; exit 1; }
sha256sum "$bin_dir"/* >> "$out/env.txt"
"$bin_dir/h100-bench" fastcheck 100 > "$out/checks.txt" 2>&1 || { echo "FASTCHECK FAILED"; cat "$out/checks.txt"; exit 1; }
TC_REF=broad/inputs.csv TC_LIST=broad/matrices.txt python3 "$nano5_dir/inputs.py" convert "$binputs" > "$out/convert.txt" 2>&1 \
  || { echo "CONVERT FAILED"; tail "$out/convert.txt"; exit 1; }
echo "build, checks and conversion: $SECONDS s"
case ${TC_SET:-AB} in
  A) lists=$h100_dir/broad/matrices-A.txt ;;
  B) lists=$h100_dir/broad/matrices-B.txt ;;
  *) lists="$h100_dir/broad/matrices-A.txt $h100_dir/broad/matrices-B.txt" ;;
esac
only=$(grep -hv '^#' $lists | sed 's@.*/@@' | paste -sd, -)
arms=native,raw_gpu,fast_quotient_cpu,fast_quotient_gpu,simple_policy,raw_gpu_pinned
python3 "$h100_dir/compare_local.py" "$binputs" "$out/main" --bench "$bin_dir/h100-bench" --gap "$bin_dir/gap-tc" \
  --tribit "$bin_dir/tribit" --btc "$bin_dir/btc" --blocks 7 --threads "$(nproc)" \
  --places cores --only "$only" --arms "$arms" | grep -E 'FAILED|block 7' || true
echo "main rows: $(($(wc -l < "$out/main/ours.csv") - 1)); P10 finished in $SECONDS s"
