#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 60:00
#SBATCH -J tc-p13
# P13 (billed, 1 GPU + 12 cores): the extra CPU baselines GBBS (Shun-Tangwongsan) and GKTc in the
# same processes as our fixed routes, on the ten compressible cohort matrices and the 72 of broad
# set A (msdoor and af_shell1 are in both; 80 graphs), 5 blocks. LOTUS has no public code.
# Before submitting (login node, not billed):
#   bash ../baselines/fetch.sh "$TC_WORK/src"
#   TC_LIST=baselines/cohort10.txt python3 inputs.py fetch "$TC_WORK/cohort-inputs"
# Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p13-baselines.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p13-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'; } > "$out/env.txt" 2>&1
bash "$nano5_dir/build-node.sh" > "$out/build.txt" 2>&1 || { echo "BUILD FAILED"; tail -40 "$out/build.txt"; exit 1; }
bash "$h100_dir/baselines/build.sh" "$TC_WORK/src" "$bin_dir" >> "$out/build.txt" 2>&1 || { echo "BASELINE BUILD FAILED"; tail -40 "$out/build.txt"; exit 1; }
sha256sum "$bin_dir/h100-bench" "$bin_dir/gbbs-tc" "$bin_dir/gktc" >> "$out/env.txt"
TC_LIST=baselines/cohort10.txt python3 "$nano5_dir/inputs.py" convert "$TC_WORK/cohort-inputs" > "$out/convert.txt" 2>&1 \
  || { echo "CONVERT FAILED"; tail "$out/convert.txt"; exit 1; }
cat "$TC_WORK/cohort-inputs/manifest.csv" > "$out/manifest.csv"
python3 - "$h100_dir" "$inputs" >> "$out/manifest.csv" <<'PY'
import csv, sys
h, d = sys.argv[1], sys.argv[2]
cohort = {l.strip().split("/")[1] for l in open(h + "/baselines/cohort10.txt") if l.strip() and not l.startswith("#")}
A = [l.strip().split("/")[1] for l in open(h + "/broad/matrices-A.txt") if l.strip() and not l.startswith("#")]
R = {r["name"]: r for r in csv.DictReader(open(h + "/broad/inputs.csv"))}
for g in A:
    if g not in cohort:
        print("%s,%s/%s.sg,%s" % (g, d, g, R[g]["triangles"]))
PY
echo "build and conversion: $SECONDS s; graphs: $(wc -l < "$out/manifest.csv")"
TC_BLOCKS=5 bash "$h100_dir/baselines/run.sh" "$bin_dir/h100-bench" "$bin_dir" "$out/manifest.csv" "$TC_WORK/baseline-cache" "$out" | grep -E "block|done"
echo "P13 finished in $SECONDS s"
