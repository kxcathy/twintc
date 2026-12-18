#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 45:00
#SBATCH -J tc-p15
# P15 (billed, 1 GPU + 12 cores): device-side contraction (gpu_build.cu) against the host build and
# the uncontracted routes, from pageable and from pre-pinned input, on the ten compressible cohort
# matrices and the 91 broad-set matrices (A + B; msdoor and af_shell1 counted once): 99 graphs,
# 7 fresh processes x 3 rounds. Routes: native, fast_quotient_cpu/gpu, raw_gpu, raw_gpu_pinned,
# gpu_build, gpu_build_pinned. Needs P10's and P13's inputs. Rebuilds h100-bench (fastcheck
# includes gpu_build). Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p15-gpubuild.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p15-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'; } > "$out/env.txt" 2>&1
bash "$nano5_dir/build-node.sh" > "$out/build.txt" 2>&1 || { echo "BUILD FAILED"; tail -30 "$out/build.txt"; exit 1; }
sha256sum "$bin_dir/h100-bench" >> "$out/env.txt"
"$bin_dir/h100-bench" fastcheck 100 > "$out/checks.txt" 2>&1 || { echo "FASTCHECK FAILED"; cat "$out/checks.txt"; exit 1; }
cat "$TC_WORK/cohort-inputs/manifest.csv" > "$out/manifest.csv"
python3 - "$h100_dir" "$inputs" >> "$out/manifest.csv" <<'PY'
import csv, sys
h, d = sys.argv[1], sys.argv[2]
cohort = {l.strip().split("/")[1] for l in open(h + "/baselines/cohort10.txt") if l.strip() and not l.startswith("#")}
R = {r["name"]: r for r in csv.DictReader(open(h + "/broad/inputs.csv"))}
for f in ("broad/matrices-A.txt", "broad/matrices-B.txt"):
    for l in open(h + "/" + f):
        if l.strip() and not l.startswith("#"):
            g = l.strip().split("/")[1]
            if g not in cohort:
                print("%s,%s/%s.sg,%s" % (g, d, g, R[g]["triangles"].strip()))
PY
echo "build and checks: $SECONDS s; graphs: $(wc -l < "$out/manifest.csv")"
TC_BLOCKS=7 TC_THREADS=$(nproc) TC_ARMS=native,fast_quotient_cpu,fast_quotient_gpu,raw_gpu,raw_gpu_pinned,gpu_build,gpu_build_pinned \
  "$h100_dir/run.sh" "$bin_dir/h100-bench" "$out/manifest.csv" "$out/main" main | tail -1
echo "P15 finished in $SECONDS s"
