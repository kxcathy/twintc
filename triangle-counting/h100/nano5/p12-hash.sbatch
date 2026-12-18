#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH -t 30:00
#SBATCH -J tc-p12
# P12 (billed, 1 GPU + 12 cores; CPU work only): consecutive build vs exact twin hashing on the
# H100 node, on the 31 matrices of broad set A with m >= 4M stored symmetric. In each of 5 fresh
# processes per graph: our builder (h100-bench fast_quotient_cpu, build_ms) and the parallel
# G-SCIS-style hash discovery (novelty/hash/paired.cpp, all its methods), 12 threads each.
# Needs P10's inputs and binaries. Submit from nano5/:  sbatch -A "$TC_ACCOUNT" -p dev p12-hash.sbatch
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
out=$TC_WORK/results/p12-$(date -u +%Y%m%dT%H%M%SZ)
cache=$TC_WORK/hash-mtx
mkdir -p "$out" "$cache"
{ hostname; nproc; taskset -cp $$; lscpu | grep -E 'Model name|NUMA'; } > "$out/env.txt" 2>&1
TC_PAIR_BUILD=$TC_WORK/hash-build bash "$repo_dir/triangle-counting/novelty/hash/paired.sh" build > "$out/build.txt" 2>&1 \
  || { echo "BUILD FAILED"; tail -30 "$out/build.txt"; exit 1; }
sha256sum "$TC_WORK/hash-build/paired" "$bin_dir/h100-bench" >> "$out/env.txt"
graphs=$(python3 - "$h100_dir" <<'EOF'
import csv, sys
h = sys.argv[1]
A = [l.strip().split("/")[1] for l in open(h + "/broad/matrices-A.txt") if l.strip() and not l.startswith("#")]
R = {r["name"]: r for r in csv.DictReader(open(h + "/broad/inputs.csv"))}
print(" ".join(g for g in A if int(R[g]["m"]) >= 4000000))
EOF
)
# Pattern-only symmetric .mtx without the diagonal or explicit zeros (as canonical/run.sh does);
# general-storage matrices are skipped.
list=()
for g in $graphs; do
  head=$( (tar -xzOf "$inputs/$g.tar.gz" "$g/$g.mtx" 2>/dev/null || true) | head -1)
  [[ $head == *symmetric* ]] || { echo "skip $g ($head)" >> "$out/skipped.txt"; continue; }
  if [[ ! -f $cache/$g.mtx ]]; then
    tar -xzOf "$inputs/$g.tar.gz" "$g/$g.mtx" | awk '/^%/{next} !d{d=1;n=$1;next} $1!=$2 && (NF<3 || $3+0!=0){print $1, $2}' > "$cache/$g.body"
    { echo "%%MatrixMarket matrix coordinate pattern symmetric"; n=$( (tar -xzOf "$inputs/$g.tar.gz" "$g/$g.mtx" 2>/dev/null || true) | awk '!/^%/{print $1; exit}'); echo "$n $n $(wc -l < "$cache/$g.body")"; cat "$cache/$g.body"; } > "$cache/$g.mtx"
    rm "$cache/$g.body"
  fi
  list+=("$g")
done
echo "graphs: ${#list[@]}; prepared in $SECONDS s"
export OMP_NUM_THREADS=$(nproc) OMP_PLACES=cores OMP_PROC_BIND=close
echo "graph,perm,threads,seed,rep,method,classes,edges,triangles,discovery_ms,total_ms" > "$out/hash.csv"
echo "graph,block,rep,threads,arm,route,triangles,ms,build_ms,select_ms,upload_ms,kernel_return_ms,cleanup_ms,bytes,q,e" > "$out/ours.csv"
for block in 1 2 3 4 5; do
  for g in "${list[@]}"; do
    gold=$(awk -F, -v g="$g" '$2==g{print $NF}' "$h100_dir/broad/inputs.csv")
    "$TC_WORK/hash-build/paired" "$cache/$g.mtx" "$g" "$gold" "$(nproc)" "$block" 0 >> "$out/hash.csv" || echo "FAILED hash $g" >> "$out/failed.txt"
    "$bin_dir/h100-bench" "$g" "$inputs/$g.sg" "$gold" "$block" 3 fast_quotient_cpu >> "$out/ours.csv" || echo "FAILED ours $g" >> "$out/failed.txt"
  done
  echo "block $block done: $SECONDS s"
done
echo "P12 finished in $SECONDS s"
