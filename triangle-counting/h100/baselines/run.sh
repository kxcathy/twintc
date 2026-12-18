#!/usr/bin/env bash
# Extra CPU baselines in the same session as our routes (P13; also runs locally).
#   run.sh BENCH BASE_BIN MANIFEST CACHE OUT
# MANIFEST: name,path.sg,gold per line. For every block and graph (order rotated per block):
#   our fixed routes (native, raw_gpu, fast_quotient_cpu, fast_quotient_gpu; 3 rounds after a warm-up),
#   GBBS Shun-Tangwongsan (binary CSR, -rounds 3; its own per-round timer, load excluded),
#   GKTc (METIS input; one run; its "total (/x i/o)" timer: preprocessing + counting, load excluded).
# Every count is checked against GOLD. Env: TC_BLOCKS (5), TC_THREADS (nproc).
set -uo pipefail
bench=$1 bin=$2 manifest=$3 cache=$4 out=$5
blocks=${TC_BLOCKS:-5}; t=${TC_THREADS:-$(nproc)}
export OMP_NUM_THREADS=$t PARLAY_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=${TC_PLACES:-cores} OMP_DYNAMIC=FALSE
mkdir -p "$cache" "$out"
mapfile -t rows < <(grep -v '^\s*$' "$manifest")
for r in "${rows[@]}"; do  # conversions, untimed
  IFS=, read -r g path gold <<< "$r"
  [[ -s $cache/$g.bin ]] || python3 "$(dirname "$0")/convert.py" gbbs "$path" "$cache/$g.bin"
  [[ -s $cache/$g.graph ]] || "$bin/sg2metis" "$path" "$cache/$g.graph"
done
echo "graph,block,rep,threads,arm,route,triangles,ms,build_ms,select_ms,upload_ms,kernel_return_ms,cleanup_ms,bytes,q,e" > "$out/ours.csv"
echo "graph,block,rep,threads,system,ms,triangles" > "$out/extra.csv"
for ((b = 1; b <= blocks; b++)); do
  for ((i = 0; i < ${#rows[@]}; i++)); do
    IFS=, read -r g path gold <<< "${rows[(i + b * 7) % ${#rows[@]}]}"; gold=${gold%$'\r'}
    "$bench" "$g" "$path" "$gold" "$b" 3 native,raw_gpu,fast_quotient_cpu,fast_quotient_gpu >> "$out/ours.csv" || echo "FAILED ours $g $b" >> "$out/failed.txt"
    o=$("$bin/gbbs-tc" -s -b -rounds 3 "$cache/$g.bin" 2>&1)
    tri=$(grep -o "Num triangles = [0-9]*" <<< "$o" | tail -1 | grep -o "[0-9]*$")
    [[ $tri == "$gold" ]] || echo "WRONG gbbs $g $b ($tri)" >> "$out/failed.txt"
    grep -o "### Running Time: [0-9.]*" <<< "$o" | grep -o "[0-9.]*$" | tail -3 | awk -v g="$g" -v b="$b" -v t="$t" -v tri="$tri" '{printf "%s,%s,%d,%s,GBBS,%.6f,%s\n", g, b, NR-1, t, $1*1000, tri}' >> "$out/extra.csv"
    o=$("$bin/gktc" -nthreads="$t" "$cache/$g.graph" 2>&1)
    tri=$(grep -o "#triangles: *[0-9]*" <<< "$o" | grep -o "[0-9]*$")
    [[ $tri == "$gold" ]] || echo "WRONG gktc $g $b ($tri)" >> "$out/failed.txt"
    ms=$(grep "total (/x i/o)" <<< "$o" | grep -o "[0-9.]*s" | tr -d s)
    echo "$g,$b,0,$t,GKTc,$(awk -v s="$ms" 'BEGIN{printf "%.6f", s*1000}'),$tri" >> "$out/extra.csv"
  done
  echo "block $b done"
done
echo "done: $(($(wc -l < "$out/ours.csv") - 1)) ours, $(($(wc -l < "$out/extra.csv") - 1)) baseline rows"
