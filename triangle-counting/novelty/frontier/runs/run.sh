#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base="$here/../.."
build=${RUN_BUILD:-/tmp/tc-run-bounds}
mkdir -p "$build"
case "$1" in
build)
    sed '/^int main(/,$d' "$base/../experiment/count.cpp" > "$build/count-kernel.hpp"
    sed -n '/^#include <cstdio>/,/^Graph ranked_csr(/{ /^Graph ranked_csr(/!p; }' "$base/validation/large.cpp" > "$build/reader-body.hpp"
    printf '%s\n' '#include "count-kernel.hpp"' '#include "reader-body.hpp"' > "$build/matrix-reader.hpp"
    sed '/^int main(/,$d' "$base/quotient/quotient.cpp" > "$build/quotient-helpers.hpp"
    sed -n '/^Input relabel(/,/^\/\/ Stable counting sort/{ /^\/\/ Stable counting sort/!p; }' "$base/validation/order.cpp" > "$build/relabel.hpp"
    sed '/^void verify_partition(/,$d' "$base/local/local.cpp" > "$build/local-helpers.hpp"
    sed '/^void check_membership(/,$d' "$base/repair/repair.cpp" | sed "s|../hash/hash.cpp|$base/hash/hash.cpp|" > "$build/repair-kernel.hpp"
    g++ -O3 -std=c++17 -march=native -fopenmp -iquote "$build" "$here/bench.cpp" -o "$build/bench";;
bench)
    shift
    export OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=${TC_PLACES:-'{0},{2},{4},{6},{8},{10},{12},{14}'}
    if [[ -v RUN_FEATURES ]]; then echo graph,perm,duplicate,lift,id_work,deg_work,interval_classes; else echo graph,perm,seed,rep,workers,method,triangles,total_ms; fi
    for item in "$@"; do
       graph=${item%:*}
       for perm in ${TC_PERMS:-0}; do
         for seed in ${TC_SEEDS:-183 1327 4409}; do
          flock /tmp/tc-novel-timing.lock "$build/bench" "${TC_CACHE:-/tmp/tc-ntu-inputs}/$graph.mtx" "$graph" "${item##*:}" "$perm" "$seed" "${TC_REPS:-3}" "${TC_THREADS:-8}"
         done
       done
    done;;
esac
