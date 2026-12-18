#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${TC_PAIR_BUILD:-/tmp/tc-ntu-table-paired}
cache=${TC_CACHE:-/tmp/tc-ntu-inputs}
mkdir -p "$build"
case "$1" in
build)
    TC_LOCAL_BUILD="$build" "$here/../local/run.sh" build
    sed '/^int main(/,$d' "$here/../local/local.cpp" > "$build/local-helpers.hpp"
    g++ -O3 -march=native -std=c++17 -fopenmp -I"$build" "$here/paired.cpp" -o "$build/paired";;
bench)
    export OMP_PLACES=${TC_PLACES:-'{0},{2},{4},{6},{8},{10},{12},{14}'} OMP_PROC_BIND=close
    shift
    echo graph,perm,threads,seed,rep,method,classes,edges,triangles,discovery_ms,total_ms
    for item in "$@"; do
      name=${item%:*};gold=${item##*:}
      for perm in ${TC_PERMS:-0}; do
        for seed in ${TC_SEEDS:-183 1327 4409}; do
            flock /tmp/tc-novel-timing.lock "$build/paired" "$cache/$name.mtx" "$name" "$gold" 8 "$seed" "$perm"
        done
      done
    done;;
*) exit 2;;
esac
