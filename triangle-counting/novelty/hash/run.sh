#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${Q_BUILD:-/tmp/tc-quotient-build}
cache=${TC_CACHE:-/tmp/tc-ntu-inputs}
case "${1:-}" in
build)
    "$here/../quotient/run.sh" build
    g++ -Wall -Wextra -std=c++17 -march=native -O3 -fopenmp -I"$build" "$here/hash.cpp" -o "$build/table";;
check) "$build/table" check;;
bench)
    export OMP_PLACES=${TC_PLACES:-'{0},{2},{4},{6},{8},{10},{12},{14}'} OMP_PROC_BIND=close
    echo graph,workers,rep,mode,classes,edges,triangles,discovery_ms,form_ms,count_ms,total_ms
    for pair in coPapersCiteseer:872040567 coPapersDBLP:444095058 private-cycle-join:11186176 ca-HepPh:3358499 web-Google:13391903; do
        name=${pair%:*}
        "$build/table" "$cache/$name.mtx" "$name" "${pair#*:}" 8 "${TC_REPS:-5}"
    done;;
*) exit 2;;
esac
