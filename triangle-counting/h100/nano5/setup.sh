#!/usr/bin/env bash
# P2 on the Nano5 login node (no GPU, not billed): fetch and build the public
# counters' sources, then download the frozen cohort.
# Downloads: SuiteSparse archives 1.5 GB (8 matrices), GAP and TriBIT/CCCL
# sources (~0.3 GB). The P1 job converts the archives (3.3 GB).
source "$(dirname "$0")/env.sh"
mkdir -p "$TC_WORK/src" "$bin_dir" "$inputs"
cd "$TC_WORK/src"
# GAP reference counter, pinned (CPU-only; no -march=native in its Makefile).
if [[ ! -d gapbs/.git ]]; then git clone https://github.com/sbeamer/gapbs gapbs; fi
git -C gapbs checkout --detach 941462c
make -C gapbs tc CXX="${CXX:-g++}"
cp gapbs/tc "$bin_dir/gap-tc"
# TriBIT sources at the registered commits (built for sm_90 on the compute node in P1).
if [[ ! -d tribit/.git ]]; then git clone https://github.com/sixt99/TriBIT tribit; fi
git -C tribit checkout --detach ec747b7d2116200452180c55868cb85620085cb6
if [[ ! -d cccl/.git ]]; then git clone --depth 1 --branch v3.3.0 https://github.com/NVIDIA/cccl cccl; fi
[[ $(git -C cccl rev-parse HEAD) == 09094af138841ef521de1adbbdd18ab8b3dad47b ]]
# Cohort archives only. Conversion runs inside the P1 job (inputs.py convert), so
# no counting or conversion happens on the login node. Reference counts come from
# the committed ../inputs.csv (GAP gold, prepared locally).
python3 "$nano5_dir/inputs.py" fetch "$inputs"
