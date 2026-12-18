#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${TRIBIT_SOURCE:-/tmp/tc-hybrid-tribit-src}
cccl=${TRIBIT_CCCL:-/tmp/tc-hybrid-tribit-cccl}
out=${TRIBIT_BUILD:-/tmp/tc-hybrid-tribit-build}
if [[ ! -d "$src/.git" ]]; then
  git clone https://github.com/sixt99/TriBIT "$src"
  git -C "$src" checkout --detach ec747b7d2116200452180c55868cb85620085cb6
fi
if [[ ! -d "$cccl/.git" ]]; then git clone --depth 1 --branch v3.3.0 https://github.com/NVIDIA/cccl "$cccl"; fi
[[ $(git -C "$src" rev-parse HEAD) == ec747b7d2116200452180c55868cb85620085cb6 ]]
[[ $(git -C "$cccl" rev-parse HEAD) == 09094af138841ef521de1adbbdd18ab8b3dad47b ]]
mkdir -p "$out"
python3 "$here/adapt-tribit.py" "$src/src/single_gpu/tribit.cu" "$out/tribit-upstream.cuh"
nvcc -O3 -lineinfo -arch=sm_89 -ccbin g++-13 -std=c++20 --extended-lambda --expt-relaxed-constexpr -Xcompiler=-fopenmp -I"$out" -I"$cccl/cub" -I"$cccl/thrust" -I"$cccl/libcudacxx/include" "$here/tribit.cu" -o "$out/tribit"
