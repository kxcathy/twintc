#!/usr/bin/env bash
# Build the forced-route driver. Run on the machine that will execute it
# (-march=native). Settings:
#   TC_GPU_ARCH    CUDA architecture (default sm_89 = RTX 4060 Ti; use sm_90 for H100)
#   CUDA_HOST_CXX  host compiler for nvcc (default: g++-13 if present, else g++)
#   CXX            host C++ compiler for the driver (default: g++)
#   TC_MAIN        driver source in this directory (default: bench.cpp; buildprof.cpp for the build profile)
#   TC_TILE        optional tile size (hybrid::tile_size, default 1024) for the tile-size ablation (P17)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
front="$here/../novelty/frontier"
out=${1:?usage: build.sh OUTPUT_BINARY}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
host=${CUDA_HOST_CXX:-$(command -v g++-13 || command -v g++)}
cxx=${CXX:-g++}
RUN_BUILD="$tmp/headers" "$front/runs/run.sh" build
sed '/^int main(/,$d' "$front/hybrid/bench.cpp" > "$tmp/prior-driver.hpp"
sed '/^int main(/,$d' "$front/placement/bench.cpp" > "$tmp/frozen-placement.hpp"
# Pin small-transfer's own quote includes to its directory; hybrid has a different selector.hpp.
st="$front/small-transfer"
sed -e '/^int main(/,$d' -e "s@#include \"\(pack\|selector\)\.hpp\"@#include \"$st/\1.hpp\"@" \
    -e "s@#include \"\.\./native-width/@#include \"$front/native-width/@" "$st/bench.cpp" > "$tmp/small-transfer-driver.hpp"
tile=()
[[ -z ${TC_TILE:-} ]] || tile=("-DTC_TILE_SIZE=$TC_TILE")
cuda=(nvcc -O3 -std=c++17 "-arch=${TC_GPU_ARCH:-sm_89}" -ccbin "$host" ${tile[@]+"${tile[@]}"} -c)
for src in hybrid/device native-width/device native-width/offset-device small-transfer/device; do
  "${cuda[@]}" "$front/$src.cu" -o "$tmp/${src//\//-}.o"
done
"${cuda[@]}" "$here/gpu_build.cu" -o "$tmp/gpu_build.o"   # device-side contraction
cudart=$(dirname "$(command -v nvcc)")/../lib64
"$cxx" -std=c++17 -O3 -march=native -fopenmp ${tile[@]+"${tile[@]}"} -iquote "$tmp" -iquote "$front/hybrid" -iquote "$front/placement" -iquote "$tmp/headers" \
  "$here/${TC_MAIN:-bench.cpp}" "$tmp"/*.o -L"$cudart" -lcudart -o "$out"
echo "built $out (${TC_GPU_ARCH:-sm_89}, host $host, tile ${TC_TILE:-1024})"
