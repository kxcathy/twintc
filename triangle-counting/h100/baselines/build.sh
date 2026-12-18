#!/usr/bin/env bash
# Build the extra CPU baselines without CMake or Bazel (compute node, or locally):
#   build.sh SRC_DIR BIN_DIR   -> BIN_DIR/gbbs-tc, BIN_DIR/gktc, BIN_DIR/sg2metis
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?usage: build.sh SRC_DIR BIN_DIR}; bin=${2:?}
obj=${TC_OBJ:-$bin/../obj-gk}   # outside BIN_DIR: build-node.sh hashes every file in BIN_DIR
mkdir -p "$bin" "$obj"
cxx=${CXX:-g++}; cc=${CC:-gcc}
gk="-O3 -march=native -fopenmp -DLINUX -D_FILE_OFFSET_BITS=64 -DNDEBUG -DNDEBUG2 -D__OPENMP__ -std=gnu99 -fno-strict-aliasing -I$src/GKlib -I$src/GKlib/include"
for f in "$src"/GKlib/src/*.c; do $cc $gk -c "$f" -o "$obj/$(basename "$f" .c).o"; done
ar rcs "$obj/libGKlib.a" "$obj"/*.o
$cc $gk -I"$src/TriangleCounting" -o "$bin/gktc" "$src"/TriangleCounting/*.c "$obj/libGKlib.a" -lm
g="$src/gbbs"
$cxx -std=c++17 -O3 -DNDEBUG -march=native -DGBBSLONG -DPARLAY_OPENMP -fopenmp -I"$g" -I"$src/parlaylib/include" -o "$bin/gbbs-tc" \
  "$g/benchmarks/TriangleCounting/ShunTangwongsan15/Triangle.cc" "$g/gbbs/graph_io.cc" "$g/gbbs/io.cc" \
  "$g/gbbs/encodings/byte.cc" "$g/gbbs/encodings/byte_pd_amortized.cc" "$g/gbbs/encodings/byte_pd.cc" \
  "$g/gbbs/helpers/parse_command_line.cc" "$g/gbbs/helpers/undirected_edge.cc" "$g/gbbs/helpers/directed_edge.cc"
$cxx -O3 -std=c++17 -o "$bin/sg2metis" "$here/sg2metis.cpp"
echo "built gbbs-tc gktc sg2metis in $bin"
