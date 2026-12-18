#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
out=${1:-/tmp/ntu-triangle-count}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed '/^int main(/,$d' "$root/../experiment/count.cpp" > "$tmp/count-kernel.hpp"
sed -n '/^#include <cstdio>/,/^Graph ranked_csr(/{ /^Graph ranked_csr(/!p; }' "$root/validation/large.cpp" > "$tmp/reader-body.hpp"
printf '%s\n' '#include "count-kernel.hpp"' '#include "reader-body.hpp"' > "$tmp/matrix-reader.hpp"
sed '/^int main(/,$d' "$root/quotient/quotient.cpp" > "$tmp/quotient-helpers.hpp"
sed -n '/^Input relabel(/,/^\/\/ Stable counting sort/{ /^\/\/ Stable counting sort/!p; }' "$root/validation/order.cpp" > "$tmp/relabel.hpp"
sed '/^void verify_partition(/,$d' "$root/local/local.cpp" > "$tmp/local-helpers.hpp"
sed '/^void check_membership(/,$d' "$root/repair/repair.cpp" | sed "s|../hash/hash.cpp|$root/hash/hash.cpp|" > "$tmp/repair-kernel.hpp"
g++ -std=c++17 -O3 -march=native -fopenmp -iquote "$tmp" "$root/count.cpp" -o "$out"
