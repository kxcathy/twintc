#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${BTC_SOURCE:-/tmp/hyb-btctc-public}
out=${BTC_BUILD:-/tmp/hyb-btc-build}
if [[ ! -d "$src/.git" ]]; then git clone https://github.com/fanna1234/btc-tc-artifact "$src"; fi
test "$(git -C "$src" rev-parse HEAD)" = d59e488c419bee70a377b7c4f21d7e1bedc4ffa4 || { echo 'Checkout d59e488c419bee70a377b7c4f21d7e1bedc4ffa4 first' >&2; exit 1; }
mkdir -p "$out"
flags=()
if [[ -n ${BTC_DEPS:-} ]]; then flags+=("-I$BTC_DEPS/usr/include"); fi
for file in "$src"/btc/operations/reorder_*.cpp; do
 "${CXX:-g++-13}" -O3 -std=c++17 -DNDEBUG -fopenmp "${flags[@]}" -c "$file" -o "$out/$(basename "$file").o"
done
nvcc -O3 -std=c++17 -ccbin "${CXX:-g++-13}" -arch="${BTC_ARCH:-sm_89}" --extended-lambda --expt-relaxed-constexpr -Xcompiler=-fopenmp -DNDEBUG -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_OMP -I"$src" -I"$src/btc" "$here/btc.cu" "$out"/reorder_*.cpp.o -Xlinker=-l:libnuma.so.1 -o "$out/btc"
