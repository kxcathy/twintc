#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source_root=${BTC_SOURCE:-/tmp/hyb-btctc-public}
commit=d59e488c419bee70a377b7c4f21d7e1bedc4ffa4
if [[ ! -d "$source_root/.git" ]]; then
  git clone https://github.com/fanna1234/btc-tc-artifact "$source_root"
  git -C "$source_root" checkout --detach "$commit"
fi
[[ $(git -C "$source_root" rev-parse HEAD) == "$commit" ]]
nvcc -O3 -DNDEBUG -arch=sm_89 -ccbin g++-13 -std=c++20 --extended-lambda --expt-relaxed-constexpr -Xcompiler=-fopenmp -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_OMP -I"$source_root/baselines/ToT-TPDS25/tot" "$here/tot.cu" -o "${TOT_EXEC:-/tmp/tc-hybrid-tot}"
