#!/usr/bin/env bash
# Build on the compute node (-march=native): driver, build profiler and TriBIT (sm_90). Each step prints a "== name" marker so build.txt shows which one failed.
source "$(dirname "$0")/env.sh"
mkdir -p "$bin_dir"
echo "== h100-bench"
"$h100_dir/build.sh" "$bin_dir/h100-bench"
echo "== buildprof"
TC_MAIN=buildprof.cpp "$h100_dir/build.sh" "$bin_dir/buildprof"
echo "== tribit"
# TriBIT: the frozen local build script with the architecture and host compiler swapped.
tribit_dir=$repo_dir/triangle-counting/novelty/frontier/hybrid-public/extra-gpu
sed -e "s/-arch=sm_89/-arch=$TC_GPU_ARCH/" -e "s@-ccbin g++-13@-ccbin ${CUDA_HOST_CXX:-g++}@" \
    "$tribit_dir/build-tribit.sh" > "$TC_WORK/build-tribit.sh"
sed -i "s@^here=.*@here=$tribit_dir@" "$TC_WORK/build-tribit.sh"
TRIBIT_SOURCE=$TC_WORK/src/tribit TRIBIT_CCCL=$TC_WORK/src/cccl TRIBIT_BUILD=$TC_WORK/tribit-build \
  bash "$TC_WORK/build-tribit.sh"
cp "$TC_WORK/tribit-build/tribit" "$bin_dir/tribit"
# BTC-TC (SC26), with the frozen local wrapper ../../novelty/frontier/hybrid-gpu-public/btc.cu.
# Optional: a failure is logged and the other binaries stay usable. CPATH reaches both g++ and
# nvcc's host compilation; libnuma.so.1 must exist on the node (checked below).
echo "== btc"
if [[ -d $TC_WORK/src/btc/.git ]]; then
  ldconfig -p 2>/dev/null | grep -q 'libnuma.so.1 ' || echo "warning: libnuma.so.1 not in the linker cache"
  if CPATH=$TC_WORK/src/deps/usr/include${CPATH:+:$CPATH} BTC_SOURCE=$TC_WORK/src/btc BTC_BUILD=$TC_WORK/btc-build \
       BTC_ARCH=$TC_GPU_ARCH BTC_DEPS=$TC_WORK/src/deps \
       bash "$repo_dir/triangle-counting/novelty/frontier/hybrid-gpu-public/build.sh"; then
    cp "$TC_WORK/btc-build/btc" "$bin_dir/btc"
  else
    echo "BTC-TC BUILD FAILED (continuing without it)"; rm -f "$bin_dir/btc"
  fi
else
  echo "BTC-TC source missing: run setup-extra.sh on the login node"
fi
sha256sum "$bin_dir"/* > "$bin_dir/sha256.txt"
