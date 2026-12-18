#!/usr/bin/env bash
# Login node (network only, nothing is compiled or counted here): everything P5 needs
# beyond setup.sh.
#   1. archives of the 6 other H100 candidates (h100/matrices.txt lists all 14), checked
#      against the committed SHA-256 in ../inputs.csv;
#   2. the BTC-TC SC26 artifact at the commit the local study froze;
#   3. header-only dependencies of BTC-TC (Boost, numa.h) if the system lacks them.
source "$(dirname "$0")/env.sh"
mkdir -p "$TC_WORK/src" "$inputs"
TC_LIST=matrices.txt python3 "$nano5_dir/inputs.py" fetch "$inputs"
cd "$TC_WORK/src"
if [[ ! -d btc/.git ]]; then git clone https://github.com/fanna1234/btc-tc-artifact btc; fi
git -C btc checkout --detach d59e488c419bee70a377b7c4f21d7e1bedc4ffa4
deps=$TC_WORK/src/deps/usr/include
mkdir -p "$deps"
# The node's /usr/include/boost (if any) lacks parts BTC-TC needs (boost/algorithm/cxx11 was
# missing on 12/02), so always use a complete Boost 1.84 tree; CPATH puts it ahead of /usr/include.
if [[ ! -e $deps/boost/algorithm/cxx11/all_of.hpp ]]; then
  curl -fLsS --retry 3 -o boost.tar.gz https://archives.boost.io/release/1.84.0/source/boost_1_84_0.tar.gz
  tar -xzf boost.tar.gz -C "$deps" --strip-components=1 boost_1_84_0/boost
  rm boost.tar.gz
fi
if [[ ! -e /usr/include/numa.h && ! -e $deps/numa.h ]]; then
  for h in numa.h numaif.h; do
    curl -fLsS --retry 3 -o "$deps/$h" "https://raw.githubusercontent.com/numactl/numactl/v2.0.18/$h"
  done
fi
echo "boost: $(ls -d "$deps/boost" 2>/dev/null) ($(ls "$deps"/boost/algorithm/cxx11/all_of.hpp >/dev/null 2>&1 && echo complete || echo MISSING))"
echo "numa.h: $(ls /usr/include/numa.h "$deps/numa.h" 2>/dev/null | head -1)"
echo "setup-extra done"
