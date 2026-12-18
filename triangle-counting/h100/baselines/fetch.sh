#!/usr/bin/env bash
# Login node (network only): sources of the extra CPU baselines at pinned commits.
#   GBBS (Shun-Tangwongsan triangle counting) dbd1dcad, parlaylib 352f5367 (GBBS's pin),
#   GKlib a4aeab5, GKTc (KarypisLab/TriangleCounting) c879b7d.
# LOTUS has no public implementation (LaganLighter lists it as "to be added").
set -euo pipefail
dst=${1:?usage: fetch.sh SRC_DIR}
mkdir -p "$dst" && cd "$dst"
get() { [[ -d $2/.git ]] || git clone -q "https://github.com/$1.git" "$2"; git -C "$2" checkout -q --detach "$3"; echo "$2 $(git -C "$2" rev-parse --short HEAD)"; }
get ParAlg/gbbs gbbs dbd1dcad
get ParAlg/parlaylib parlaylib 352f5367a6b3bd2f0c6f05882cdd02e978e349ea
get KarypisLab/GKlib GKlib a4aeab5
get KarypisLab/TriangleCounting TriangleCounting c879b7d
