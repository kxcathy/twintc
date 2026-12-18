# Source from the other Nano5 scripts. Settings (env):
#   TC_ACCOUNT  Slurm project for srun/sbatch (required; billed to its wallet)
#   TC_WORK     work directory on /work (default /work/$USER/tc-h100)
#   TC_PARTITION  Slurm partition for GPU jobs (default dev)
set -euo pipefail
nano5_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
h100_dir=$(cd -- "$nano5_dir/.." && pwd)
repo_dir=$(cd -- "$h100_dir/../.." && pwd)
TC_WORK=${TC_WORK:-/work/$USER/tc-h100}
TC_PARTITION=${TC_PARTITION:-dev}
if ! type module >/dev/null 2>&1; then
  for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
    if [[ -r $init ]]; then set +u; source "$init"; set -u; break; fi
  done
fi
if type module >/dev/null 2>&1; then set +u; module load cuda/12.4; set -u; fi
# The course GCC 12.5 (as in HW5) for both the host driver and nvcc's host compiler.
course_gxx=/work/HPC_software/LMOD/gcc/12.5.0/bin/g++
if [[ -x $course_gxx ]]; then
  # Compute nodes have no system g++; frozen scripts (runs/run.sh) call plain g++.
  export PATH=$(dirname "$course_gxx"):$PATH
  export CXX=${CXX:-$course_gxx} CUDA_HOST_CXX=${CUDA_HOST_CXX:-$course_gxx}
  export LD_LIBRARY_PATH=$(dirname "$course_gxx")/../lib64:${LD_LIBRARY_PATH:-}
  # On Sapphire Rapids, GCC 12.5 -march=native emits AVX512-FP16 (vmovw), which the
  # node's system assembler rejects. Wrap g++ to add -mno-avx512fp16 (our code uses no
  # FP16). The wrapper is first on PATH, so the frozen runs/run.sh picks it up too.
  wrap_dir=$TC_WORK/gxx-wrap
  mkdir -p "$wrap_dir"
  printf '#!/bin/sh\nexec %s "$@" -mno-avx512fp16\n' "$course_gxx" > "$wrap_dir/g++.tmp.$$"
  chmod +x "$wrap_dir/g++.tmp.$$" && mv -f "$wrap_dir/g++.tmp.$$" "$wrap_dir/g++"
  export PATH=$wrap_dir:$PATH CXX=$wrap_dir/g++
fi
command -v g++ >/dev/null || { echo "no g++ on PATH (expected $course_gxx)" >&2; exit 127; }
export TC_GPU_ARCH=${TC_GPU_ARCH:-sm_90}  # override only for a local dry run
bin_dir=${TC_BIN:-$TC_WORK/bin}  # TC_BIN: separate binaries for another node type (-march=native)
inputs=$TC_WORK/inputs
need_account() { [[ -n ${TC_ACCOUNT:-} ]] || { echo "set TC_ACCOUNT to your Slurm project" >&2; exit 2; }; }
# Frozen cohort and the matrices fixed by H100-PLAN for the scaling run (P4).
cohort=$(grep -v '^#' "$h100_dir/cohort.txt" | sed 's@.*/@@' | paste -sd, -)
scaling_graphs=ldoor,audikw_1,hugetric-00010
# All 14 H100 candidates (frozen cohort + 6 secondary inputs), for P5.
extended=$(grep -v '^#' "$h100_dir/matrices.txt" | sed 's@.*/@@' | grep -v '^$' | paste -sd, -)
