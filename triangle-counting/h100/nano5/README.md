# Nano5 H100 job scripts

Every GPU job is billed to the project wallet, so **get the user's approval and a cost estimate before each job**. The plan's total budget is 350.

## Node (from HW5's recorded `hardware.txt`, 2026-11-23)

HGX H100 SXM 80 GB HBM3, driver 550.127. Two Xeon Platinum 8480CL sockets with 56 cores each, no SMT, and two NUMA nodes (cores 0–55 and 56–111). Each GPU sits on one socket. A job only sees the cores it was allocated.

## Steps

```sh
git clone/rsync this repository to Nano5, then:
cd triangle-counting/h100/nano5
export TC_ACCOUNT=<project>            # Slurm project; billed
export TC_WORK=/work/$USER/tc-h100     # default
bash setup.sh                          # P2, login node, not billed: GAP/TriBIT sources and cohort download (1.5 GB); no counting there
TC_BUILD_ONLY=1 bash p1-smoke.sh       # P1a, billed: a few minutes; build + correctness checks only, stops there
bash p1-smoke.sh                       # P1, billed: about 20 min of 1 GPU + TC_CPUS cores (default 12); converts the cohort (3.3 GB) first
sbatch -A "$TC_ACCOUNT" -p dev -c 12 p3-main.sbatch      # P3, billed: about 10–15 min (45 min limit)
sbatch -A "$TC_ACCOUNT" -p dev -c 12 p4-scaling.sbatch   # P4, billed: about 10 min (30 min limit)
bash setup-extra.sh                    # login node, not billed: 6 more archives, BTC-TC source, Boost/numa headers
TC_BUILD_ONLY=1 bash p1-smoke.sh       # rebuild incl. BTC-TC and smoke-test it on msdoor
sbatch -A "$TC_ACCOUNT" -p dev p6-scaling48.sbatch       # P6, billed for 4 GPUs: CPU scaling 1-48 cores (30 min limit)
sbatch -A "$TC_ACCOUNT" -p dev -c 12 p5-extended.sbatch  # P5, billed: all 14 graphs + GAP, TriBIT, BTC-TC (60 min limit)
```

`p3-main.sbatch` and `p4-scaling.sbatch` read `env.sh` from the submit directory, so submit them from `nano5/`.

| Script | Where | What |
|---|---|---|
| `env.sh` | sourced | Loads `cuda/12.4`, uses the course GCC 12.5 (as HW5 did), sets `TC_GPU_ARCH=sm_90`, and defines the paths, the frozen cohort and the P4 graphs |
| `setup.sh` | login node | Builds GAP at `941462c`; checks out TriBIT `ec747b7` and CCCL v3.3.0; downloads the cohort archives and checks their SHA-256 (`inputs.py fetch`). Nano5 forbids compute jobs on login nodes, so nothing is counted or converted there |
| `inputs.py` | `fetch`: login; `convert`: in P1 | Converts archives to `.sg`, checks `sg_sha256`, writes `inputs.csv` and `manifest.csv` from the committed gold counts |
| `build-node.sh` | compute node (called by P1) | Builds `h100-bench`, `buildprof` and TriBIT for sm_90. TriBIT uses the frozen `build-tribit.sh` with only the arch and host compiler substituted |
| `p1-smoke.sh` / `p1-worker.sh` | `srun`, 40 min limit | Records hardware and the wallet before and after; builds; converts the cohort; runs `fixtures` and `fastcheck`; times msdoor and audikw_1 with all 9 arms, interleaved and grouped; runs GAP and TriBIT on both; runs `buildprof` on audikw_1 |
| `p3-main.sbatch` | `sbatch` | Frozen 8-graph cohort × the 9 arms of the local canonical session × 7 fresh processes, plus GAP and TriBIT (`compare_local.py`), at all allocated cores |
| `setup-extra.sh` | login node | Downloads the 6 secondary archives (`TC_LIST=matrices.txt`), BTC-TC at `d59e488`, and Boost/`numa.h` headers when the system lacks them |
| `p5-extended.sbatch` | `sbatch` | All 14 candidates × the 9 canonical arms × 7 processes, with GAP, TriBIT and BTC-TC (`lower`, `off`, `auto`) in the same processes. The 6 inputs outside the frozen cohort are a secondary, unregistered set and are reported separately |
| `p6-scaling48.sbatch` | `sbatch`, 4 GPUs + 48 cores | `native`, old and new contracted CPU routes and `fast_quotient_gpu` on ldoor, audikw_1, Serena and hugetric-00010, 1 to 48 cores; records socket/NUMA placement in `placement.txt` |
| `p7-buildvariants.sbatch` | `sbatch`, 1 GPU + 12 cores | Rebuilds; checks fastpack variants 0, 2 and 7 with `fastcheck 200`; profiles all 8 builder variants (`fastpack::variant`) on 6 graphs at 1, 4 and 12 threads with `TC_VARIANTS` buildprof |
| `p4-scaling.sbatch` | `sbatch` | `native`, `quotient_cpu` and `fast_quotient_cpu` on ldoor, audikw_1 and hugetric-00010, from 1 core to the allocation |

Results land in `$TC_WORK/results/p{1,3,4}-<UTC time>/`. Copy them back into `triangle-counting/h100/results/` before analysis.

## Open points to settle in P1

- **Billing rate and core count.** Compare the two wallet snapshots. Slurm on Nano5 allows at most 12 CPUs per allocated GPU (a 14-CPU request was rejected on 12/02: "CPU per node specification of 14 exceeds the limit (1 * 12)"), so single-GPU jobs use 12 cores. CPU scaling past 12 cores needs a multi-GPU allocation, which is billed per GPU.
- **Time limits on the `dev` partition.** If `dev` caps jobs below 45 minutes, use the partition the course allows for `sbatch`.
- **Arm-schedule sensitivity.** Compare `interleaved/` with `grouped/`, as `../README.md` describes.
