# TwinTC: When and Where to Contract for Fast Triangle Counting

TwinTC counts the triangles of an undirected graph exactly, in parallel on CPUs (OpenMP) and GPUs (CUDA).
In finite-element and structural matrices, the degrees of freedom of a mesh point are numbered consecutively,
so true twins (vertices with identical closed neighborhoods) occupy adjacent IDs. TwinTC exploits this in two ways:

- **Reuse.** The scalar counter reuses a row's count when the next row is its twin.
- **Contraction.** One parallel streaming pass merges each twin run into a weighted vertex. The count of the
  original graph has a closed form on this smaller quotient: T = Σ C_a + Σ w_a Σ_b w_b · w(F_a ∩ F_b).

A cost law decides, within each query, *whether* to contract and *on which side of the PCIe link* to build the
quotient (host or GPU). A 64-arc sample estimates the compression before any build.

The paper is [`output/pdf/certified-triangle-counting.pdf`](output/pdf/certified-triangle-counting.pdf).
Every table and figure in it regenerates from the raw trials in this repository.

## Layout

| Path | Contents |
|---|---|
| `novelty/count.cpp`, `novelty/build-counter.sh` | The stand-alone counter |
| `novelty/{hash,local,quotient,repair,validation}/`, `experiment/count.cpp` | Kernels and readers that `build-counter.sh` assembles |
| `novelty/frontier/` | Frozen route implementations that the benchmark driver reuses unchanged (selector, builders, GPU kernels), and wrappers for TriBIT and BTC-TC |
| `h100/` | Benchmark driver (`bench.cpp`, device build in `gpu_build.cu`), input preparation (`prepare.py`), runner (`run.sh`, `compare_local.py`) |
| `h100/nano5/` | Slurm job scripts for every H100 session in the paper |
| `h100/baselines/` | Fetch, build and run scripts for GBBS and GKTc |
| `h100/broad/` | Matrix lists for the broad sets A and B, and their analysis scripts |
| `h100/results/` | Raw trials and analyses of the H100 sessions the paper uses (P6–P16) |
| `h100/canonical/` | Desktop session (i7-12700K + RTX 4060 Ti), used only for the input table |
| `census/` | Applicability census over 1,313 symmetric SuiteSparse matrices |
| `novelty/paper/` | Paper source, and the scripts that write its tables and figures |
| `output/pdf/` | The built paper |

## Hardware and environment

The paper's numbers come from three platforms. Each session directory records its own `env.txt`
(CPU, GPU, driver, binary hashes).

| Platform | CPU (cores used) | GPU, host link | Software | Sessions |
|---|---|---|---|---|
| H100 node (Nano5 cluster, HGX) | 2 × Xeon Platinum 8480+, 56 cores each, 2 NUMA nodes; 12 cores of one socket per GPU (48 cores across both sockets for scaling) | H100 80 GB HBM3, PCIe 5.0 ×16, driver 550.127 | Linux, CUDA 12.4, GCC 12.5 (`-O3 -march=native -fopenmp`), `sm_90` | P6–P17 |
| H200 node (Nano5 cluster) | 2 × Xeon Platinum 8480+, 12 cores | H200 141 GB, PCIe 5.0 ×16, driver 550.127 | same as H100 | P18 |
| Desktop | Intel i7-12700K, 8 P-cores | RTX 4060 Ti 16 GB, PCIe 4.0 ×8, driver 595.112 | Linux, CUDA 12.4, GCC 15.2 (driver) and g++-13 (nvcc host), `sm_89` | desktop placement session |

Requirements to build and run:

- GCC with OpenMP (C++17). Builds use `-march=native`, so build on the machine that runs the code.
  Old assemblers reject AVX-512 FP16; `h100/nano5/env.sh` adds `-mno-avx512fp16` there.
- CUDA toolkit 12.x for the GPU routes.
- Python 3 (3.6 or newer for the runners). Plots need Matplotlib: `uv run --with matplotlib python3 …`.
- LaTeX (`latexmk` or `tectonic`) for the paper.
- Public baselines are fetched at fixed commits: GAP `941462c`, TriBIT `ec747b7`, BTC-TC `d59e488`
  (`h100/nano5/setup.sh`, `setup-extra.sh`), GBBS and GKTc (`h100/baselines/fetch.sh`).

Inputs are the undirected off-diagonal pattern of Matrix Market files. Explicitly stored zeros are not edges.

## Count triangles

```sh
novelty/build-counter.sh ./triangle-count
./triangle-count graph.mtx 12        # graph, threads
```

## Run the experiments

```sh
cd h100
TC_GPU_ARCH=sm_90 ./build.sh ./bench                 # sm_89 for an RTX 40-series GPU
./bench fixtures                                     # correctness fixtures
python3 prepare.py matrices.txt INPUTS/              # download, census, binary inputs, reference counts
./run.sh ./bench INPUTS/manifest.csv OUT/ main       # every route, 7 processes x 3 rounds
```

Each timed query is checked against a reference count. [`h100/README.md`](h100/README.md) lists the routes and
options, and [`h100/nano5/README.md`](h100/nano5/README.md) the cluster jobs (`p6`–`p18`). The jobs read the account
from `TC_ACCOUNT` and write under `TC_WORK`. Write each run to a fresh output directory.

| Session | Paper | Directory |
|---|---|---|
| P6, P14 | strong and weak scaling | `h100/results/p6-*`, `p14-*` |
| P7, P8 | build profile, cold queries | `h100/results/p7-*`, `p8-*` |
| P9 | evaluation matrices with GAP, TriBIT, BTC-TC | `h100/results/p9-*` |
| P10 | broad sets A and B | `h100/results/p10-AB-*` |
| P11, P12 | per-vertex counts, hash discovery | `h100/results/p11-*`, `p12-*` |
| P13 | GBBS and GKTc | `h100/results/p13-*` |
| P15, P16 | device build and placement, GPU-resident counting | `h100/results/p15-*`, `p16-*` |
| P17 | pinned and resident BTC-TC, tile/schedule ablation, `ptxas` and Nsight Compute profile | `h100/results/p17-*` |
| P18 | the P15 session on an H200 | `h100/results/p18-*` |
| Desktop | the P15 session on an i7-12700K + RTX 4060 Ti (`h100/broad/desktop-gpubuild.sh`) | `h100/broad/desktop-gpubuild-session/` |

Cross-platform placement table: `python3 h100/broad/cross_platform.py` (reads P15, P18 and the desktop session).

## Regenerate the tables, figures and paper

```sh
cd novelty/paper
for s in twoplatform broad_table breakeven sota_table placement_plot quotient_plot extra_tables; do
  uv run --with matplotlib python3 $s.py
done
cd ../.. && python3 novelty/release.py              # writes certified-triangle-counting-latex.zip
```

Unzip the ZIP into an empty directory and compile `main.tex` with `latexmk -pdf` or `tectonic`.
`h100/broad/placement_rule.py` and `h100/broad/quotient_law.py` print the placement-threshold and quotient-law
numbers from the P15 and P10 data.
