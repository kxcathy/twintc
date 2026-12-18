# Canonical local session (2026-12-02)

All local comparisons in the paper come from this one session, so no ratio mixes measurements from different days. Earlier sessions drifted: the same `native` arm ran 3–25% faster on 12/01 than on 11/30.

- **Machine:** i7-12700K, 8 P-cores (`OMP_PLACES={0},{2},…,{14}`), RTX 4060 Ti.
- **Binary:** built from `f25e81c`. Digests are in `session/env.txt`.
- **Inputs:** the frozen cohort: 6 compressible graphs plus 2 incompressible controls (hugetric-00010, nd12k).
- **Protocol:** 7 fresh processes. Each process runs every arm once as a warm-up, then 3 measured rounds. GAP (3 trials) and TriBIT (both modes) run in the same processes, and the starting graph rotates per process.
- **Correctness:** every one of the 1,512 in-house counts matches the GAP reference.
- **Machine load:** the desktop was not idle. The load average went from 2.0 to 5.0 during the run (a browser and a TeX build). Arms are interleaved, so ratios are paired within each process. Absolute times carry this load.

Reproduce: `bash run.sh`, then `python3 analyze.py session ../inputs.csv analysis`.

## Statistics

`analyze.py` takes the median of each arm's 3 rounds within each process, then the ratio between arms within the same process. The 95% CIs are percentile bootstraps over the 7 processes (10,000 resamples) of the geometric mean of those per-process ratios. **The CIs cover run-to-run noise on these graphs only; they do not cover graph sampling.** "Wins" counts the processes in which the ratio exceeds 1.

The oracle and the "best public" counter are chosen per graph from the whole-session medians, i.e. in hindsight.

## Results (`analysis/`)

| Comparison (geomean [95% CI]) | 6 compressible | 2 controls |
|---|---|---|
| Best public / oracle | 5.38 [5.32, 5.46] | 2.38 [2.29, 2.45] |
| Best public / native | 3.52 [3.47, 3.57] | 1.14 [1.12, 1.18] |
| Native / `fast_quotient_gpu` | **1.51 [1.48, 1.53]** | 1.01 [0.99, 1.03] |
| Native / `fast_quotient_cpu` | 1.36 [1.34, 1.38] | 0.34 [0.33, 0.34] |
| Native / `quotient_cpu` (old build) | 1.17 [1.15, 1.19] | 0.30 |
| Old build / new build (CPU finish) | 1.16 [1.14, 1.18] | 1.11 [1.10, 1.13] |
| Native / `cpu_policy` (cost of the contraction gate) | 1.00 [0.99, 1.00] | 1.00 [0.98, 1.01] |
| Best public / deployed `policy` | 4.46 [4.37, 4.55] | 1.18 [1.13, 1.23] |
| Deployed `policy` / oracle (regret) | 1.21 [1.18, 1.23] | 2.01 [1.98, 2.04] |

Per graph (`ladder.csv`), the contracted route beats native in 7/7 processes on all six compressible graphs. Native / best contracted route:

| Graph | Native / best contracted route |
|---|---|
| msdoor | 1.70 |
| af_shell1 | 1.40 |
| ldoor | 1.81 |
| audikw_1 | 1.75 |
| Geo_1438 | 1.20 |
| Serena | 1.43 |

The build is 64–91% of the contracted query.

Most of the margin over the public counters comes from the native counter (3.52×), not from contraction (a further 1.36–1.51×).

### Losses

- **The deployed selector contracts the incompressible control hugetric-00010.** It takes 97.9 ms, against 36.4 ms for native and 23.8 ms for the raw GPU route.
  - This graph has many twin vertices (q = 6.59M classes) but no edge reduction (e = m), and the selector admits contraction on that basis.
  - The selector's coefficients were fitted on earlier, smaller inputs. This is a held-out failure and must be reported.
  - `cpu_policy`, which only gates contraction, stays within 1% of native on both controls.
- On the compressible graphs, the deployed selector always picks the old weighted GPU route (`weighted_fast`) and never the new builder, hence its 1.21× regret. With the old build only, its regret is 1.01–1.11×.
- **Forced contraction on the controls is 2–3.5× slower than native.**

## FEM hash-grouping control (M3)

**Question.** G-SCIS-style hashing finds every true-twin class. What does restricting to consecutive runs give up, and what does it save?

**Data.**
- `hash-fem.csv`: the existing `novelty/hash/paired.sh` harness on msdoor, af_shell1, ldoor and audikw_1. It runs 3 processes × 3 rounds, in native order (`perm 0`) and after a random relabelling (`perm 1`), with 8 threads.
- Every count matches the GAP reference. To get there, the conversion drops the diagonal and the explicit zeros, as the gold converter does; msdoor stores 533,886 explicit zeros.

**Compression** (quotient edges; the census `e_tile` and `e_global` columns of `../inputs.csv`; the `table` rows reproduce `e_global` exactly):

| Graph | m | Consecutive tiles (ours) | All true twins (hash) | Ours / hash |
|---|---|---|---|---|
| msdoor | 9.38M | 480,084 | 306,702 | 1.57 |
| af_shell1 | 8.53M | 504,101 | 388,350 | 1.30 |
| ldoor | 20.77M | 704,086 | 529,256 | 1.33 |
| audikw_1 | 38.35M | 4,173,726 | 4,151,896 | 1.005 |

Both keep at most 11% of the edges: consecutive runs recover most of the possible reduction.

**Time.** The prefetching build produces the complete quotient (certify, emit, scatter) faster than the hash table merely *discovers* the classes:

| Graph | Our full build | Hash-table discovery only | Ratio |
|---|---|---|---|
| msdoor | 4.80 ms | 11.40 ms | 2.4× |
| af_shell1 | 4.51 ms | 10.06 ms | 2.2× |
| ldoor | 10.76 ms | 27.14 ms | 2.5× |
| audikw_1 | 25.70 ms | 35.96 ms | 1.4× |

How these were measured:
- Our build: median `build_ms` of `fast_quotient_cpu` in `session/ours.csv`. Hash: median `discovery_ms` of `table`.
- Both were measured on the same machine on the same day with the same 8 pinned threads, but in different harnesses. The hash figure excludes contraction, so the comparison favours hashing.

**Old harness, same boundary throughout** (from a resident CSR to the count, with the older counting engine for every method):
- In native order, the full hash table and the local neighbour-scan discovery (`scan2`) are within about 15% of each other end to end. Hash is slower on msdoor and ldoor (table/scan2 1.04–1.17) and faster on af_shell1 (0.83–0.94), where it finds 2.6× fewer classes.
- After a random relabelling, hashing wins on af_shell1 and audikw_1 (0.69–0.75), and uncompressed counting slows down 2–10×.

**Limit.** Consecutive certification depends on the input order by construction. After a random relabelling it finds no runs; this harness's `scan2` is a neighbour scan, not our tile certification. Generalising beyond consecutive runs is future work, as PLAN.md says.
