# Portable forced-route driver for the H100 runs

This directory holds the benchmark driver for the H100 sessions. It reuses the frozen study sources in `novelty/frontier/` unchanged. Their `main()` functions are stripped at build time, and every route is exposed by name, without the deployed selector's 8-thread gate.

| Arm | Route |
|---|---|
| `native` | Native-ID count with sampled orientation |
| `cpu_policy` | Calibrated CPU team counter |
| `quotient_cpu` | Always contract, finish on CPU |
| `quotient_gpu` | Weighted quotient, bounded transfer |
| `compact_gpu` | Compact quotient (16-bit ranks, inline widths), bounded transfer |
| `raw_gpu` | Original CSR on GPU |
| `policy` | Deployed selector, fitted on the i7 + 4060 Ti; contracts only at 8 threads |
| `fast_quotient_cpu` | Prefetching build (`fastpack.hpp`, bit-identical payload), finish on CPU |
| `fast_quotient_gpu` | Prefetching build, weighted payload on GPU |

## Usage

```sh
TC_GPU_ARCH=sm_90 ./build.sh ./bench          # sm_89 for the local RTX 4060 Ti
python3 prepare.py matrices.txt INPUTS/        # download + census + .sg + GAP reference counts
./run.sh ./bench INPUTS/manifest.csv OUT/ main     # all arms, TC_THREADS workers, 7 blocks x 3 rounds
./run.sh ./bench INPUTS/manifest.csv OUT/ scaling  # native + quotient_cpu over TC_THREAD_LIST
./bench fixtures                               # correctness fixtures (needs a GPU)
./bench fastcheck 400                          # fastpack payload == hybrid::pack on random lifted graphs
TC_MAIN=buildprof.cpp ./build.sh ./buildprof   # build-phase profiler
python3 compare_local.py INPUTS/ OUT/ --bench ./bench --gap GAP_TC --tribit TRIBIT --blocks 3
                                               # go/no-go: our arms vs GAP and TriBIT, summary.csv
```

`compare_local.py` is a screening comparison, not the paper protocol:
- Our driver and the TriBIT adapter time from a resident host CSR to the count on the host.
- GAP reports its own trial time, which excludes graph load.
- It writes `ours.csv`, `gap.csv`, `tribit.csv` and `summary.csv`.
- For each graph, `summary.csv` holds the per-arm medians, the best of ours against the best public counter, and `native / quotient_cpu`.

## Cohort (frozen 2026-11-30)

`cohort.txt` lists the 8 H100 matrices, selected by a rule fixed before any H100 timing. `cohort.csv` records why each of the 14 candidates was kept or excluded. `inputs.csv` is the `prepare.py` output for all 14: census, SHA-256 digests and GAP reference counts.

On Nano5:
```sh
python3 prepare.py cohort.txt /work/.../inputs
```
Then check that `sg_sha256` and `triangles` match `inputs.csv`.

Settings for `run.sh` (all optional):
- `TC_BLOCKS`, `TC_ROUNDS`, `TC_THREADS`, `TC_THREAD_LIST`, `TC_ARMS`.
- `TC_PLACES`: default `OMP_PLACES=cores`.
- `TC_LOCK`: optional `flock` path.
- `TC_SCHEDULE=grouped`: see below.

Every call checks the count against the reference. `env.txt` records the CPU, GPU, binary digest and git revision.

## Local validation (2026-11-30, i7-12700K + RTX 4060 Ti)

- `bench fixtures` passes.
- `prepare.py` reproduces the recorded reference counts and `.sg` SHA-256 for OPF_6000 and bodyy5.
- On pkustk07 and smt (3 blocks), the frozen small-transfer binary run today reproduces its recorded medians.
- The driver matches today's frozen binary within about 5–10% on `cpu_policy`, `quotient_gpu` and `raw_gpu`.
- `compact_gpu` on smt is slower in the driver: 1.08–1.29 ms, against 0.97 ms for the frozen binary.

**Measurement sensitivity.** Sub-millisecond GPU arms on the 4060 Ti change by up to about 2× depending on which arms run between consecutive GPU calls. The likely causes are GPU clock state and the stream allocator pool. For example, `quotient_gpu` on pkustk07 takes 0.45 ms interleaved and 0.75 ms grouped, while `compact_gpu` takes 0.29 ms and 0.25 ms.

The default stays **interleaved**, as in all earlier studies. The H100 cohort uses larger graphs, where these fixed costs matter less. In the P1 smoke test, run both schedules on one graph and report the difference.

Nano5 job scripts and instructions are in [nano5/](nano5/README.md).
