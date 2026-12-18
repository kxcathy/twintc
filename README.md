# TwinTC: When and Where to Contract for Fast Triangle Counting

Code, data and paper for *TwinTC: When and Where to Contract for Fast Triangle Counting*
(Chao-Wei Tsai and Kai-Xin Chen, National Taiwan University; NTU Parallel Programming Mini-Conference 2026).

Everything lives in [`triangle-counting/`](triangle-counting/). Its [README](triangle-counting/README.md) covers:

- the hardware and software environment of every measured platform (H100 and H200 cluster nodes, an i7-12700K + RTX 4060 Ti desktop);
- how to build and run the counter and the benchmark driver;
- the cluster job scripts for every session (`triangle-counting/h100/nano5/`);
- the raw trials behind every table and figure, and the scripts that regenerate them and the paper.

Quick start:

```sh
cd triangle-counting
novelty/build-counter.sh ./triangle-count      # CPU counter (GCC with OpenMP)
./triangle-count graph.mtx 12                  # Matrix Market input, 12 threads

cd h100
TC_GPU_ARCH=sm_90 ./build.sh ./bench           # benchmark driver with GPU routes (sm_89 for RTX 40-series)
./bench fixtures                               # correctness fixtures
```

Keep the `triangle-counting/` directory name: the job scripts locate the repository root relative to it.

The paper: [`triangle-counting/output/pdf/certified-triangle-counting.pdf`](triangle-counting/output/pdf/certified-triangle-counting.pdf).
