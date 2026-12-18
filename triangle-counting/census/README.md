# SuiteSparse applicability census

How often does consecutive true-twin contraction shrink a real sparse matrix? Population: every square, pattern-symmetric SuiteSparse matrix with at most 2×10⁷ stored nonzeros (catalogue `ssstats.csv`, 1,313 matrices). Explicitly stored zeros are not edges.

```sh
g++ -O3 -march=native -std=c++17 -o census census.cpp
python3 check.py ./census 2000          # brute-force check on random lifted graphs
python3 run.py ssstats.csv ./census population.csv --jobs 6   # streams from sparse.tamu.edu, resumable
python3 summarize.py population.csv census-cdf.pdf > summary.md   # figure needs Matplotlib
```

Cross-checks: OPF_6000 gives 29,902→24,359 vertices and 129,517→65,716 edges, and bodyy5 does not contract, matching the paper. Results: [summary.md](summary.md).
