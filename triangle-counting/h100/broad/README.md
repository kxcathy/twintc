# Broad set (2026-12-03)

Every census matrix with m ≥ 1e6 and tile-restricted e_q/m ≤ 0.8 (**A**, 72 matrices, 1.0–9.4M edges), plus a held-out gate set (**B**: all 7 with 0.8 < e_q/m ≤ 0.95 and 12 drawn with `random.Random(20261203)` from e_q/m > 0.95). Both lists (`matrices-A.txt`, `matrices-B.txt`) were fixed before any timing. `inputs.csv` holds the census values, archive and `.sg` digests, and GAP reference counts (`../prepare.py`). Matrices stored as `general` or complex `Hermitian` are read as their symmetrized nonzero pattern, matching the census.

| Session | Where | Protocol | Data | Analysis |
|---|---|---|---|---|
| Desktop main | i7-12700K, 8 P-cores, RTX 4060 Ti | 7 processes × 3 rounds; Native, Raw, C-CPU, C-GPU, Rule; GAP, TriBIT | `session/` | `analysis/` |
| H100 main (P10) | Nano5 hgpn02, 12 cores | same + Raw-P and BTC-TC | `../results/p10-AB-20261203T093318Z/` | `…/analysis/` |
| Desktop per-vertex | desktop | 5 processes × 3 rounds; scalar (atomics), scalar (per-thread counters), quotient (`../local.cpp`); A, B and the 14 cohort matrices | `local-session/` | `local-analysis/` |
| H100 per-vertex (P11) | Nano5 | same on A and B | `../results/p11-*/` | `…/analysis/` |
| H100 hashing (P12) | Nano5 | our build vs parallel hash discovery, 31 symmetric-stored A matrices with m ≥ 4M, 5 processes | `../results/p12-*/` | `analyze_hash.py` → `…/analysis/` |

Reproduce: `bash run.sh` and `bash local-run.sh` (desktop), `../nano5/p10-broad.sbatch` and `../nano5/p11-local.sbatch` (H100), then `analyze.py` and `analyze_local.py`, then `../../novelty/paper/broad_table.py`.

## Results

All 9,555 desktop and 11,466 H100 counts exact; every per-vertex run agreed vertex by vertex across all three arms.

| | Desktop | H100 |
|---|---|---|
| Contraction beats best uncontracted (Native, Raw), A | 65/72, 1.46× [1.43, 1.49] | 67/72, 1.69× [1.68, 1.71] |
| … m ≥ 4M (32) | 32/32, 1.51× | 32/32, 2.07× |
| … m < 4M (40) | 33/40, 1.42× | 35/40, 1.44× |
| Best public / oracle, A | 6.89 | 7.41 |
| Raw-P beats contraction, A | — | 26/72 (21 of them m < 4M) |
| Gate decision matches hindsight, A+B | 85/91 | 84/91 |
| Rule / oracle, A; B | 1.13; 1.98 | 1.17; 2.07 |
| Per-vertex best scalar / quotient, A | 2.82× [2.75, 2.90], 69/72 | 2.85× [2.84, 2.85], 63/72 |
| … m ≥ 4M (32) | 3.39×, 32/32 | 4.44×, 32/32 |

**Losses.** Every contraction loss on A has at most 2.2M edges (desktop: 7, the worst TSC_OPF_1047, 0.26 ms native, 4× slower contracted; H100: 5). The Rule's large loss on B comes from four skewed-degree matrices (TSOPF_FS_b39_c30, com-Youtube, Spielman_k200, para-10) on which the raw GPU kernel is 4.9–366× slower than Native on both platforms; without them Rule/oracle on B is 1.04 (desktop) and 1.03 (H100). Every per-vertex loss on A also has at most 2.2M edges (desktop 3, H100 9). Forced per-vertex contraction on incompressible inputs is 1.1–13× slower.

**Hashing (P12).** Our whole build is faster than the hash table's discovery step alone on 29 of 31 matrices (2.75× geometric mean, 0.75–4.52×; hashing wins on crankseg_1 and crankseg_2). Consecutive quotients keep 1.01–1.78× the edges of exact ones (1.15× geometric mean).
