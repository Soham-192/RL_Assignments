### A. Mean route length (LU) on Aug-Oct test waves, provided layouts

| layout    |   S-shape |   Largest-gap |   Nearest-neighbour |   Soft-Q (greedy) | Soft-Q vs best heuristic   |
|:----------|----------:|--------------:|--------------------:|------------------:|:---------------------------|
| Random    |      3140 |          3784 |                3525 |              3153 | 0.4%                       |
| Class     |      2704 |          2880 |                2554 |              2377 | -6.9%                      |
| Dedicated |      3362 |          3916 |                3608 |              3246 | -3.5%                      |
| Hybrid    |      2418 |          2496 |                2810 |              2355 | -2.6%                      |

### B. Gap to the exact optimum (%), 400 sampled test waves; exact subset = waves with <= 16 item groups

| layout                 | share solved exactly   |   S-shape |   Largest-gap |   Nearest-neighbour |   Soft-Q (greedy) |   Soft-Q (best of 16) |   OR-Tools (large waves) vs best known |
|:-----------------------|:-----------------------|----------:|--------------:|--------------------:|------------------:|----------------------:|---------------------------------------:|
| Random                 | 79%                    |      13.4 |          26.5 |                22.2 |              10.4 |                   6.3 |                                    1.3 |
| Class                  | 79%                    |      37   |          42.6 |                18.2 |              10.4 |                   6.1 |                                    1.4 |
| Dedicated              | 80%                    |      12.9 |          28   |                17.7 |               8.1 |                   4.1 |                                    0.9 |
| Hybrid                 | 79%                    |      16.6 |          18.6 |                29.9 |              11.6 |                   6.8 |                                    2.5 |
| Historical (as picked) | 89%                    |       1.9 |          13.1 |                 3.2 |               2.8 |                   1.6 |                                    0   |

### C. Route length reduction vs the provided layout (%), real Aug-Oct waves, Soft-Q router (layout evaluations in brackets; Hybrid was not used in PPO training)

|           |   RL-greedy (0) |   RL-best-of-9 (9) |   SA-10 (10) |   SA-100 (100) |   SA-1000 (1000) |   RL-proposal-HC-100 (100) |   Uniform-HC-100 (100) |   RL+SA-100 (109) |
|:----------|----------------:|-------------------:|-------------:|---------------:|-----------------:|---------------------------:|-----------------------:|------------------:|
| Random    |             2.4 |                4   |          0.9 |            9   |             14.5 |                        6.7 |                    8.1 |               9.6 |
| Class     |             0.8 |                1.7 |          0   |            2.4 |              1.7 |                        1.8 |                    1.4 |               1.5 |
| Dedicated |             1.6 |                5.6 |          1.5 |            7.7 |             13.5 |                        7.5 |                    5.8 |               9.1 |
| Hybrid    |             0.7 |                0.7 |         -1.7 |            0.6 |              2.8 |                        0.6 |                   -1   |               0.1 |

### D. Where the savings come from (reduction vs the same layout routed by S-shape)

| start layout   |   base + S-shape (LU) | routing only: Soft-Q   | slotting only: SA-1000 + S-shape   | both   |
|:---------------|----------------------:|:-----------------------|:-----------------------------------|:-------|
| Random         |                  3140 | -0.4%                  | 13.5%                              | 14.2%  |
| Class          |                  2704 | 12.1%                  | 3.0%                               | 13.6%  |
| Dedicated      |                  3362 | 3.5%                   | 16.1%                              | 16.5%  |
| Hybrid         |                  2418 | 2.6%                   | 3.3%                               | 5.4%   |

Best combination overall: **Hybrid + SA-1000 with Soft-Q (greedy)**, 2289 LU, 27.1% shorter than Random + S-shape (3140 LU).

### E. Sensitivity of conclusions to the data assumptions (nearest-neighbour router, 800 test waves)

| check                               | ranking of provided layouts (best first)   | SA-1000 improvement                                        |
|:------------------------------------|:-------------------------------------------|:-----------------------------------------------------------|
| depot=CC-01                         | Class < Hybrid < Random < Dedicated        | Random: 13.1%, Class: 2.1%, Dedicated: 8.8%, Hybrid: 1.1%  |
| depot=LC-01                         | Class < Hybrid < Random < Dedicated        | Random: 17.1%, Class: 2.8%, Dedicated: 12.4%, Hybrid: 0.4% |
| depot=RC-01                         | Class < Hybrid < Random < Dedicated        | Random: 9.0%, Class: 2.1%, Dedicated: 6.9%, Hybrid: 0.6%   |
| z=floor (penalty 200 LU/floor)      | Hybrid < Class < Random < Dedicated        | -                                                          |
| coverage=own items (not common set) | Class < Hybrid < Random < Dedicated        | -                                                          |

### F. Inference time per wave (ms, one CPU core unless stated)

|                                  |   ms / wave |
|:---------------------------------|------------:|
| S-shape                          |        0.8  |
| Largest-gap                      |        0.8  |
| Nearest-neighbour                |        0.2  |
| Soft-Q (greedy)                  |        3.8  |
| Soft-Q (best of 16)              |       62.09 |
| Optimum (DP / OR-Tools, 8 procs) |      141.46 |
