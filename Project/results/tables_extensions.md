### G. Routing agent: candidate limit K (gap to exact optimum %, 400 test waves)

| config                     |   Random greedy gap% |   Class greedy gap% |   Dedicated greedy gap% |   Hybrid greedy gap% |   mean greedy gap% |   mean best-of-16 gap% |   greedy ms/wave |
|:---------------------------|---------------------:|--------------------:|------------------------:|---------------------:|-------------------:|-----------------------:|-----------------:|
| K=3 net @ K=3              |                 10.4 |                10.4 |                     8.1 |                 11.6 |               10.2 |                    5.8 |              6.4 |
| K=3 net @ K=5              |                 10.2 |                12.8 |                     8.9 |                 11.8 |               10.9 |                    5.8 |              7.5 |
| K=3 net @ K=8              |                 10.7 |                19.3 |                     8.6 |                 12.4 |               12.7 |                    7.1 |              8   |
| K=3 net @ K=all            |                 11   |                29.2 |                     8.6 |                 15.5 |               16.1 |                   10   |              9.4 |
| K=6 fine-tuned net @ K=6   |                  9.9 |                10.3 |                     7.7 |                 10.9 |                9.7 |                    5.8 |              8.1 |
| K=6 fine-tuned net @ K=all |                 10.6 |                12.5 |                     7.8 |                 12.4 |               10.8 |                    6.4 |             10   |

### H. Slotting policies v1 / v2 (multi-swap, longer) / v3 (+ soft-Q reward): route reduction vs provided layout (%), real Aug-Oct waves, soft-Q router

|                        |   Random |   Class |   Dedicated |   Hybrid |
|:-----------------------|---------:|--------:|------------:|---------:|
| SA-1000                |     14.5 |     1.7 |        13.5 |      2.8 |
| v1 greedy              |      2.4 |     0.8 |         1.6 |      0.7 |
| v1 best-of-9           |      4   |     1.7 |         5.6 |      0.7 |
| v1 RL-proposal-SA-1000 |     14.8 |     1.7 |        14.2 |      2.6 |
| v1 RL+SA-1000          |     15.5 |     2.9 |        13.7 |      3   |
| v2 greedy              |      0.5 |     0.2 |         2.8 |     -0.3 |
| v2 best-of-9           |      5.7 |     1.3 |         6.4 |     -1.3 |
| v2 RL-proposal-SA-1000 |     15.4 |     2.4 |        14.1 |      3   |
| v2 RL+SA-1000          |     16.3 |     2   |        13.4 |      1.8 |
| v3 greedy              |     -0.8 |     0.6 |         2.9 |     -0.1 |
| v3 best-of-9           |      5.3 |     2.3 |         8.2 |      0.7 |
| v3 RL-proposal-SA-1000 |     15.9 |     1.8 |        13.8 |      2.7 |
| v3 RL+SA-1000          |     16.7 |     2.9 |        13.8 |      2   |

### I. Large budget (1,000 evaluations), 3 SA seeds: mean +- std reduction (%), real Aug-Oct waves

|                        | Random      | Class      | Dedicated   | Hybrid     |
|:-----------------------|:------------|:-----------|:------------|:-----------|
| SA-1000                | 15.1 +- 0.4 | 2.7 +- 0.7 | 13.3 +- 0.6 | 2.8 +- 0.1 |
| v1 RL-proposal-SA-1000 | 15.2 +- 0.3 | 2.6 +- 0.6 | 14.3 +- 0.1 | 2.5 +- 0.2 |
| v3 RL+SA-1000          | 16.1 +- 0.6 | 2.4 +- 0.4 | 14.0 +- 0.3 | 2.4 +- 0.3 |

### J. Order batching: walking saved vs the warehouse's historical waves (%), 49 Aug-Oct days, every cart routed by soft-Q

| method       |   Random |   Class |   Dedicated |   Hybrid |   carts/day |
|:-------------|---------:|--------:|------------:|---------:|------------:|
| Historical   |      0   |     0   |         0   |      0   |        52.1 |
| FCFS         |     -9.6 |    -8.6 |       -10.2 |    -11.7 |        60.7 |
| Seed         |      1.7 |     1.4 |         2.2 |      0.2 |        53.7 |
| RL greedy    |      6.8 |     8.3 |         5.1 |      4.6 |        52.8 |
| RL best-of-8 |      6.8 |     8.4 |         5.1 |      4.8 |        52.8 |
