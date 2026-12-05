# Energy-Based Models and Reinforcement Learning for Storage Assignment and Picker Routing in a Footwear Warehouse

Soham Ghosh (BL.SC.P2DSC25025), Sai Pranav (BL.SC.P2DSC25026). Reinforcement Learning semester project, Amrita School of Computing, Bengaluru.

All numbers below are produced by the scripts in `scripts/` and stored in `results/`.
Distances are in **layout units (LU)**; 1 LU is most likely 1 dm (see §2), so 1,000 LU ≈ 100 m.

---

## 1. Summary

We built a simulator of the warehouse in the dataset of de Assis et al. (2025) and combined it with three learned components:

| Component | Method | Main result (Aug–Oct 2023, unseen) |
|---|---|---|
| Demand model | Restricted Boltzmann machine (energy-based), persistent CD | Reproduces pairwise co-ordering: covariance correlation **0.875** with test months, vs **0.878** for the real training months and **≈0** for an independent-products model |
| Routing agent | Soft Q-learning, Boltzmann policy π ∝ exp(Q/α), attention over candidate stops | **8–12 %** above the exact optimum (greedy), **4–7 %** with best-of-16 sampling. S-shape is 13–37 % and largest-gap 19–43 % above. Shortest mean route of all routers on 3 of 4 layouts; 3.8 ms per wave |
| Slotting agent | PPO over reference-swap moves, RBM samples as training demand | With 9 layout evaluations it beats simulated annealing with 10 on all four layouts, including the held-out Hybrid layout. With ≥100 evaluations, SA is better |
| Combined | Learned layout + learned router | Hybrid + SA-1000 slotting + Soft-Q routing: **2,289 LU per wave**, **27.1 % shorter** than Random layout + S-shape (3,140 LU) |
| Batching agent (§9.3) | PPO, attention over unassigned orders | **4.6–8.4 % less walking** than the warehouse's own waves on 49 test days; seed heuristic 0.2–2.2 % |
| Slotting + search (§9.2) | Multi-swap PPO, soft-Q-router reward, RL inside SA | At 1,000 evaluations beats plain SA on Random and Dedicated (3 seeds); slightly behind on Class and Hybrid |

The routing agent and demand model fully meet their objectives. The slotting agent works and generalises to an unseen layout, but as a standalone optimiser it is only competitive at small search budgets. This is the risk the synopsis anticipated, and simulated annealing on the same moves quantifies how much improvement is available.

---

## 2. Data limitations and how each one was handled

The checks are in `scripts/s1_data_and_simulator.py`, and every assumption is a named constant in `src/whrl/config.py`.

| # | Limitation found in the dataset | Handling | Effect on conclusions (sensitivity, Table E) |
|---|---|---|---|
| 1 | Navigation file has points but **no edges**, and is truncated: 44 points, the right aisle RC stops at RC-08 | The graph follows the dataset's own plotting code: points sharing x are joined (3 cross aisles) and points sharing y are joined (17 picking aisles). RC is extended to the bottom, since `RC-01…05` appear as real WMS location codes and no rack sits there. The closed-form distance matches Dijkstra on the explicit NetworkX graph with **max error 0.0** | – |
| 2 | **Units**: README says metres, but bays are 16 apart and y spans 1,440 | Everything is reported in LU; 1 LU ≈ 1 dm is indicative only | Only relative comparisons are made |
| 3 | **Depot** not given | Assumed at CC-01 (bottom of central aisle) | Re-run with LC-01 and RC-01: layout ranking unchanged, SA still improves every layout |
| 4 | **z**: the notebook calls it "floor", but z = 1 and z = 2 share identical (x, y) and codes differ only in the level digit | Treated as rack level (no extra travel); 2,292 locations → **466 pick stops** | Re-run with z as floors (200 LU per floor change via a lift at the depot): bottom two layouts unchanged, top two (Class, Hybrid) swap |
| 5 | Layout cells are **reference;size**, not reference;quantity as the README states; no stock levels | Layouts are modelled at reference-size level; every location holding a reference-size can supply it | Stock-outs are out of scope |
| 6 | Layouts **do not cover all demand** (units: Random 88.7 %, Class 91.9 %, Dedicated 93.3 %, Hybrid 93.8 %) | All layouts are compared on the **common set** of reference-sizes all four hold (83.5 % of units, 2,907 items); 642 waves (6.6 %) become empty and are dropped | Re-run with each layout on all items it holds: same ranking |
| 7 | 48–49 layout locations and 22 historical pick codes **have no coordinates** (`EX-*`, `C-0xx`, `ZN-COR`, …) | Dropped; counts logged in `results/data_stats.json` | – |
| 8 | **No provided layout matches the real warehouse** (13 % of historical picks agree with Random) | Each wave's items are re-mapped onto whichever layout is scored. Historical locations appear only in an "as picked" reference row | – |
| 9 | Demand is at reference level but layouts at reference-size level; waves are filled to the cart capacity (median 24 units) | The RBM models references; sizes and units are sampled from each reference's historical blocks, then trimmed or filled to a sampled cart size | Synthetic waves: 10.8 reference-sizes per wave vs 11.9 real |
| 10 | "Swap two products" is undefined when a reference spans many 18-slot locations | Swap move defined in §3.5; preserves capacity, sizes and the spreading of items across locations | – |
| 11 | No real routes or times | Evaluation uses simulated distance only | Scope limit |

![navigation graph](results/figures/navigation_graph.png)

---

## 3. Method

### 3.1 Stage 1: data (`src/whrl/data.py`)
- **Size:** 9,707 waves and 32,634 orders between 5 Jan and 19 Oct 2023.
- **Split by date:** waves up to July for training (7,159), August–October for testing (2,548, of which 2,438 are non-empty after the coverage rule).
- **Routing-agent validation:** July is held out from routing training and used for model selection.

### 3.2 Stage 2: simulator (`src/whrl/sim.py`, `src/whrl/routers.py`)
**Instances.** A wave becomes a set of items, and each item can be picked at any stop that stores it. In the provided layouts an item is stored at a median of 4–9 locations. A route must visit at least one stop for every item, so this is a set-covering / generalised TSP. Items with identical candidate sets are merged, which leaves a median of 12 item groups per wave.

**Baselines.**
- **S-shape and largest-gap**, block-wise for this two-block layout after Roodbergen & de Koster. Pick locations are chosen by a greedy aisle cover.
- **Nearest-neighbour.**
- **Exact dynamic programming**: Held-Karp over item subsets with state (covered set, last stop). It is tractable up to 16 item groups, which covers 79–80 % of test waves.
- **OR-Tools**: routing with one disjunction per item over copies of its stops, using guided local search for 3 s.

For waves too large for the DP, the reference is the best route found by any method ("best known"). OR-Tools alone is not reliable here: on a 14-group wave it was 10.6 % above the exact optimum.

### 3.3 Stage 3: soft Q-learning router (`src/whrl/softq.py`)
**MDP.**
- **State:** current stop, remaining items, and candidate stops.
- **Action:** move to a candidate stop; this picks every remaining item stored there.
- **Reward:** −distance / 1000, with the walk back to the depot added on the last step.

**Candidates.** Each step considers only the 3 nearest stops of each remaining item. Without this pruning the candidate sets averaged 81 stops (max 241); with it, about 21.

**Features and network.**
- 13 features per candidate: distances to the current stop and the depot, relative position, number of remaining items covered, uniqueness, nearest other candidate, and so on.
- A 2-layer Transformer encoder runs over the candidate set, followed by a Q head per candidate.

**Training.**
- Policy: π(a|s) ∝ exp(Q(s,a)/α).
- Target: y = r + V(s′) with V(s′) = E_π[Q_target(s′,·)] + α·H(π(·|s′)). When the policy comes from the same Q, this equals α·logsumexp(Q/α); here the online network gives π and the target network gives Q, as in double Q-learning.
- α is annealed from 0.05 to 0.003. The run uses a replay buffer (60k), Polyak target updates and 2,000 iterations of 32 episodes on Jan–Jun waves mapped onto all four layouts (23,296 instances), about 40 min on CPU.

**Inference.** Greedy, or the best of 16 Boltzmann samples.

![routing training](results/figures/routing_training.png)

### 3.4 Stage 4: RBM demand model (`src/whrl/rbm.py`)
**Model.** Energy E(v,h) = −aᵀv − bᵀh − vᵀWh with 190 visible units (references seen in training) and 64 hidden units, trained with persistent CD-5 for 300 epochs (Adam, L2 on W).

**Sampling.** Gibbs chains run with 1,000 burn-in steps and thinning of 20. Each sampled reference set becomes a full wave: every reference draws a historical (size, units) block, then the wave is trimmed or filled to a cart size drawn from the training distribution. Trimming reduces multiplicities before dropping items.

**Uses.**
- The pairwise co-occurrence of RBM samples is a feature of the slotting agent's state.
- RBM samples are the slotting agent's training and selection demand; no real test data is used.

### 3.5 Stage 5: slotting agent (`src/whrl/slotting.py`)
**Scope.** Re-slot the **top-30 references** by Jan–Jul demand, which cover 66.7 % of picked units. Their slots in the base layout form the pool; all other slots stay fixed.

**Move.** swap(A, B): let m = min(|slots A|, |slots B|). The smaller reference's m slots are exchanged with m slots of the larger one, chosen at evenly spaced quantiles of its depot-distance order. The smaller reference thus takes over the larger one's spatial footprint, and capacity, sizes and replication are preserved.

A first design rebuilt each layout so that every reference was stored contiguously. That made layouts **10–60 % worse** than the originals, because it removed the replication of items across locations that lets pickers find a nearby copy. It was discarded.

**MDP.**
- **State:** per-reference features (demand, mean and 10th-percentile depot distance, centroid, slot count, co-occurrence-weighted distance to partners from the RBM) and pair features.
- **Action:** one of 435 swaps, or no-op.
- **Reward:** the % reduction in mean nearest-neighbour route length on 64 RBM-sampled waves, fixed within an episode (common random numbers).
- **Horizon:** 16 steps.

The fast deterministic router is used here deliberately, so that slotting training doesn't depend on the noisy learned router. The RL router is used at evaluation.

**Agent.** PPO (clip 0.2, entropy 0.01) with an attention encoder over references and a pair-scoring head; 960 episodes (≈28 min). It trained on the **Random, Class and Dedicated** layouts; **Hybrid was held out**.

**Baselines and RL variants**, all on the same 96 RBM selection waves:
- **SA** with the same swap move at 10, 100 and 1,000 evaluations.
- **Uniform hill-climbing** with 100 evaluations.
- **RL variants:** greedy rollout (0 evaluations); best of 9 rollouts; the policy used as a learned proposal distribution in hill-climbing (100 evaluations); RL warm start plus SA-100.

---

## 4. Results (all on Aug–Oct 2023 test waves)

### A. Routing on the provided layouts: mean route length (LU)

| layout    |   S-shape |   Largest-gap |   Nearest-neighbour |   Soft-Q (greedy) | Soft-Q vs best heuristic   |
|:----------|----------:|--------------:|--------------------:|------------------:|:---------------------------|
| Random    |      3140 |          3784 |                3525 |              3153 | +0.4%                      |
| Class     |      2704 |          2880 |                2554 |              2377 | −6.9%                      |
| Dedicated |      3362 |          3916 |                3608 |              3246 | −3.5%                      |
| Hybrid    |      2418 |          2496 |                2810 |              2355 | −2.6%                      |

No single heuristic is best everywhere: nearest-neighbour is best on Class, S-shape on the others. The soft-Q router is best or within 0.4 % of the best on every layout.

### B. Gap to the exact optimum (%), 400 sampled test waves (exact subset = ≤ 16 item groups)

| layout                 | solved exactly   |   S-shape |   Largest-gap |   Nearest-neighbour |   Soft-Q (greedy) |   Soft-Q (best of 16) |   OR-Tools (large waves) vs best known |
|:-----------------------|:-----------------|----------:|--------------:|--------------------:|------------------:|----------------------:|---------------------------------------:|
| Random                 | 79%              |      13.4 |          26.5 |                22.2 |              10.4 |                   6.3 |                                    1.3 |
| Class                  | 79%              |      37.0 |          42.6 |                18.2 |              10.4 |                   6.1 |                                    1.4 |
| Dedicated              | 80%              |      12.9 |          28.0 |                17.7 |               8.1 |                   4.1 |                                    0.9 |
| Hybrid                 | 79%              |      16.6 |          18.6 |                29.9 |              11.6 |                   6.8 |                                    2.5 |
| Historical (as picked) | 89%              |       1.9 |          13.1 |                 3.2 |               2.8 |                   1.6 |                                    0.0 |

The "as picked" row forces every historical location of the wave to be visited, leaving no choice of location. In that easier, fixed-location setting all methods are close to optimal; most of the gaps above come from choosing which copy of an item to pick, which the soft-Q agent handles best. On the full test set Soft-Q is marginally worse than S-shape on Random (+0.4 %, Table A), but on this 400-wave sample it is better (10.4 % vs 13.4 %), so the two are effectively tied on that layout.

### C. Slotting: route-length reduction vs the provided layout (%), real test waves, Soft-Q router

Layout evaluations used are in brackets. Hybrid was not used in PPO training.

|           |   RL-greedy (0) |   RL-best-of-9 (9) |   SA-10 (10) |   SA-100 (100) |   SA-1000 (1000) |   RL-proposal-HC-100 (100) |   Uniform-HC-100 (100) |   RL+SA-100 (109) |
|:----------|----------------:|-------------------:|-------------:|---------------:|-----------------:|---------------------------:|-----------------------:|------------------:|
| Random    |             2.4 |                4.0 |          0.9 |            9.0 |             14.5 |                        6.7 |                    8.1 |               9.6 |
| Class     |             0.8 |                1.7 |          0.0 |            2.4 |              1.7 |                        1.8 |                    1.4 |               1.5 |
| Dedicated |             1.6 |                5.6 |          1.5 |            7.7 |             13.5 |                        7.5 |                    5.8 |               9.1 |
| Hybrid    |             0.7 |                0.7 |         −1.7 |            0.6 |              2.8 |                        0.6 |                   −1.0 |               0.1 |

- **Small budgets:** PPO best-of-9 beats SA-10 on all four layouts, and the greedy policy (no evaluations at all) improves every layout, including the unseen Hybrid. The policy learned transferable slotting knowledge.
- **Policy as proposer:** at 100 evaluations, sampling swaps from the PPO policy beats uniform proposals on 3 of 4 layouts (Class, Dedicated and the held-out Hybrid) but not on Random.
- **Large budgets:** with 100–1,000 evaluations, simulated annealing finds the best layouts. The PPO policy, trained for about 15k decisions, does not replace search.
- **Selection vs test:** improvements chosen on RBM samples carry over to real test waves (e.g. Random: 17.6 % on RBM waves → 14.5 % on real waves). The demand model is a usable stand-in for future demand.

![slotting budget](results/figures/slotting_budget.png)

### D. Where the savings come from (reduction vs the same layout routed by S-shape)

| start layout   |   base + S-shape (LU) | routing only: Soft-Q   | slotting only: SA-1000 + S-shape   | both   |
|:---------------|----------------------:|:-----------------------|:-----------------------------------|:-------|
| Random         |                  3140 | −0.4%                  | 13.5%                              | 14.2%  |
| Class          |                  2704 | 12.1%                  | 3.0%                               | 13.6%  |
| Dedicated      |                  3362 | 3.5%                   | 16.1%                              | 16.5%  |
| Hybrid         |                  2418 | 2.6%                   | 3.3%                               | 5.4%   |

Which decision matters depends on the starting point:
- **Random and Dedicated:** poorly slotted layouts, where slotting gives most of the saving.
- **Class:** already slotted by demand, where better routing gives most of the saving.
- **Combined:** the best combination, Hybrid + SA-1000 + Soft-Q (2,289 LU), is **27.1 %** shorter than Random + S-shape.

![layout x router](results/figures/layout_router_test.png)

### E. Sensitivity to the data assumptions (nearest-neighbour router, 800 test waves)

| check                               | ranking of provided layouts (best first)   | SA-1000 improvement                                        |
|:------------------------------------|:-------------------------------------------|:-----------------------------------------------------------|
| depot=CC-01 (default)               | Class < Hybrid < Random < Dedicated        | Random 13.1%, Class 2.1%, Dedicated 8.8%, Hybrid 1.1%  |
| depot=LC-01                         | Class < Hybrid < Random < Dedicated        | Random 17.1%, Class 2.8%, Dedicated 12.4%, Hybrid 0.4% |
| depot=RC-01                         | Class < Hybrid < Random < Dedicated        | Random 9.0%, Class 2.1%, Dedicated 6.9%, Hybrid 0.6%   |
| z = floor (200 LU per floor)        | Hybrid < Class < Random < Dedicated        | –                                                          |
| coverage = each layout's own items  | Class < Hybrid < Random < Dedicated        | –                                                          |

The conclusions don't depend on the assumed depot, the coverage rule or the interpretation of z. Only the order of the two good layouts (Class, Hybrid) is sensitive, and that order also depends on the router (Table A).

### F. Inference time per wave

| method | ms / wave |
|---|---:|
| S-shape / largest-gap | 0.8 |
| Nearest-neighbour | 0.2 |
| **Soft-Q (greedy)** | **3.8** |
| Soft-Q (best of 16) | 62 |
| Exact DP / OR-Tools (8 processes) | 141 (≈1.1 s on one core) |

The soft-Q router gives near-optimal routes in one forward pass per step, about 300× faster than the exact or OR-Tools reference on a single core.

### Demand model validation (Objective 3)

| metric (vs Aug–Oct real waves) | RBM | independent products | Jan–Jul real waves (ceiling) |
|---|---|---|---|
| references per wave, KS distance | **0.039** | 0.191 | 0.064 |
| product frequency, Pearson | 0.974 | 0.978 | 0.978 |
| pair co-occurrence, Pearson | **0.953** | 0.918 | 0.959 |
| pair covariance (co-ordering beyond chance), Pearson | **0.875** | −0.007 | 0.878 |
| reference-sizes per wave (mean real 11.9) | 10.8 (KS 0.12) | – | – |
| units per wave (mean real 23.0) | 22.0 (KS 0.11) | – | – |

![demand model](results/figures/demand_model_validation.png)

---

## 5. Example route

The routes below are for one test wave on the Hybrid layout. In this example S-shape happens to match the OR-Tools route (1,994 LU) and Soft-Q is 19 % longer. Per wave, the ranking of methods varies; Tables A and B give the averages.

![routes](results/figures/warehouse_routes.png)

In the figure above the three routes nearly overlap (they are drawn slightly offset). Most black dots are candidate stops, not required stops: each item group can be picked at any of several locations, and a route visits only one per group. The good routes pick copies near the depot, so they stay in the lower-left of the warehouse.

### 5.1 Why the routers differ: case studies (`scripts/s12_route_figures.py`)

To see when and why the methods diverge, 145 Hybrid test waves were routed with S-shape, Soft-Q (greedy) and OR-Tools (1 s limit). The reference for each wave is the shortest of the three routes ("best known"), so the gaps here are not directly comparable with Table B, which measures against the exact optimum. Per-wave results are in `results/route_case_study.csv`.

Three waves were picked automatically. Each panel shows one method's route. Chosen stops are coloured and numbered in visit order, and unused candidates are faded.

**Tie (wave 42970, 15 item groups).** Every pick fits in two aisles, so all three routers reach 2,234 LU. They choose different stops and orders but follow the same outer loop. Waves like this explain why the example routes above overlap.

![tie case](results/figures/route_panels_tie.png)

**Soft-Q longer (wave 42342, 10 item groups).** S-shape and OR-Tools stay in two aisles (1,994 LU). Soft-Q takes a far copy of one item (y ≈ 840) and enters four aisles, giving 2,890 LU (+45 %). This is the same failure seen in the example wave above.

![Soft-Q loss](results/figures/route_panels_softq_loss.png)

**Soft-Q shorter (wave 42425, 11 item groups).** S-shape's greedy aisle cover picks a copy at the far end of the warehouse (y ≈ 1,290): 3,314 LU (+69 %). Soft-Q picks closer copies and finds the shortest route of the three (1,962 LU), beating OR-Tools at its 1 s limit (2,066 LU).

![Soft-Q win](results/figures/route_panels_softq_win.png)

**How typical are these cases?** Over the 145 waves, the mean gap to the best known route is 15.0 % for S-shape and 10.9 % for Soft-Q. S-shape ties the best route on 21 % of waves and Soft-Q on 19 %. Wave by wave, Soft-Q is shorter than S-shape on 73 waves, longer on 62 and equal on 10. So Soft-Q's lower average comes from fewer very bad routes, not from winning every wave.

![gap distribution](results/figures/route_gap_distribution.png)

By wave size, Soft-Q's advantage is largest on small waves (≤ 5 groups: 4.6 % vs 15.0 %) and narrower at 6–20 groups. Only 5 sampled waves have more than 20 groups; on those, S-shape is better (5.5 % vs 8.4 %). The extra distance comes mostly from which copy of an item is picked, which sets the aisles entered. On average S-shape enters the fewest aisles (2.1 per wave) but often picks distant copies. Soft-Q enters more aisles than OR-Tools (3.1 vs 2.8).

![route choice statistics](results/figures/route_choice_stats.png)

---

## 6. Objectives: what was achieved

| Objective | Status |
|---|---|
| 1. Simulator from coordinates and navigation points | Done. Graph verified against NetworkX; all assumptions explicit and tested (Table E) |
| 2. Soft Q-learning router vs heuristics and exact optimum | Done. Best or tied-best mean route on every layout; 8–12 % from optimal (4–7 % best-of-16) vs 13–43 % for S-shape and largest-gap |
| 3. EBM of wave contents, validated | Done. Matches real co-ordering structure as well as real historical data does |
| 4. RL slotting agent vs simulated annealing | Done. Generalises to an unseen layout and wins at small budgets; SA wins at large budgets |
| 5. Every layout × every router on held-out months | Done. 36 layouts × 4 routers on 2,438 waves, plus the optimum study on 400 waves |
| Extension: order batching with RL | Done (§9.3). PPO agent best of all methods, 4.6–8.4 % below historical waves |

## 7. Limitations and next steps
- Distances are simulated: there are no real routes or times, the scale is uncertain, and the depot is assumed.
- Stock quantities and replenishment are not modelled.
- The PPO slotting policy alone does not match SA with 1,000 evaluations; it helps when used inside search (§9.2). A reward from the exact router was not tried: about 0.5 s per wave makes training take over a day on CPU.
- The router's action pruning (3 nearest stops per item) costs about half a point of gap; a K = 6 fine-tuned network recovers it (§9.1).
- Batching is offline per day (all of a day's orders known in advance); real-time order arrival and due times are not modelled (§9.3).

## 8. Reproducing
See [README.md](README.md). Every random seed is fixed. Full pipeline on a 12-thread CPU without a GPU: about 2.5 h.
The extensions in §9 add about 3.5 h. The route case-study figures (§5.1) come from `scripts/s12_route_figures.py` (about 3 min). An interactive app (`app/app.py`, see README) runs every trained model on any wave, layout or day.

---

## 9. Extensions: the four next steps, carried out

All numbers are on the Aug–Oct 2023 test data. Tables G–J are in `results/tables_extensions.md`.

| Next step | What was done | Result |
|---|---|---|
| Raise the router's candidate limit K | K = 3 net evaluated at K = 5, 8, all; a K = 6 net fine-tuned for 600 iterations | Small gain, only with retraining: greedy gap 10.2 % → 9.7 %, about 25 % slower |
| Multi-swap slotting policy, longer training | Each action = up to 4 swaps (Plackett–Luce sampling without replacement); +2,000 episodes | Mixed on its own; useful once combined with the new reward |
| Reward from a stronger router | 300 episodes with the soft-Q router as reward (the exact router costs ~0.5 s per wave, >1 day of training on CPU) | Best-of-9 policy layouts beat the original policy on 3 layouts and tie on Hybrid |
| Close the gap to SA at 1,000 evaluations | RL as a proposal distribution inside SA, or RL layout as SA start | Beats SA on Random and Dedicated over 3 seeds; slightly behind on Class and Hybrid |
| Order batching | PPO batching agent vs historical waves, FCFS and the seed heuristic | **4.6–8.4 % less walking than the warehouse's own waves**; seed heuristic 0.2–2.2 % |

### 9.1 Routing agent: candidate limit K (400 test waves, gap to exact optimum)

| Network @ K | Random | Class | Dedicated | Hybrid | Mean greedy gap | Mean best-of-16 gap | Greedy ms / wave* |
|---|---:|---:|---:|---:|---:|---:|---:|
| K=3 net @ K=3 (original) | 10.4 | 10.4 | 8.1 | 11.6 | 10.2 | 5.8 | 6.4 |
| K=3 net @ K=5 | 10.2 | 12.8 | 8.9 | 11.8 | 10.9 | 5.8 | 7.5 |
| K=3 net @ K=8 | 10.7 | 19.3 | 8.6 | 12.4 | 12.7 | 7.1 | 8.0 |
| K=3 net @ no limit | 11.0 | 29.2 | 8.6 | 15.5 | 16.1 | 10.0 | 9.4 |
| **K=6 fine-tuned @ K=6** | **9.9** | **10.3** | **7.7** | **10.9** | **9.7** | 5.8 | 8.1 |
| K=6 fine-tuned @ no limit | 10.6 | 12.5 | 7.8 | 12.4 | 10.8 | 6.4 | 10.0 |

\*Measured while other experiments shared the CPU, so absolute times are higher than Table F; compare rows with each other.

- A larger K without retraining makes routes worse: the network never learned to rank far-away copies, and on Class (many copies per item) the greedy gap triples.
- Fine-tuning at K = 6 (July validation 2,717 → 2,680 LU) improves the greedy gap on every layout. The gain is about half a point, so K = 3 already kept most optimal stops.

![router K](results/figures/routing_k_study.png)

### 9.2 Slotting: multi-swap policy, longer training, soft-Q-router reward

- **Policies:**
  - **v1:** the §3.5 policy.
  - **v2:** v1 plus a multi-swap action (up to 4 distinct swaps per step, 8 steps) and 2,000 more episodes.
  - **v3:** v2 fine-tuned for 300 episodes with the reward computed by the soft-Q router, the router used at test time.
- **Log-probability of a multi-swap action:** the Plackett–Luce probability of the ordered set, i.e. the product over picks of softmax(logits with earlier picks removed). With one swap it reduces to the original categorical policy (checked numerically).

Reduction in mean route length vs the provided layout (%), real test waves, soft-Q router:

| Method | Random | Class | Dedicated | Hybrid (unseen) |
|---|---:|---:|---:|---:|
| v1 best-of-9 | 4.0 | 1.7 | 5.6 | 0.7 |
| v2 best-of-9 | 5.7 | 1.3 | 6.4 | −1.3 |
| **v3 best-of-9** | 5.3 | **2.3** | **8.2** | 0.7 |
| v1 / v2 / v3 greedy | 2.4 / 0.5 / −0.8 | 0.8 / 0.2 / 0.6 | 1.6 / 2.8 / 2.9 | 0.7 / −0.3 / −0.1 |
| SA-1000 (seed 1) | 14.5 | 1.7 | 13.5 | 2.8 |

- v3 sampled layouts (best of 9) beat v1 on Random, Class and Dedicated and tie on Hybrid. Matching the training reward to the evaluation router helped more than multi-swap alone (v2), which hurt on Class and on the held-out Hybrid.
- Greedy rollouts of v2 and v3 are not better than v1: the multi-swap policy relies on sampling several candidates.
- On its own the policy still does not match SA with 1,000 evaluations.

**Large budget (1,000 layout evaluations), 3 SA seeds, mean ± std reduction (%):**

| Method | Random | Class | Dedicated | Hybrid |
|---|---|---|---|---|
| SA-1000 (uniform proposals) | 15.1 ± 0.4 | **2.7 ± 0.7** | 13.3 ± 0.6 | **2.8 ± 0.1** |
| SA with v1 policy as proposal (50 %) | 15.2 ± 0.3 | 2.6 ± 0.6 | **14.3 ± 0.1** | 2.5 ± 0.2 |
| SA started from v3 best-of-9 | **16.1 ± 0.6** | 2.4 ± 0.4 | 14.0 ± 0.3 | 2.4 ± 0.3 |

- On the two poorly slotted layouts, where slotting matters (Random, Dedicated), RL + search beats plain SA at equal budget by about 1 point, more than the seed spread.
- On Class and Hybrid (already demand-sorted, ≤ 3 % headroom) RL + search is 0.1–0.4 points behind. The policy's bias does not help where little improvement exists.
- So the gap at large budgets is closed where it matters, by using RL inside search. The policy alone does not close it.

### 9.3 Order batching (third decision)

**Setup** (from the data):
- A wave is one cart, and 75 % of waves hold exactly 24 units, so capacity = 24 units.
- Waves never mix days, so each day is batched separately.
- Orders over 24 units are pre-split into 24-unit chunks, as the warehouse does: 12 % of orders span several waves.

**PPO batching agent:**
- **State:** the open cart and every unassigned order. Per order: units, slack, the distance of its items to the cart's stops (mean and max), its own route length, distance to the depot and item count.
- **Action:** add a feasible order, or close the cart.
- **Reward:** −route length of a cart when it closes (nearest-neighbour).
- **Network:** a 2-layer attention encoder over the orders.
- **Training:** 3,000 episodes on 48-order windows of Jan–Jul days, all four layouts (17 min on CPU).

**Test:** all 49 Aug–Oct days, every cart routed by the soft-Q agent.

| Method | Random | Class | Dedicated | Hybrid | Carts / day |
|---|---:|---:|---:|---:|---:|
| Historical waves (warehouse) | 0 | 0 | 0 | 0 | 52.1 |
| FCFS (next-fit, order sequence) | −9.6 | −8.6 | −10.2 | −11.7 | 60.7 |
| Seed heuristic (de Koster et al.) | 1.7 | 1.4 | 2.2 | 0.2 | 53.7 |
| **RL batching agent (greedy)** | **6.8** | **8.3** | **5.1** | **4.6** | 52.8 |
| RL batching agent (best of 8) | 6.8 | 8.4 | 5.1 | 4.8 | 52.8 |

Values are walking saved vs the historical waves (%); positive is better.

- The RL agent walks 4.6–8.4 % less than the waves the warehouse actually formed, with about the same number of carts. It roughly triples the saving of the seed heuristic.
- Greedy rollout takes about 1 s per day.
- Caveat: historical waves sometimes exceed 24 units (1 % above 36), which if anything favours the historical baseline.

![batching](results/figures/batching.png)

### 9.4 Updated objectives

All three warehouse decisions now have an RL agent evaluated on unseen months:
- **Routing:** soft Q-learning, near-optimal.
- **Batching:** PPO, best of all methods tested.
- **Slotting:** PPO. Best used inside search; it beats SA at equal budget on the layouts with real headroom.
