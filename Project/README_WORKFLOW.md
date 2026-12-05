# Project workflow

How the pieces fit together, what each script reads and writes, and how to run, inspect or re-run any stage.
Results and discussion are in `REPORT.md`; the treatment of the z coordinate is in `README_Z_LEVELS.md`.

## 1. The idea in one picture

```
 raw dataset (CSV)                                                          Aug–Oct 2023 real waves
       │                                                                              │
       ▼                                                                              │
 Stage 1  data.py      clean, join layouts to coordinates, Jan–Jul / Aug–Oct split     │
       │                                                                              │
       ▼                                                                              │
 Stage 2  sim.py       aisle graph → 466 pick stops → distance matrix                  │
          routers.py   S-shape, largest-gap, nearest-neighbour, exact DP, OR-Tools     │
       │                                                                              │
       ├──────────────► Stage 3  softq.py     ROUTING agent (soft Q-learning)          │
       │                                                                              │
       ├──────────────► Stage 4  rbm.py       DEMAND model (RBM) → synthetic waves     │
       │                              │                                               │
       │                              ▼                                               │
       ├──────────────► Stage 5  slotting.py  SLOTTING agent (PPO) + simulated annealing│
       │                                                                              │
       └──────────────► Ext.     batching.py  BATCHING agent (PPO)                     │
                                       │                                              │
                                       ▼                                              ▼
                               Evaluation (s5, s8–s10): every layout × every router on unseen months
```

Three warehouse decisions, each with an RL agent:

| Decision | Agent | Trained on | Evaluated on |
|---|---|---|---|
| Routing: order of stops | Soft Q-learning, attention over candidate stops | Jan–Jun real waves (July = validation) | Aug–Oct real waves |
| Slotting: which product where | PPO over swap moves | RBM synthetic waves only; Hybrid layout held out | Aug–Oct real waves |
| Batching: which orders share a cart | PPO, attention over orders | Jan–Jul days | 49 Aug–Oct days |

The objective everywhere is walking distance in layout units (LU, probably decimetres).

## 2. Folder contents

```
README.md                 overview, layout, run commands
README_WORKFLOW.md        this file
README_Z_LEVELS.md        how z (rack level) is treated
REPORT.md                 full write-up, Tables A–J
Project_synopsis.pdf/.docx
requirements.txt          package versions used
Order Picking Dataset .../Order Picking Dataset .../   raw data (must stay at this path)
src/whrl/                 the library
scripts/                  one script per stage
notebooks/                one notebook per stage, outputs saved
results/                  tables, logs, figures/, cache/ (trained models, processed data)
```

## 3. Stages, scripts, inputs and outputs

Scripts run from the project root. Each one reads from and writes to `results/` (`results/cache/` for models
and processed data, `results/figures/` for plots).

| # | Script | Module(s) | Reads | Writes | CPU time |
|---|---|---|---|---|---|
| 1 | `s1_data_and_simulator.py` | data, sim, routers | raw CSVs | `cache/dataset.pkl`, `data_stats.json` | ~1 min |
| 2 | `s2_demand_model.py` | rbm | dataset | `cache/rbm.pt`, `cache/demand.pkl`, `demand_model_validation.json`, figure | few min |
| 3 | `s3_routing_agent.py 2000` | softq | dataset | `cache/softq_routing.pt`, `routing_training.json` | ~40–60 min |
| 4 | `s4_slotting.py 320`, then `s4_slotting.py 640 --warm` | slotting | dataset, `demand.pkl` | `cache/slot_policy.pt`, `slot_states.pkl`, `slot_meta.pkl`, `slotting_results.json` | ~1 h |
| 5 | `s5_evaluate.py` (`--quick` for a smoke test) | all | all of the above | `eval_layout_router.csv`, `eval_gap_to_optimum.csv`, `eval_summary.json` | ~30 min |
| 6 | `s6_figures.py`, `plot_warehouse_graph.py` | – | results | `figures/*.png` | 1 min |
| 7 | `s7_tables.py` | – | eval results | `tables.md` (Tables A–F of the report) | seconds |
| 8 | `s8_router_k.py 600` | softq | `softq_routing.pt` | `cache/softq_routing_k6.pt`, `routing_k_study.json` | ~25 min |
| 9 | `s9_slotting_v2.py 2000 300` | slotting | `slot_policy.pt`, `softq_routing.pt` | `cache/slot_policy_v2.pt`, `slot_policy_v3.pt`, `slotting_v2_results.json` | ~1.5 h |
| 9b | `s9b_seeds.py` | slotting | slotting policies | `slotting_seeds.json` | ~40 min |
| 10 | `s10_batching.py 3000` | batching | `softq_routing.pt` | `cache/batch_policy.pt`, `batching_results.csv`, `batching_summary.json` | ~40 min |
| 11 | `s11_extension_figures.py` | – | extension results | `tables_extensions.md` (Tables G–J), figures | seconds |

Order matters: 1 → 2 → 3 → 4 → 5 → 6 → 7, then 8–11 (each extension needs the router from step 3). Every random
seed is fixed. Total: about 2.5 h for the core pipeline plus 3.5 h for the extensions, on a 12-thread CPU without a GPU.

## 4. What each stage does (short)

**1. Data.** Joins the four layouts (Random, Class, Dedicated, Hybrid) to coordinates; drops locations without
coordinates; keeps only items all four layouts hold ("common set", 83.5 % of units) so layouts are compared fairly;
splits waves by date (Jan–Jul train, Aug–Oct test). Assumptions are named constants in `src/whrl/config.py`.

**2. Simulator.** 3 vertical cross aisles × 17 picking aisles. All rack levels and both rack faces at the same
aisle position share a pick stop (466 stops). Closed-form shortest distance, verified against NetworkX Dijkstra
(max error 0). Each item is stored at several locations, so routing is a generalised TSP: visit at least one copy
of every item.

**3. Routing agent.** State = current stop, remaining items, candidate stops (3 nearest copies per item). Action =
next stop. Reward = −distance/1000. Boltzmann policy π ∝ exp(Q/α), soft Bellman target, α annealed 0.05 → 0.003.
Result: 8–12 % above the exact optimum (greedy), 4–7 % with best-of-16; best or tied-best router on every layout.

**4. Demand model.** RBM over 190 product references, 64 hidden units, persistent CD-5. Gibbs samples become full
synthetic waves (sizes and units drawn from history, filled to a realistic cart size). Reproduces which products
are ordered together as well as real historical data does (covariance correlation 0.875 vs 0.878).

**5. Slotting agent.** Re-slots the 30 most-picked references with swap moves that keep capacity and spread.
Reward = % route reduction on RBM waves. PPO with attention; compared with simulated annealing at 10/100/1,000
layout evaluations. Wins at small budgets and generalises to the held-out Hybrid layout; at large budgets it helps
most as a proposal distribution or starting point inside SA.

**Extension: batching agent.** Builds 24-unit carts from a day's orders one order at a time. 4.6–8.4 % less
walking than the warehouse's real waves on 49 test days.

## 5. Setting up

Create a virtual environment in the project root (Windows, Git Bash shown):

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

**Keep NumPy at 1.26.** The cached `.pkl` files were written with NumPy 1.26, and OR-Tools 9.15+ requires NumPy 2.
`requirements.txt` pins OR-Tools 9.14, which works with NumPy 1.26.

Register a Jupyter kernel for the notebooks:

```bash
.venv/Scripts/python -m ipykernel install --sys-prefix --name warehouse-rl --display-name "Python (warehouse-rl venv)"
JUPYTER_PATH=.venv/share/jupyter .venv/Scripts/jupyter notebook notebooks/
```

In VS Code, pick `.venv\Scripts\python.exe` as the notebook kernel instead.

## 6. Three ways to use this folder

1. **Just read.** `REPORT.md` and the notebooks (outputs are saved inside) need no setup.
2. **Explore the trained models.** Open any notebook with the venv kernel and run it. Every model is already in
   `results/cache/`, so nothing is retrained (about a minute per notebook).
3. **Reproduce from scratch.** Run the scripts in the order of section 3, or set `RUN_TRAINING = True` in a
   notebook's second cell to re-run that stage. Retraining overwrites the files in `results/`.

| Notebook | Stage |
|---|---|
| `01_data_and_warehouse_map.ipynb` | raw files, aisle graph, 466 stops, wave → routing problem |
| `02_demand_model_rbm.ipynb` | RBM sampling and validation |
| `03_routing_agent_soft_q_learning.ipynb` | routing agent: MDP, training, a routed wave, results, K study |
| `04_slotting_agent_ppo.ipynb` | slotting: swap move, PPO policies v1/v3, SA comparison |
| `05_order_batching_ppo.ipynb` | batching one test day, results over 49 days |
| `06_evaluation_summary.ipynb` | every layout × router, all report tables, sensitivity |

## 7. Where to change things

| To change | Edit |
|---|---|
| Depot, units, z treatment, train/test split | `src/whrl/config.py` |
| Router candidate limit K | `K_PER_ITEM` in `src/whrl/softq.py` (or `set_k`) |
| Number of re-slotted products, swap move | `src/whrl/slotting.py` |
| Cart capacity, batching features | `src/whrl/batching.py` |
| Training length | the number argument of each script (episodes / iterations) |

After changing `config.py` or `data.py`, rebuild the processed data with `s1_data_and_simulator.py --force`;
otherwise the cached `results/cache/dataset.pkl` is reused.
