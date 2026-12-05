# EBM + RL for Storage Assignment, Picker Routing and Order Batching (Footwear Warehouse)

Reinforcement Learning course project (M.Tech, Amrita Vishwa Vidyapeetham, Semester 3).

The project works on the public *Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company*
(de Assis et al., 2025) and combines:

- an **RBM (energy-based model)** that learns order demand and generates synthetic picking waves,
- a **soft Q-learning routing agent** that picks the order in which a picker visits the stops,
- a **PPO slotting agent** that rearranges product locations (with simulated annealing as a baseline),
- a **PPO order-batching agent** (extension).

The full write-up is in [REPORT.md](REPORT.md) and in [report/RL_Project_Report.pdf](report/RL_Project_Report.pdf).
The end-semester slides are in [docs/](docs/).

Every result in this repository was produced by the code here. The trained models, logs, tables and figures from
those runs are included, so the results can be inspected without re-training.

## Repository layout

```
src/whrl/                 project library
  config.py               paths and every assumption used to handle a dataset limitation
  data.py                 Stage 1  data cleaning, layouts, coverage rule, temporal split
  sim.py                  Stage 2  aisle graph and distance matrix
  routers.py              baselines: S-shape, largest-gap, nearest-neighbour, exact DP, OR-Tools
  rbm.py                  Stage 4  RBM demand model, wave sampler, validation metrics
  softq.py                Stage 3  soft Q-learning routing agent
  slotting.py             Stage 5  slotting MDP, PPO agent, simulated annealing
  batching.py             extension: order batching with PPO
scripts/                  s1 ... s13 pipeline scripts (run in order) + slide/figure scripts
notebooks/                one executed notebook per stage, outputs saved inside
app/app.py                Streamlit app (route a pick list, slotting, batching)
results/                  all run outputs: csv/json tables, logs, figures/, cache/ (trained models)
PPO_Logged_Run/           logged 960-episode re-run of the PPO slotting agent (checkpoints, CSV logs, graphs)
  SoftQ_Run/              same run evaluated with the soft Q-learning router
report/                   end-semester report (PDF, DOCX, LaTeX sources, figure generators)
docs/                     end-semester presentation and project synopsis
Order Picking Dataset .../  the raw dataset used by the code (see "Dataset" below)
REPORT.md                 results and discussion
README_WORKFLOW.md        step-by-step workflow notes
README_Z_LEVELS.md        note on how the z (rack level) coordinate is treated
```

## Where the results are

| What | Where |
|---|---|
| Main evaluation (every layout x router) | `results/eval_summary.json`, `results/eval_layout_router.csv`, `results/tables.md` |
| Gap to the exact optimum | `results/eval_gap_to_optimum.csv` |
| RBM demand model | `results/rbm_training.json`, `results/demand_model_validation.json` |
| Soft Q-learning router | `results/routing_training.json`, `results/routing_k_study.json`, `results/route_case_study.csv` |
| PPO slotting | `results/slotting_results.json`, `results/slotting_v2_results.json`, `results/slotting_seeds.json` |
| PPO batching | `results/batching_results.csv`, `results/batching_summary.json` |
| Extension tables | `results/tables_extensions.md` |
| Figures | `results/figures/`, `PPO_Logged_Run/figures/`, `PPO_Logged_Run/SoftQ_Run/figures/` |
| Trained models | `results/cache/*.pt`, `PPO_Logged_Run/checkpoints/` |
| Training logs | `results/*.log`, `PPO_Logged_Run/logs/` |

## Setup

Python 3.11, CPU only.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Keep NumPy 1.26: the cached `.pkl` files in `results/cache/` were written with it, and OR-Tools 9.15+ needs NumPy 2.

## Running the pipeline

```bash
python scripts/s1_data_and_simulator.py      # build dataset, verify simulator, sanity-check routers
python scripts/s2_demand_model.py            # train/validate RBM, save synthetic waves
python scripts/s3_routing_agent.py 2000      # soft Q-learning router (~1 h CPU)
python scripts/s4_slotting.py 320            # PPO slotting + SA baselines (~1 h CPU)
python scripts/s4_slotting.py 640 --warm     # continue PPO (the reported run used 320 + 640)
python scripts/s5_evaluate.py                # held-out evaluation + sensitivity (--quick for a smoke test)
python scripts/s6_figures.py
python scripts/s7_tables.py                  # writes results/tables.md
# extensions
python scripts/s8_router_k.py 600            # router candidate limit K
python scripts/s9_slotting_v2.py 2000 300    # multi-swap PPO, soft-Q reward
python scripts/s9b_seeds.py                  # 3-seed check
python scripts/s10_batching.py 3000          # PPO order batching
python scripts/s11_extension_figures.py
python scripts/s12_route_figures.py
python scripts/s13_learning_evidence.py
```

The notebooks in `notebooks/` load the saved models and results from `results/`. Set `RUN_TRAINING = True` in a
notebook's second cell to re-run that stage from scratch.

Interactive app:

```bash
streamlit run app/app.py
```

## PPO logged run

`PPO_Logged_Run/` is a single continuous 960-episode run of the base PPO slotting policy with every episode,
validation checkpoint and PPO update logged to CSV; see [PPO_Logged_Run/README.md](PPO_Logged_Run/README.md).
To re-execute it from inside that folder with the venv active:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 PPO_Logged_Run.ipynb
```

`PPO_Logged_Run/SoftQ_Run/data/episode_start_end_layouts.pkl` (150 MB) is not in the repository because GitHub
rejects files over 100 MB. Running `SoftQ_Run/PPO_SoftQ_Run.ipynb` regenerates it.

## Dataset

The raw data is in `Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company/` with its original
README. Please cite the dataset authors (de Assis et al., 2025) when reusing it.
