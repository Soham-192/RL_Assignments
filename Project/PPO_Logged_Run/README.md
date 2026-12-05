# PPO_Logged_Run: logged re-run of the base PPO slotting agent

This folder holds a single new 960-episode training run of the **base** PPO slotting policy. Both training graphs
come from this run. No file outside this folder was changed.

## Contents

| Path | What |
|---|---|
| `PPO_Logged_Run.ipynb` | Executed notebook: runs the training visibly, then displays and explains the graphs |
| `ppo_logged.py` | Logged copy of the base `train_ppo()` loop, the fixed-validation code and the post-hoc evaluation |
| `plots.py` | Figure code. It plots only the CSVs from this run |
| `build_notebook.py` | Regenerates the unexecuted notebook |
| `run_config.json` | Exact settings, seeds, validation wave indices, library versions, run time and best checkpoint |
| `data/training_episodes.csv` | Per episode: layout, number of start perturbations, initial and final mean LU, `reduction_LU`, %, no-ops, 20-episode moving average |
| `data/validation_checkpoints.csv` | Per checkpoint: mean and per-layout validation LU, unchanged baseline, no-op counts, `is_best` |
| `data/ppo_updates.csv` | Per PPO update: policy loss, value loss (raw MSE), first-pick entropy, total loss |
| `data/posthoc_eval.csv` | Unchanged, best and final layouts on all 4 layouts: synthetic validation (NN and Soft-Q routers) and real Aug–Oct test waves (NN). Not used for selection |
| `data/validation_wave_indices.csv` | Indices of the 96 synthetic validation waves in the RBM wave pool |
| `figures/fig1_fixed_validation_route_distance.{png,pdf}` | Graph 1 |
| `figures/fig2_training_route_reduction.{png,pdf}` | Graph 2 |
| `figures/fig3_ppo_update_losses.{png,pdf}` | Policy loss, value loss and entropy |
| `figures/figS1_fixed_validation_per_layout.{png,pdf}` | Graph 1 split by layout |
| `checkpoints/policy_epXXXX.pt` | Policy at episode 0 (untrained), every 50 episodes and episode 960 |
| `checkpoints/best_policy.pt`, `final_policy.pt` | Lowest-validation checkpoint and last policy |
| `logs/training_log.txt`, `logs/nbconvert_execution_log.txt` | Console log of the run, notebook execution log |

## Re-running

From this folder:

```powershell
$env:JUPYTER_PATH = (Resolve-Path ..\..\.venv\share\jupyter).Path
```

```powershell
..\..\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 PPO_Logged_Run.ipynb
```

This uses the project `.venv` (kernel `warehouse-rl`). It reads `../results/cache/{dataset,demand}.pkl` and
`softq_routing.pt` and does not write to them.

## Differences from the original base run

- The original base policy was trained in two parts: 320 episodes with seed 0, then a 640-episode warm restart
  with seed 1. This run is one continuous 960-episode run from scratch with seed 0.
- The training pool is the same 10,000 RBM waves as `s4_slotting.py`. All other PPO settings are unchanged.
- The 96 validation waves come from RBM waves outside that pool, so they never appear in training.

The last notebook cell (interpretation) was written after the run from its numbers. Graph 1's legend was moved and the figure re-drawn from the saved CSV; no data changed.
