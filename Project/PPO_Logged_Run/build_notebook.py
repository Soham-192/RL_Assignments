"""Writes PPO_Logged_Run.ipynb (unexecuted). Execute it with:
    ..\\..\\.venv\\Scripts\\python -m jupyter nbconvert --to notebook --execute --inplace
        --ExecutePreprocessor.timeout=-1 PPO_Logged_Run.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Base PPO slotting agent: logged re-run (960 episodes)

This notebook **re-trains only the base PPO slotting policy** so that its training graphs come from one
logged run. Everything is computed here; nothing is copied from earlier runs.

**Reused as-is (read-only, not retrained):**
- processed dataset and warehouse simulator (`results/cache/dataset.pkl`, `whrl.sim.Warehouse`)
- RBM-generated demand waves (`results/cache/demand.pkl`, 19,115 synthetic waves)
- the base PPO code: `SlotEnv`, `SlotPolicy`, swap action, features, PPO update (`whrl/slotting.py`)
- the trained Soft-Q router (`results/cache/softq_routing.pt`). It appears only in the post-hoc table at the end.
  The base PPO reward and checkpoint validation use the nearest-neighbour router, as in `scripts/s4_slotting.py`.

**Not run:** batching, PPO variants (v2/v3), simulated annealing, best-of-N.

**New:** `ppo_logged.train_ppo_logged()` is the base `train_ppo()` loop with logging added. Its algorithmic lines
are unchanged. Over 24 episodes it gave identical per-episode rewards to the original function (max difference 0.0).
Validation uses no training random numbers, so it does not change the training trajectory.

All outputs go to this folder (`PPO_Logged_Run/`). The original `results/` folder is not written to."""))

cells.append(code("""import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import warnings; warnings.filterwarnings("ignore", message=".*nested tensors.*")
OUT = Path.cwd()
sys.path.insert(0, str(OUT))
import ppo_logged as L, plots
from IPython.display import display
print("python:", sys.executable)
for d in ["data", "figures", "logs", "checkpoints"]:
    (OUT / d).mkdir(exist_ok=True)

ctx = L.Context()
print(f"RBM synthetic wave pool: {ctx.pool_size} waves")
print(f"PPO training pool: {len(ctx.train_idx)} waves (same indices as scripts/s4_slotting.py)")
print(f"Fixed SYNTHETIC validation set: {len(ctx.val_idx)} RBM waves, disjoint from the training pool:",
      len(np.intersect1d(ctx.val_idx, ctx.train_idx)) == 0)
print(f"top-{L.BASE['TOPN']} references cover {ctx.top_share:.1%} of Jan-Jul picked units")
print("Unchanged-layout validation distance (LU):", {k: round(v, 1) for k, v in ctx.val_base.items()})
print("\\nBase PPO settings:", json.dumps(L.BASE, indent=1))
print("Run settings:", json.dumps(L.RUN, indent=1))
pd.DataFrame({"rbm_pool_index": ctx.val_idx}).to_csv(OUT / "data" / "validation_wave_indices.csv", index=False)
json.dump(L.run_config(ctx), open(OUT / "run_config.json", "w"), indent=1)"""))

cells.append(md("""## Training (960 episodes, seed 0)

Each episode does the following, exactly as in the base agent:
1. Pick one training layout (Random / Class / Dedicated) at random.
2. Apply 0–6 random swaps to it.
3. Draw 64 RBM waves from the training pool and keep them fixed for the episode.
4. Take 16 sampled swap-or-no-op decisions.

A PPO update runs every 8 episodes. The fixed validation runs on the untrained policy (episode 0), every 50
episodes and after episode 960. Each checkpoint is saved."""))

cells.append(code("""logf = open(OUT / "logs" / "training_log.txt", "w")
def log(msg):
    print(msg, flush=True); logf.write(msg + "\\n"); logf.flush()
log(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}  episodes={L.RUN['EPISODES']} seed={L.RUN['TRAIN_SEED']}")
pol, ep, upd, val, train_s = L.train_ppo_logged(ctx, OUT, log=log)
log(f"finished in {train_s/60:.1f} min")
logf.close()
ep.to_csv(OUT / "data" / "training_episodes.csv", index=False)
upd.to_csv(OUT / "data" / "ppo_updates.csv", index=False)
val.to_csv(OUT / "data" / "validation_checkpoints.csv", index=False)
best = val[val.is_best].iloc[0]
json.dump(L.run_config(ctx, {"train_wall_time_s": train_s, "best_checkpoint_episode": int(best.episode),
                             "best_val_mean_LU": float(best.val_mean_LU),
                             "final_val_mean_LU": float(val.val_mean_LU.iloc[-1]),
                             "n_ppo_updates": len(upd)}),
          open(OUT / "run_config.json", "w"), indent=1)
print("saved CSVs; best checkpoint = episode", int(best.episode))"""))

cells.append(md("""## Graph 1: Fixed-validation route distance

- **Validation data:** synthetic. It is a fixed set of 96 RBM-generated waves, excluded from the PPO training pool.
  It is not real order data.
- **Checkpoint evaluation:** each checkpoint starts from the unchanged Random, Class and Dedicated layouts and takes
  16 greedy (argmax) decisions. The resulting layouts are routed with the nearest-neighbour router, which is also
  the training objective. The y-value is the mean over the three layouts.
- **Held out:** Hybrid is not used for validation or selection. The real August–October test waves are also kept
  out of selection.
- **Baseline:** the dashed line is the same three layouts with no swaps. If a greedy policy picks no-op at every step,
  its point lies exactly on this line.
- **Best checkpoint:** the star marks the lowest validation distance (earliest wins a tie). It is saved as
  `checkpoints/best_policy.pt`."""))

cells.append(code("""fig = plots.plot_validation(val, OUT / "figures"); display(fig)
fig = plots.plot_validation_per_layout(val, OUT / "figures"); display(fig)
v = val.copy(); v["vs_baseline_LU"] = v.val_mean_LU - v.baseline_mean_LU
display(v[["episode", "val_mean_LU", "baseline_mean_LU", "vs_baseline_LU", "val_Random_LU", "val_Class_LU",
           "val_Dedicated_LU", "noops_Random", "noops_Class", "noops_Dedicated", "is_best"]].round(1))"""))

cells.append(md("""## Graph 2: Training route reduction per episode

For every episode, the initial and final mean nearest-neighbour route length are measured directly on that
episode's own fixed 64 waves. The plotted value is `reduction_LU = initial_mean_LU − final_mean_LU`.

**Training tasks differ from episode to episode.** The layout, the 0–6 random starting swaps and the 64 waves
all change, and the actions are sampled rather than greedy. Individual points are therefore noisy and not
directly comparable. The trailing 20-episode moving average shows the trend, starting at episode 20. Graph 1 is
the controlled comparison."""))

cells.append(code("""fig = plots.plot_training_reduction(ep, OUT / "figures", ma=L.RUN["MA_WINDOW"]); display(fig)
blocks = ep.assign(block=(ep.episode - 1) // 120 * 120 + 1).groupby("block").agg(
    episodes=("episode", "count"), mean_reduction_LU=("reduction_LU", "mean"),
    median_reduction_LU=("reduction_LU", "median"), share_negative=("reduction_LU", lambda s: (s < 0).mean()),
    mean_reduction_pct=("reduction_pct", "mean"))
display(blocks.round(2))"""))

cells.append(md("""## PPO update statistics

These are logged at each of the 120 updates and averaged over every minibatch of the update (4 epochs × 2 minibatches).
- **Value loss** is the raw MSE. The base loss multiplies it by 0.5.
- **Entropy** is the entropy of the first pick, which is the term in the base loss.

No other metrics are reported."""))

cells.append(code("""fig = plots.plot_losses(upd, OUT / "figures"); display(fig)
display(upd.describe().T[["mean", "std", "min", "max"]].round(4))"""))

cells.append(md("""## Post-hoc report (after checkpoint selection, not used for selection)

The unchanged layout, the selected best checkpoint and the final checkpoint are evaluated with 16 greedy decisions
on all four layouts (Hybrid is the held-out layout) in three settings:
- (a) synthetic validation waves, nearest-neighbour router
- (b) the same waves routed by the trained Soft-Q router
- (c) real August–October test waves, nearest-neighbour router

None of these numbers was used to choose the checkpoint."""))

cells.append(code("""pols = {"best checkpoint (ep %d)" % int(best.episode): L.load_policy(OUT / "checkpoints" / "best_policy.pt"),
        "final checkpoint (ep %d)" % int(val.episode.iloc[-1]): L.load_policy(OUT / "checkpoints" / "final_policy.pt")}
ph = L.posthoc_eval(ctx, pols)
ph.to_csv(OUT / "data" / "posthoc_eval.csv", index=False)
tab = ph.pivot_table(index=["wave_set", "router", "layout"], columns="layout_source", values="mean_route_LU")
display(tab.round(1))"""))

cells.append(code("""# Data-driven summary (numbers computed from this run only)
b0 = float(val.baseline_mean_LU.iloc[0])
print(f"Unchanged-layout validation mean: {b0:.1f} LU")
print(f"Untrained policy (ep 0):          {val.val_mean_LU.iloc[0]:.1f} LU")
print(f"Best checkpoint (ep {int(best.episode)}):        {best.val_mean_LU:.1f} LU  ({best.val_mean_LU - b0:+.1f} LU, "
      f"{(best.val_mean_LU - b0) / b0 * 100:+.2f}% vs unchanged)")
print(f"Final checkpoint (ep {int(val.episode.iloc[-1])}):       {val.val_mean_LU.iloc[-1]:.1f} LU  "
      f"({val.val_mean_LU.iloc[-1] - b0:+.1f} LU)")
print(f"Checkpoints below the unchanged baseline: {(val.val_mean_LU < b0 - 1e-9).sum()} of {len(val)}")
print(f"Checkpoints exactly at the baseline (all no-ops or net-zero swaps): {(abs(val.val_mean_LU - b0) < 1e-9).sum()}")
print(f"Training reduction, first 100 episodes mean: {ep.reduction_LU.iloc[:100].mean():.1f} LU; "
      f"last 100 episodes mean: {ep.reduction_LU.iloc[-100:].mean():.1f} LU")
print(f"Spearman correlation episode vs validation distance: "
      f"{val[['episode', 'val_mean_LU']].corr(method='spearman').iloc[0, 1]:.2f}")"""))

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "warehouse-rl", "display_name": "warehouse-rl (.venv)", "language": "python"}
nbf.write(nb, "PPO_Logged_Run.ipynb")
print("written")
