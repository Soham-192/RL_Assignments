"""Writes PPO_SoftQ_Run.ipynb (unexecuted). One fresh base-PPO run; every graph comes from it."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []
cells.append(md("""# Base PPO + Soft-Q router: one fresh 960-episode run with training, validation and testing graphs

**Why a separate run.** The first logged run (`../PPO_Logged_Run.ipynb`) did not store each episode's layouts,
so its training episodes cannot be measured with Soft-Q afterwards. An exact replay is not possible: multi-threaded
PyTorch on CPU does not give bit-identical results from one process to the next. Two replays split from the saved
run (at episode 445), and that check is why they were rejected. This notebook is therefore **one new run**:
- the same base PPO architecture and settings as before, seed 0
- the reward for learning is the nearest-neighbour route length, as in the base agent
- it records what it needs as it trains, and every number and graph below comes from this run only

**Soft-Q router:** the trained `results/cache/softq_routing.pt`, loaded read-only, greedy routing.

| Graph | Data | Router | Role |
|---|---|---|---|
| Training (Soft-Q) | each episode's own 64 RBM waves; that episode's start and end layout | Soft-Q | in-training improvement |
| Training (NN) | same episodes | nearest-neighbour (the reward) | in-training improvement |
| Validation | 96 fixed synthetic RBM waves, excluded from training; Random/Class/Dedicated | Soft-Q (selection), NN (reference) | **checkpoint selection** (Soft-Q) |
| Testing | real August–October waves; all four layouts (Hybrid held out) | Soft-Q | report only, never used for selection |

Soft-Q routing of the training episodes runs after training, from the stored layouts. Routing inside the loop
was avoided so it cannot affect the training arithmetic."""))

cells.append(code("""import sys, json, time, pickle
from pathlib import Path
import numpy as np, pandas as pd, torch
import warnings; warnings.filterwarnings("ignore", message=".*nested tensors.*")
OUT = Path.cwd(); sys.path.insert(0, str(OUT.parent))
import ppo_logged as L, softq_eval as S, plots
from IPython.display import display
for d in ["data", "figures", "logs", "checkpoints"]:
    (OUT / d).mkdir(exist_ok=True)
ctx = L.Context()
sq = S.make_softq(ctx)
TEST = S.test_waves(ctx)
print("python:", sys.executable)
print(f"RBM pool {ctx.pool_size}; training pool {len(ctx.train_idx)}; SYNTHETIC validation {len(ctx.val_idx)} waves "
      f"(disjoint: {len(np.intersect1d(ctx.val_idx, ctx.train_idx)) == 0}); real Aug-Oct test {len(TEST)} waves")
print("Base PPO settings:", json.dumps(L.BASE)); print("Run settings:", json.dumps(L.RUN))
pd.DataFrame({"rbm_pool_index": ctx.val_idx}).to_csv(OUT / "data" / "validation_wave_indices.csv", index=False)"""))

cells.append(md("## 1. Training: 960 episodes, seed 0 (the in-loop validation printed here is the nearest-neighbour reference)"))
cells.append(code("""records = []
logf = open(OUT / "logs" / "training_log.txt", "w")
def log(msg):
    print(msg, flush=True); logf.write(msg + "\\n"); logf.flush()
log(f"start {time.strftime('%Y-%m-%d %H:%M:%S')}  episodes={L.RUN['EPISODES']} seed={L.RUN['TRAIN_SEED']}")
pol, ep, upd, val_nn, train_s = L.train_ppo_logged(ctx, OUT, log=log, log_every=40,
                                                    episode_hook=lambda *r: records.append(r))
log(f"training finished in {train_s / 60:.1f} min"); logf.close()
ep.to_csv(OUT / "data" / "training_episodes.csv", index=False)
upd.to_csv(OUT / "data" / "ppo_updates.csv", index=False)
val_nn.rename(columns={"is_best": "is_best_nn"}).to_csv(OUT / "data" / "nn_validation_checkpoints.csv", index=False)
pickle.dump([(e, lay, s0.items, s0.owner, s1.items, s1.owner) for e, lay, s0, s1, _ in records],
            open(OUT / "data" / "episode_start_end_layouts.pkl", "wb"))
(OUT / "checkpoints" / "best_policy.pt").rename(OUT / "checkpoints" / "best_policy_nn_validation.pt")"""))

cells.append(md("## 2. Training graph measured with Soft-Q (stored start and end layout of each episode, on its own 64 waves)"))
cells.append(code("""cost = S.softq_cost_fn(sq)
t0 = time.time(); rows = []
for e, lay, s0, s1, waves in records:
    env = ctx.envs[lay]
    rows.append({"softq_initial_mean_LU": cost(env, s0, waves), "softq_final_mean_LU": cost(env, s1, waves)})
    if e % 120 == 0:
        print(f"Soft-Q routed episodes 1-{e}  t {time.time() - t0:5.0f}s", flush=True)
ma = L.RUN["MA_WINDOW"]
tr = ep[["episode", "layout", "n_perturb_swaps", "initial_mean_LU", "final_mean_LU", "reduction_LU", f"reduction_LU_MA{ma}"]].rename(
    columns={"initial_mean_LU": "nn_initial_mean_LU", "final_mean_LU": "nn_final_mean_LU", "reduction_LU": "nn_reduction_LU",
             f"reduction_LU_MA{ma}": f"nn_reduction_LU_MA{ma}"})
tr = pd.concat([tr, pd.DataFrame(rows)], axis=1)
tr["softq_reduction_LU"] = tr.softq_initial_mean_LU - tr.softq_final_mean_LU
tr[f"softq_reduction_LU_MA{ma}"] = tr.softq_reduction_LU.rolling(ma, min_periods=ma).mean()
tr.to_csv(OUT / "data" / "training_episodes_softq_and_nn.csv", index=False)
fig = plots.plot_softq_training(tr, OUT / "figures", ma=ma); display(fig)
fig = plots.plot_training_reduction(ep, OUT / "figures", ma=ma, stem="fig2_nn_training_route_reduction"); display(fig)
blocks = tr.assign(block=(tr.episode - 1) // 120 * 120 + 1).groupby("block").agg(
    softq_mean_reduction_LU=("softq_reduction_LU", "mean"), softq_share_negative=("softq_reduction_LU", lambda s: (s < 0).mean()),
    nn_mean_reduction_LU=("nn_reduction_LU", "mean"))
display(blocks.round(2))
print("correlation of per-episode NN and Soft-Q reductions:", round(tr[["nn_reduction_LU", "softq_reduction_LU"]].corr().iloc[0, 1], 3))"""))

cells.append(md("""## 3. Validation (checkpoint selection) with Soft-Q

- **Checkpoints:** all 21 saved checkpoints (episode 0, every 50 episodes, and 960).
- **Rollout:** 16 greedy decisions from the unchanged Random, Class and Dedicated layouts.
- **Score:** Soft-Q route length on the 96 synthetic validation waves.
- **Selection:** the lowest mean wins, with the earliest checkpoint taking a tie.

The nearest-neighbour validation curve of the same checkpoints is shown second, for reference."""))
cells.append(code("""vlong = S.eval_checkpoints(ctx, sq, OUT / "checkpoints", ctx.val_waves, L.RUN["VAL_LAYOUTS"], "synthetic validation")
val = S.summarise(vlong, L.RUN["VAL_LAYOUTS"])
best_ep = int(val.episode[val.mean_softq_LU.values.argmin()])
val["is_selected"] = val.episode == best_ep
val.to_csv(OUT / "data" / "softq_validation_checkpoints.csv", index=False)
torch.save(torch.load(OUT / "checkpoints" / f"policy_ep{best_ep:04d}.pt"), OUT / "checkpoints" / "best_policy_softq_validation.pt")
fig = plots.plot_softq_validation(val, best_ep, OUT / "figures"); display(fig)
fig = plots.plot_validation(val_nn, OUT / "figures", stem="fig1_nn_fixed_validation_route_distance"); display(fig)
fig = plots.plot_losses(upd, OUT / "figures"); display(fig)
display(val.round(1))"""))

cells.append(md("""## 4. Testing with Soft-Q: real August–October waves

Every checkpoint is shown so the test behaviour over training is visible.
- The **starred** point is the checkpoint chosen on Soft-Q validation in step 3. The test numbers played no part
  in that choice.
- **Left panel:** the mean over the three training layouts.
- **Right panel:** the held-out Hybrid layout."""))
cells.append(code("""layouts4 = ["Random", "Class", "Dedicated", "Hybrid"]
tlong = S.eval_checkpoints(ctx, sq, OUT / "checkpoints", TEST, layouts4, "real Aug-Oct test")
tlong.to_csv(OUT / "data" / "softq_test_checkpoints.csv", index=False)
test_tr = S.summarise(tlong, L.RUN["VAL_LAYOUTS"]); test_hy = S.summarise(tlong, ["Hybrid"])
fig = plots.plot_softq_test(test_tr, test_hy, best_ep, len(TEST), OUT / "figures"); display(fig)
sel = tlong[tlong.episode == best_ep].assign(saved_LU=lambda d: d.unchanged_softq_LU - d.softq_LU)
sel.to_csv(OUT / "data" / "softq_test_selected_checkpoint.csv", index=False)
display(sel[["layout", "unchanged_softq_LU", "softq_LU", "saved_LU", "noop_decisions"]].round(1))"""))

cells.append(code("""# Data-driven summary (this run only)
b = val[val.is_selected].iloc[0]
print(f"Validation (synthetic, Soft-Q): unchanged {b.unchanged_mean_softq_LU:.1f} LU; ep 0 {val.mean_softq_LU.iloc[0]:.1f}; "
      f"selected ep {best_ep} {b.mean_softq_LU:.1f} ({b.mean_softq_LU - b.unchanged_mean_softq_LU:+.1f}); "
      f"final ep 960 {val.mean_softq_LU.iloc[-1]:.1f} ({val.mean_softq_LU.iloc[-1] - b.unchanged_mean_softq_LU:+.1f})")
print(f"Validation checkpoints below unchanged: {(val.mean_softq_LU < val.unchanged_mean_softq_LU - 1e-9).sum()} of {len(val)}; "
      f"Spearman(episode, validation LU) = {val[['episode', 'mean_softq_LU']].corr(method='spearman').iloc[0, 1]:.2f}")
summ = {}
for name, d, col, bc in [("training layouts", test_tr, "mean_softq_LU", "unchanged_mean_softq_LU"),
                         ("Hybrid (held out)", test_hy, "Hybrid_softq_LU", "Hybrid_unchanged_softq_LU")]:
    s = d[d.episode == best_ep].iloc[0]
    print(f"Test {name}: unchanged {s[bc]:.1f}; selected ep {best_ep} {s[col]:.1f} ({s[col] - s[bc]:+.1f}); "
          f"final {d[col].iloc[-1]:.1f} ({d[col].iloc[-1] - s[bc]:+.1f}); "
          f"checkpoints below unchanged {(d[col] < d[bc] - 1e-9).sum()} of {len(d)}")
    summ[name] = {"unchanged": float(s[bc]), "selected": float(s[col]), "final": float(d[col].iloc[-1])}
print(f"Training (Soft-Q measured): first 100 episodes mean {tr.softq_reduction_LU.iloc[:100].mean():.1f} LU, "
      f"last 100 {tr.softq_reduction_LU.iloc[-100:].mean():.1f} LU, negative episodes {(tr.softq_reduction_LU < 0).mean():.0%}")
cfg = L.run_config(ctx, {"run": "SoftQ_Run: fresh single run, independent of ../ (first logged run)",
                         "train_wall_time_s": train_s, "selection": "lowest mean Soft-Q distance on synthetic validation",
                         "softq_selected_checkpoint_episode": best_ep, "n_test_waves": len(TEST), "test_summary": summ})
json.dump(cfg, open(OUT / "run_config.json", "w"), indent=1)"""))

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "warehouse-rl", "display_name": "warehouse-rl (.venv)", "language": "python"}
nbf.write(nb, "PPO_SoftQ_Run.ipynb"); print("written")
