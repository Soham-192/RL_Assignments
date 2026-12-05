"""Stage 5: RL slotting agent (PPO) and simulated-annealing baseline (Objective 4).

* top-N = 30 references by Jan-Jul demand (about 60% of picked units)
* PPO trained on the Random, Class and Dedicated layouts; Hybrid is held out to test
  whether the trained policy improves an unseen layout without retraining
* SA uses the same swap move with budgets of 10 / 100 / 1000 layout evaluations
* selection waves: RBM samples only (no real test data is used here)
"""
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch

torch.set_num_threads(6)
from whrl import config as C
from whrl.data import build_dataset
from whrl.sim import Warehouse
from whrl.slotting import SlotEnv, hill_climb, rl_best_of, rl_improve, simulated_annealing, train_ppo

TOPN, T, EPISODES = 30, 16, int(sys.argv[1]) if len(sys.argv) > 1 else 320
ds = build_dataset()
wh = Warehouse(ds.stops_xy)
dm = pickle.load(open(C.CACHE / "demand.pkl", "rb"))
tr = ds.waves.waveNumber[ds.waves.split == "train"]
dem = Counter()
for w in tr:
    for it, u in ds.wave_items[w]:
        dem[ds.items[it][0]] += u
top = [r for r, _ in dem.most_common(TOPN)]
share = sum(dem[r] for r in top) / sum(dem.values())
ri = [dm["refs"].index(r) for r in top]
cooc = dm["cooc"][np.ix_(ri, ri)]
freq = np.array([dem[r] for r in top], float)
pool = [w for w in dm["synth_waves"] if w]
rng = np.random.default_rng(123)
sel_waves = [pool[k] for k in rng.choice(len(pool), 96, replace=False)]   # fixed selection set
train_pool = [pool[k] for k in rng.choice(len(pool), 10000, replace=False)]
print(f"top-{TOPN} references cover {share:.1%} of training units")

envs = {n: SlotEnv(ds, wh, ds.layouts[n], top, cooc, freq) for n in C.LAYOUT_FILES}
train_names = ["Random", "Class", "Dedicated"]
t0 = time.time()
init = None
if "--warm" in sys.argv and (C.CACHE / "slot_policy.pt").exists():
    from whrl.slotting import SlotPolicy
    init = SlotPolicy(TOPN); init.load_state_dict(torch.load(C.CACHE / "slot_policy.pt"))
    prev = json.load(open(C.RESULTS / "slotting_results.json"))
    print("warm start from previous policy trained for", len(prev["ppo_history"]), "episodes")
pol, hist = train_ppo([envs[n] for n in train_names], train_pool, T=T, episodes=EPISODES, n_waves=64,
                      pol=init, seed=1 if init is not None else 0)
train_time = time.time() - t0
if init is not None:
    hist = prev["ppo_history"] + [(e + len(prev["ppo_history"]), v) for e, v in hist]
    train_time += prev["ppo_train_time_s"]
torch.save(pol.state_dict(), C.CACHE / "slot_policy.pt")

out = {"top_refs": top, "top_share_units": share, "train_layouts": train_names,
       "ppo_train_time_s": train_time, "ppo_history": hist, "results": {}}
states = {}
for n, env in envs.items():
    r = {}
    st0 = env.reset()
    r["base"] = env.cost(st0, sel_waves)
    states[(n, "base")] = st0
    t = time.time(); s = rl_improve(pol, env, T); r["RL-greedy"] = env.cost(s, sel_waves)
    r["RL-greedy_time_s"] = time.time() - t; states[(n, "RL-greedy")] = s
    s, c = rl_best_of(pol, env, sel_waves, k=8, T=T); r["RL-best-of-9"] = c; states[(n, "RL-best-of-9")] = s
    for b in (10, 100, 1000):
        t = time.time()
        s, c = simulated_annealing(env, sel_waves, b, seed=1)
        r[f"SA-{b}"] = c; r[f"SA-{b}_time_s"] = time.time() - t
        states[(n, f"SA-{b}")] = s
    # RL as a learned proposal distribution vs uniform proposals, same budget
    s, c = hill_climb(env, sel_waves, 100, pol=pol, seed=1); r["RL-proposal-HC-100"] = c
    states[(n, "RL-proposal-HC-100")] = s
    s, c = hill_climb(env, sel_waves, 100, pol=None, seed=1); r["Uniform-HC-100"] = c
    states[(n, "Uniform-HC-100")] = s
    # RL as a warm start for a short SA polish
    s, c = simulated_annealing(env, sel_waves, 100, seed=1, start=states[(n, "RL-best-of-9")])
    r["RL+SA-100"] = c; states[(n, "RL+SA-100")] = s
    out["results"][n] = r
    print(n, {k: round(v, 1) for k, v in r.items()}, flush=True)

json.dump(out, open(C.RESULTS / "slotting_results.json", "w"), indent=1)
pickle.dump({k: (v.items, v.owner) for k, v in states.items()}, open(C.CACHE / "slot_states.pkl", "wb"))
pickle.dump({"top": top, "cooc": cooc, "freq": freq}, open(C.CACHE / "slot_meta.pkl", "wb"))
