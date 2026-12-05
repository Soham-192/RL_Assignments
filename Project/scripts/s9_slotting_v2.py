"""Extensions 2 and 3: multi-swap PPO policy, longer training, and a stronger-router reward.

Policies compared (all on the same top-30 references, swap move and RBM selection waves as s4):
  v1  the s4 policy: one swap per step, 16 steps, 960 episodes, nearest-neighbour reward
  v2  multi-swap: each action is a set of up to 4 distinct swaps (sampled without replacement,
      Plackett-Luce log-probability), 8 steps; warm-started from v1 and trained for E2 more
      episodes (longer training), nearest-neighbour reward
  v3  v2 fine-tuned for E3 episodes with the reward computed by the soft-Q routing agent, the
      router used at evaluation (the exact router is too slow for a reward: about 0.5 s per
      wave on one core, i.e. ~30 s per layout evaluation of 64 waves)
Large-budget question: at ~1,000 layout evaluations, does RL help search?
  SA-1000                        uniform proposals (as in s4)
  RL-proposal-SA-1000            SA where half of the proposals are sampled from the policy
  RL+SA-1000                     SA started from the policy's best-of-9 layout
Selection uses RBM waves (nearest-neighbour); the test uses real Aug-Oct waves routed by soft-Q.
Args: E2 (default 2000), E3 (default 300).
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

torch.set_num_threads(4)
from whrl import config as C
from whrl.data import build_dataset
from whrl.routers import make_instance
from whrl.sim import Warehouse
from whrl.slotting import SlotEnv, SlotPolicy, rl_best_of, rl_improve, simulated_annealing, train_ppo
from whrl.softq import QNet, route_greedy

E2 = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
E3 = int(sys.argv[2]) if len(sys.argv) > 2 else 300
TOPN = 30
ds = build_dataset()
wh = Warehouse(ds.stops_xy)
dm = pickle.load(open(C.CACHE / "demand.pkl", "rb"))
meta = pickle.load(open(C.CACHE / "slot_meta.pkl", "rb"))
top, cooc, freq = meta["top"], meta["cooc"], meta["freq"]
pool = [w for w in dm["synth_waves"] if w]
rng = np.random.default_rng(123)                       # identical draws to s4
sel_waves = [pool[k] for k in rng.choice(len(pool), 96, replace=False)]
train_pool = [pool[k] for k in rng.choice(len(pool), 10000, replace=False)]
envs = {n: SlotEnv(ds, wh, ds.layouts[n], top, cooc, freq) for n in C.LAYOUT_FILES}
train_names = ["Random", "Class", "Dedicated"]

net = QNet(); net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt")); net.eval()
softq_router = lambda insts: [l for l, _ in route_greedy(net, insts, wh)]

pols, info = {}, {}
v1 = SlotPolicy(TOPN); v1.load_state_dict(torch.load(C.CACHE / "slot_policy.pt")); pols["v1"] = (v1, 1, 16)

p2 = C.CACHE / "slot_policy_v2.pt"
if p2.exists() and "--retrain" not in sys.argv:
    v2 = SlotPolicy(TOPN); v2.load_state_dict(torch.load(p2))
    info["v2"] = json.load(open(C.RESULTS / "slotting_v2_training.json"))["v2"]
else:
    v2 = SlotPolicy(TOPN); v2.load_state_dict(v1.state_dict())
    t = time.time()
    v2, h2 = train_ppo([envs[n] for n in train_names], train_pool, T=8, episodes=E2, n_waves=64, pol=v2,
                       seed=5, m_swaps=4, lr=2e-4)
    torch.save(v2.state_dict(), p2)
    info["v2"] = {"episodes": E2, "time_s": time.time() - t, "history": h2}
pols["v2"] = (v2, 4, 8)

p3 = C.CACHE / "slot_policy_v3.pt"
if p3.exists() and "--retrain" not in sys.argv:
    v3 = SlotPolicy(TOPN); v3.load_state_dict(torch.load(p3))
    info["v3"] = json.load(open(C.RESULTS / "slotting_v2_training.json"))["v3"]
else:
    v3 = SlotPolicy(TOPN); v3.load_state_dict(v2.state_dict())
    for n in train_names:
        envs[n].router = softq_router
    t = time.time()
    v3, h3 = train_ppo([envs[n] for n in train_names], train_pool, T=8, episodes=E3, n_waves=48, pol=v3,
                       seed=6, m_swaps=4, lr=1e-4)
    for n in train_names:
        envs[n].router = None
    torch.save(v3.state_dict(), p3)
    info["v3"] = {"episodes": E3, "time_s": time.time() - t, "history": h3}
pols["v3"] = (v3, 4, 8)
json.dump(info, open(C.RESULTS / "slotting_v2_training.json", "w"), indent=1)
print("training:", {k: (v["episodes"], round(v["time_s"])) for k, v in info.items()}, flush=True)

# ------------------------------------------------------------------ selection-time search
states, sel = {}, {}
for n, env in envs.items():
    r = {"base": env.cost(env.reset(), sel_waves)}
    states[(n, "base")] = env.reset()
    t = time.time(); s, c = simulated_annealing(env, sel_waves, 1000, seed=1); r["SA-1000"] = c
    r["SA-1000_time_s"] = time.time() - t; states[(n, "SA-1000")] = s
    for v, (pol, M, T) in pols.items():
        s = rl_improve(pol, env, T, m_swaps=M); r[f"{v} greedy"] = env.cost(s, sel_waves); states[(n, f"{v} greedy")] = s
        s9, c9 = rl_best_of(pol, env, sel_waves, k=8, T=T, m_swaps=M); r[f"{v} best-of-9"] = c9
        states[(n, f"{v} best-of-9")] = s9
        t = time.time()
        s, c = simulated_annealing(env, sel_waves, 1000, seed=1, pol=pol); r[f"{v} RL-proposal-SA-1000"] = c
        r[f"{v} RL-proposal-SA-1000_time_s"] = time.time() - t
        states[(n, f"{v} RL-proposal-SA-1000")] = s
        s, c = simulated_annealing(env, sel_waves, 1000, seed=1, start=s9); r[f"{v} RL+SA-1000"] = c
        states[(n, f"{v} RL+SA-1000")] = s
    sel[n] = r
    print(n, {k: round(v, 1) for k, v in r.items() if "time" not in k}, flush=True)

# ------------------------------------------------------------------ test: real Aug-Oct waves, soft-Q router
test = [w for w in ds.waves.waveNumber[ds.waves.split == "test"] if ds.filtered_wave(w)]
res = {}
for (n, m), st in states.items():
    ist = envs[n].decode(st)
    insts = [i for w in test if (i := make_instance(ist, ds.filtered_wave(w))).n > 0]
    res.setdefault(n, {})[m] = float(np.mean([l for l, _ in route_greedy(net, insts, wh)]))
for n in res:
    b = res[n]["base"]
    res[n] = {m: {"mean_len": v, "reduction_%": (1 - v / b) * 100} for m, v in res[n].items()}
    print(n, {m: round(v["reduction_%"], 1) for m, v in res[n].items()}, flush=True)
json.dump({"selection": sel, "test": res, "n_test_waves": len(test)},
          open(C.RESULTS / "slotting_v2_results.json", "w"), indent=1)
pickle.dump({k: (v.items, v.owner) for k, v in states.items()}, open(C.CACHE / "slot_states_v2.pkl", "wb"))
