"""Seed check for the large-budget slotting comparison in s9: SA-1000 vs RL-proposal-SA-1000 (v1)
vs RL+SA-1000 (v3), repeated with SA seeds 1, 2, 3 (seed 1 = the s9 run). Test = real Aug-Oct waves,
soft-Q router. Writes results/slotting_seeds.json."""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch

torch.set_num_threads(6)
from whrl import config as C
from whrl.data import build_dataset
from whrl.routers import make_instance
from whrl.sim import Warehouse
from whrl.slotting import SlotEnv, SlotPolicy, rl_best_of, simulated_annealing
from whrl.softq import QNet, route_greedy

ds = build_dataset()
wh = Warehouse(ds.stops_xy)
dm = pickle.load(open(C.CACHE / "demand.pkl", "rb"))
meta = pickle.load(open(C.CACHE / "slot_meta.pkl", "rb"))
pool = [w for w in dm["synth_waves"] if w]
rng = np.random.default_rng(123)
sel_waves = [pool[k] for k in rng.choice(len(pool), 96, replace=False)]
envs = {n: SlotEnv(ds, wh, ds.layouts[n], meta["top"], meta["cooc"], meta["freq"]) for n in C.LAYOUT_FILES}
pol = {}
for v in ("v1", "v3"):
    p = SlotPolicy(30); p.load_state_dict(torch.load(C.CACHE / ("slot_policy.pt" if v == "v1" else f"slot_policy_{v}.pt")))
    pol[v] = p
net = QNet(); net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt")); net.eval()
test = [w for w in ds.waves.waveNumber[ds.waves.split == "test"] if ds.filtered_wave(w)]


def test_len(env, st):
    ist = env.decode(st)
    insts = [i for w in test if (i := make_instance(ist, ds.filtered_wave(w))).n > 0]
    return float(np.mean([l for l, _ in route_greedy(net, insts, wh)]))


prev = json.load(open(C.RESULTS / "slotting_v2_results.json"))["test"]
out = {}
for n, env in envs.items():
    base = test_len(env, env.reset())
    r = {"SA-1000": [prev[n]["SA-1000"]["reduction_%"]],
         "v1 RL-proposal-SA-1000": [prev[n]["v1 RL-proposal-SA-1000"]["reduction_%"]],
         "v3 RL+SA-1000": [prev[n]["v3 RL+SA-1000"]["reduction_%"]]}
    s9, _ = rl_best_of(pol["v3"], env, sel_waves, k=8, T=8, m_swaps=4)
    for seed in (2, 3):
        st, _ = simulated_annealing(env, sel_waves, 1000, seed=seed)
        r["SA-1000"].append((1 - test_len(env, st) / base) * 100)
        st, _ = simulated_annealing(env, sel_waves, 1000, seed=seed, pol=pol["v1"])
        r["v1 RL-proposal-SA-1000"].append((1 - test_len(env, st) / base) * 100)
        st, _ = simulated_annealing(env, sel_waves, 1000, seed=seed, start=s9)
        r["v3 RL+SA-1000"].append((1 - test_len(env, st) / base) * 100)
    out[n] = {m: {"runs": v, "mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in r.items()}
    print(n, {m: (round(x["mean"], 1), round(x["std"], 1)) for m, x in out[n].items()}, flush=True)
json.dump(out, open(C.RESULTS / "slotting_seeds.json", "w"), indent=1)
