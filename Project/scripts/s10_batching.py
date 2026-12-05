"""Extension 4: order batching (third warehouse decision) with a PPO batching agent.

Per day, the day's orders (split into chunks of <= 24 units, as the warehouse does) are
grouped into carts of 24 units. Methods:
  Historical   the waves the warehouse actually formed (same orders, same day)
  FCFS         next-fit in order-number sequence
  Seed         seed algorithm: farthest order first, then the order closest to the cart
  RL greedy    PPO batching agent, greedy rollout
  RL best-of-8 greedy + 7 sampled rollouts, the one with the shortest NN total is kept
Training: Jan-Jul days (windows of 48 orders) on all four layouts. Test: every Aug-Oct day.
Every cart is finally routed by the soft-Q routing agent (and by nearest-neighbour).
Arg: training episodes (default 3000).
"""
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)
from whrl import config as C
from whrl.batching import (DayInstance, BatchPolicy, batch_cost, fcfs, load_orders, run_policy, seed_batching,
                           train_batching)
from whrl.data import build_dataset
from whrl.routers import Instance, nearest_neighbour
from whrl.sim import Warehouse
from whrl.softq import QNet, route_greedy

EPIS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
ds = build_dataset()
wh = Warehouse(ds.stops_xy)
common = ds.common_items
item_stops = {n: ds.layout_item_stops(ds.layouts[n]) for n in C.LAYOUT_FILES}
days, co, wv = load_orders(ds)
train_days = [d for d in days if d.month <= C.TRAIN_LAST_MONTH]
test_days = [d for d in days if d.month > C.TRAIN_LAST_MONTH]
print(f"days: train {len(train_days)}, test {len(test_days)}; "
      f"orders/day median {np.median([len(days[d]) for d in days]):.0f}", flush=True)

t = time.time()
train_inst = [DayInstance(days[d], item_stops[n], wh, common) for d in train_days for n in C.LAYOUT_FILES]
print(f"train day instances {len(train_inst)} built in {time.time() - t:.0f}s", flush=True)

pol_path = C.CACHE / "batch_policy.pt"
if pol_path.exists() and "--retrain" not in sys.argv:
    pol = BatchPolicy(); pol.load_state_dict(torch.load(pol_path)); info = json.load(open(C.RESULTS / "batching_training.json"))
else:
    t = time.time()
    pol, hist = train_batching(train_inst, episodes=EPIS, window=48)
    torch.save(pol.state_dict(), pol_path)
    info = {"episodes": EPIS, "time_s": time.time() - t, "history": hist}
    json.dump(info, open(C.RESULTS / "batching_training.json", "w"), indent=1, default=float)
pol.eval()

net = QNet(); net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt")); net.eval()

# historical waves: Customer_Order lines grouped by waveNumber (same lines as the orders above)
hist_waves = {}
for w, g in co.groupby("waveNumber"):
    hist_waves.setdefault(g.day.iloc[0], []).append([(int(i), int(u)) for i, u in zip(g.item, g.units)])

rows = []
t_all = time.time()
for d in test_days:
    for n in C.LAYOUT_FILES:
        day = DayInstance(days[d], item_stops[n], wh, common)
        ist = item_stops[n]
        methods = {}
        hw = [[ist[i] for i, _ in w if i in common and i in ist] for w in hist_waves[d]]
        methods["Historical"] = hw
        for name, f in (("FCFS", fcfs), ("Seed", seed_batching)):
            t = time.time()
            b = f(day)
            methods[name] = [[c for k in cart for c in day.cands[k]] for cart in b]
            rows.append({"day": str(d.date()), "layout": n, "method": name + " time", "value": time.time() - t})
        t = time.time()
        b, tot, _ = run_policy(pol, day, greedy=True)
        methods["RL greedy"] = [[c for k in cart for c in day.cands[k]] for cart in b]
        tg = time.time() - t
        best_b, best_tot = b, tot
        for s in range(7):
            b2, tot2, _ = run_policy(pol, day, greedy=False, seed=s)
            if tot2 < best_tot:
                best_b, best_tot = b2, tot2
        methods["RL best-of-8"] = [[c for k in cart for c in day.cands[k]] for cart in best_b]
        rows.append({"day": str(d.date()), "layout": n, "method": "RL greedy time", "value": tg})
        for name, carts in methods.items():
            insts = [Instance(c) for c in carts if c]
            nn_len = sum(wh.route_length(nearest_neighbour(i, wh)) for i in insts)
            sq = sum(l for l, _ in route_greedy(net, insts, wh)) if insts else 0.0
            rows.append({"day": str(d.date()), "layout": n, "method": name, "carts": len(carts),
                         "nn_total": nn_len, "softq_total": sq})
    print(f"{d.date()} done  t {time.time() - t_all:5.0f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(C.RESULTS / "batching_results.csv", index=False)
m = df[df.carts.notna()].groupby(["layout", "method"])[["carts", "nn_total", "softq_total"]].mean()
print(m.round(1))
summary = {}
for n in C.LAYOUT_FILES:
    h = m.loc[(n, "Historical"), "softq_total"]
    summary[n] = {meth: {"carts_per_day": float(m.loc[(n, meth), "carts"]),
                         "softq_total_per_day": float(m.loc[(n, meth), "softq_total"]),
                         "nn_total_per_day": float(m.loc[(n, meth), "nn_total"]),
                         "vs_historical_%": float((1 - m.loc[(n, meth), "softq_total"] / h) * 100)}
                  for meth in ["Historical", "FCFS", "Seed", "RL greedy", "RL best-of-8"]}
tim = df[df.method.str.endswith("time")].groupby("method").value.mean().to_dict()
json.dump({"summary": summary, "test_days": len(test_days), "time_s_per_day": tim,
           "train_episodes": info.get("episodes"), "train_time_s": info.get("time_s")},
          open(C.RESULTS / "batching_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
