"""Stage 3: train the soft Q-learning routing agent (Objective 2).

Training instances: Jan-Jun waves re-mapped onto each of the four provided layouts.
Validation (model selection): July waves. The Aug-Oct test months are never touched here.
"""
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch

from whrl import config as C
from whrl.data import build_dataset
from whrl.routers import make_instance, nearest_neighbour, s_shape
from whrl.sim import Warehouse
from whrl.softq import route_greedy, train_softq

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
ds = build_dataset()
wh = Warehouse(ds.stops_xy)
W = ds.waves
tr = W.waveNumber[(W.split == "train") & (W.month <= 6)].values
va = W.waveNumber[W.month == 7].values

item_stops = {n: ds.layout_item_stops(ds.layouts[n]) for n in C.LAYOUT_FILES}
train_insts = [make_instance(item_stops[n], ds.filtered_wave(w)) for n in item_stops for w in tr]
train_insts = [i for i in train_insts if i.n > 0]
rng0 = np.random.default_rng(1)
val_insts = [make_instance(item_stops[n], ds.filtered_wave(w))
             for n in item_stops for w in rng0.choice(va, 75, replace=False)]
val_insts = [i for i in val_insts if i.n > 0]
val_nn = np.mean([wh.route_length(nearest_neighbour(i, wh)) for i in val_insts])
val_s = np.mean([wh.route_length(s_shape(i, wh)) for i in val_insts])
print(f"train instances {len(train_insts)}  val {len(val_insts)}  val NN {val_nn:.1f}  val S-shape {val_s:.1f}")


def make_batch(n, rng):
    return [train_insts[i] for i in rng.integers(len(train_insts), size=n)]


best = {"v": 1e18}


def eval_fn(net):
    v = float(np.mean([l for l, _ in route_greedy(net, val_insts, wh)]))
    if v < best["v"]:
        best["v"] = v
        torch.save(net.state_dict(), C.CACHE / "softq_routing.pt")
    return round(v, 1)


net, hist = train_softq(make_batch, wh, iters=ITERS, eval_fn=eval_fn, eval_every=100)
json.dump({"history": hist, "val_nn": val_nn, "val_sshape": val_s, "best_val": best["v"]},
          open(C.RESULTS / "routing_training.json", "w"), indent=1)
print("best validation mean length", best["v"])
