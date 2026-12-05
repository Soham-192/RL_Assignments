"""Extension 1: raise the routing agent's candidate limit K (stops considered per remaining item).

The agent was trained with K = 3. Here we
  1. evaluate the K = 3 network unchanged at K = 3, 5, 8 and no pruning (the attention
     encoder accepts any number of candidates);
  2. fine-tune the network at K = 6 on Jan-Jun waves (model selection on July) and evaluate it;
  3. report the gap to the exact optimum and the time per wave on the same 400 Aug-Oct test
     waves x 4 provided layouts used in s5.
Optima are cached in results/cache/optima_gap_sample.pkl (reused by later scripts).
Arg: fine-tuning iterations (default 600).
"""
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch

from whrl import config as C
from whrl import softq
from whrl.data import build_dataset
from whrl.routers import exact_dp, make_instance, ortools_route
from whrl.sim import Warehouse
from whrl.softq import QNet, route_best_of, route_greedy, train_softq

EXACT_MAX_ITEMS = 16
_W = {}


def _init():
    _W["wh"] = Warehouse(build_dataset().stops_xy)


def _optimum(inst):
    wh = _W["wh"]
    v = exact_dp(inst, wh, max_items=EXACT_MAX_ITEMS)
    if v is not None:
        return v, True
    return wh.route_length(ortools_route(inst, wh, time_limit_s=3.0)), False


def main():
    FT_ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    ds = build_dataset()
    wh = Warehouse(ds.stops_xy)
    W = ds.waves
    test = [w for w in W.waveNumber[W.split == "test"] if ds.filtered_wave(w)]
    rng = np.random.default_rng(7)                      # same sample as s5
    gap_waves = sorted(set(rng.choice(test, 400, replace=False)))
    item_stops = {n: ds.layout_item_stops(ds.layouts[n]) for n in C.LAYOUT_FILES}
    sample = {n: [make_instance(item_stops[n], ds.filtered_wave(w)) for w in gap_waves] for n in C.LAYOUT_FILES}

    cache = C.CACHE / "optima_gap_sample.pkl"
    if cache.exists():
        opt = pickle.load(open(cache, "rb"))
    else:
        t = time.time()
        with Pool(10, initializer=_init) as pool:
            opt = {n: pool.map(_optimum, sample[n], chunksize=2) for n in C.LAYOUT_FILES}
        pickle.dump(opt, open(cache, "wb"))
        print(f"optima computed in {time.time() - t:.0f}s", flush=True)

    # ------------------------------------------------ fine-tune at K = 6
    K_FT = 6
    ft_path = C.CACHE / f"softq_routing_k{K_FT}.pt"
    base_sd = torch.load(C.CACHE / "softq_routing.pt")
    ft_info = {}
    if not ft_path.exists():
        tr = W.waveNumber[(W.split == "train") & (W.month <= 6)].values
        va = W.waveNumber[W.month == 7].values
        train_insts = [i for n in item_stops for w in tr
                       if (i := make_instance(item_stops[n], ds.filtered_wave(w))).n > 0]
        rng0 = np.random.default_rng(1)
        val_insts = [i for n in item_stops for w in rng0.choice(va, 75, replace=False)
                     if (i := make_instance(item_stops[n], ds.filtered_wave(w))).n > 0]
        softq.set_k(K_FT)
        net0 = QNet(); net0.load_state_dict(base_sd)
        v0 = float(np.mean([l for l, _ in route_greedy(net0, val_insts, wh)]))
        best = {"v": v0}
        torch.save(base_sd, ft_path)
        print(f"July validation at K={K_FT} before fine-tuning: {v0:.1f}", flush=True)

        def eval_fn(net):
            v = float(np.mean([l for l, _ in route_greedy(net, val_insts, wh)]))
            if v < best["v"]:
                best["v"] = v
                torch.save(net.state_dict(), ft_path)
            return round(v, 1)

        t = time.time()
        _, hist = train_softq(lambda n, r: [train_insts[i] for i in r.integers(len(train_insts), size=n)], wh,
                              iters=FT_ITERS, alpha0=0.01, alpha1=0.003, lr=1e-4, seed=3, eval_fn=eval_fn,
                              eval_every=50, init=base_sd)
        ft_info = {"iters": FT_ITERS, "val_before": v0, "val_best": best["v"], "history": hist,
                   "time_s": time.time() - t}
        json.dump(ft_info, open(C.RESULTS / "routing_k6_finetune.json", "w"), indent=1)

    # ------------------------------------------------ evaluate
    nets = {"K=3 net": base_sd, f"K={K_FT} fine-tuned net": torch.load(ft_path)}
    configs = [("K=3 net", 3), ("K=3 net", 5), ("K=3 net", 8), ("K=3 net", None),
               (f"K={K_FT} fine-tuned net", K_FT), (f"K={K_FT} fine-tuned net", None)]
    rows = []
    for net_name, k in configs:
        net = QNet(); net.load_state_dict(nets[net_name]); net.eval()
        softq.set_k(k)
        for n in C.LAYOUT_FILES:
            insts = sample[n]
            optv = np.array([o[0] for o in opt[n]]); ex = np.array([o[1] for o in opt[n]])
            t = time.time(); g = np.array([l for l, _ in route_greedy(net, insts, wh)]); tg = time.time() - t
            t = time.time(); b = np.array(route_best_of(net, insts, wh, k=16)); tb = time.time() - t
            ref = np.where(ex, optv, np.minimum.reduce([optv, g, b]))
            rows.append({"net": net_name, "K": "all" if k is None else k, "layout": n,
                         "greedy gap%": float(((g - ref) / ref * 100)[ex].mean()),
                         "best-of-16 gap%": float(((b - ref) / ref * 100)[ex].mean()),
                         "greedy mean": float(g.mean()), "best-of-16 mean": float(b.mean()),
                         "greedy ms/wave": tg / len(insts) * 1000, "best-of-16 ms/wave": tb / len(insts) * 1000})
            print(rows[-1], flush=True)
    softq.set_k(3)
    json.dump({"rows": rows, "finetune": ft_info or json.load(open(C.RESULTS / "routing_k6_finetune.json"))},
              open(C.RESULTS / "routing_k_study.json", "w"), indent=1)


if __name__ == "__main__":
    main()
