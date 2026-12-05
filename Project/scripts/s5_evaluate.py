"""Stage 6: held-out evaluation (Objective 5) and sensitivity checks for the data assumptions.

All numbers are on Aug-Oct 2023 waves, which no model saw during training or selection.
"""
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import torch

from whrl import config as C
from whrl.data import build_dataset, _strip
from whrl.routers import (ROUTERS, Instance, exact_dp, make_instance, nearest_neighbour,
                          ortools_route)
from whrl.sim import Warehouse
from whrl.slotting import SlotEnv, SlotState
from whrl.softq import QNet, route_best_of, route_greedy

QUICK = "--quick" in sys.argv
GAP_SAMPLE = 400
SENS_SAMPLE = 60 if QUICK else 800
EXACT_MAX_ITEMS = 16
_W = {}


def _init():
    ds = build_dataset()
    _W["wh"] = Warehouse(ds.stops_xy)


def _optimum(inst):
    wh = _W["wh"]
    if inst.n == 0:
        return 0.0, "empty"
    v = exact_dp(inst, wh, max_items=EXACT_MAX_ITEMS)
    if v is not None:
        return v, "exact"
    seq = ortools_route(inst, wh, time_limit_s=3.0)
    return wh.route_length(seq), "ortools"


def floor_warehouse(wh: Warehouse, penalty):
    """Sensitivity: treat z as a floor. Virtual node = (stop, z). Changing floor means walking
    to the depot (lift), paying `penalty` per floor, and walking back out."""
    S = len(wh.xy) - 1
    nodes = [(s, z) for z in (1, 2, 3, 4) for s in range(S)]
    s = np.array([n[0] for n in nodes]); z = np.array([n[1] for n in nodes])
    D = wh.D[np.ix_(s, s)]
    via = wh.D[s, wh.depot][:, None] + wh.D[wh.depot, s][None, :] + penalty * np.abs(z[:, None] - z[None, :])
    D = np.where(z[:, None] == z[None, :], D, via)
    dep = wh.D[s, wh.depot] + penalty * (z - 1)
    full = np.zeros((len(nodes) + 1, len(nodes) + 1))
    full[:-1, :-1] = D
    full[:-1, -1] = dep; full[-1, :-1] = dep
    fw = Warehouse.__new__(Warehouse)
    fw.D, fw.depot = full, len(nodes)
    fw.xy = np.vstack([wh.xy[s], wh.xy[-1:]])
    return fw, {n: k for k, n in enumerate(nodes)}


def main():
    t_all = time.time()
    ds = build_dataset()
    wh = Warehouse(ds.stops_xy)
    W = ds.waves
    test = [w for w in W.waveNumber[W.split == "test"] if ds.filtered_wave(w)]
    rng = np.random.default_rng(7)
    gap_waves = set(rng.choice(test, GAP_SAMPLE, replace=False))
    if QUICK:
        test = test[:150]
    print("test waves (non-empty after coverage rule):", len(test))

    # ------------------------------------------------------------- layouts
    meta = pickle.load(open(C.CACHE / "slot_meta.pkl", "rb"))
    sstates = pickle.load(open(C.CACHE / "slot_states.pkl", "rb"))
    layouts = {}
    envs = {}
    for n in C.LAYOUT_FILES:
        layouts[n] = ds.layout_item_stops(ds.layouts[n])
        envs[n] = SlotEnv(ds, wh, ds.layouts[n], meta["top"], meta["cooc"], meta["freq"])
        for m in ("RL-greedy", "RL-best-of-9", "SA-10", "SA-100", "SA-1000", "RL+SA-100", "RL-proposal-HC-100", "Uniform-HC-100"):
            it, ow = sstates[(n, m)]
            layouts[f"{n} + {m}"] = envs[n].decode(SlotState(it, ow))

    # historical 'as picked' locations (only waves whose every pick location has coordinates)
    pw = _strip(pd.read_csv(C.DATA / "Picking_Wave.csv", sep=";", encoding="utf-8-sig"))
    pw["item"] = [ds.item_index[(r, float(s))] for r, s in zip(pw.reference, pw["Size (US)"])]
    pw = pw[pw.waveNumber.isin(test)]
    hist_insts = {}
    for w, g in pw.groupby("waveNumber"):
        g = g[g.item.isin(ds.common_items)]
        if len(g) == 0 or not g.locations.isin(ds.loc_stop).all():
            continue
        cands = [np.array([ds.loc_stop[l] for l in gg.locations.unique()]) for _, gg in g.groupby("item")]
        # an item picked from several historical locations must visit all of them
        flat = []
        for c in cands:
            flat.extend([np.array([s]) for s in c])
        hist_insts[w] = Instance(flat)

    net = QNet(); net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt")); net.eval()

    rows = []
    gap_rows = []
    timing = {}
    main_layouts = list(C.LAYOUT_FILES) + [f"{n} + RL+SA-100" for n in C.LAYOUT_FILES] + \
        [f"{n} + RL-best-of-9" for n in C.LAYOUT_FILES]
    pool = Pool(8, initializer=_init)
    for lname, ist in list(layouts.items()) + [("Historical (as picked)", None)]:
        if ist is None:
            ws = [w for w in test if w in hist_insts]
            insts = [hist_insts[w] for w in ws]
        else:
            ws = test
            insts = [make_instance(ist, ds.filtered_wave(w)) for w in ws]
        res = {}
        for rname, f in ROUTERS.items():
            t = time.time()
            res[rname] = np.array([wh.route_length(f(i, wh)) for i in insts])
            timing.setdefault(rname, []).append((time.time() - t) / len(insts))
        t = time.time()
        res["Soft-Q (greedy)"] = np.array([l for l, _ in route_greedy(net, insts, wh)])
        timing.setdefault("Soft-Q (greedy)", []).append((time.time() - t) / len(insts))
        for rname, v in res.items():
            rows.append({"layout": lname, "router": rname, "waves": len(v), "mean": v.mean(),
                         "median": np.median(v), "std": v.std()})
        # optimum / gap study on the fixed sample, for the main layouts
        if lname in main_layouts or ist is None:
            sel = [k for k, w in enumerate(ws) if w in gap_waves]
            sub = [insts[k] for k in sel]
            t = time.time()
            bo = np.array(route_best_of(net, sub, wh, k=16))
            timing.setdefault("Soft-Q (best of 16)", []).append((time.time() - t) / len(sub))
            t = time.time()
            opt = pool.map(_optimum, sub, chunksize=4)
            timing.setdefault("Optimum (DP / OR-Tools, 8 procs)", []).append((time.time() - t) / len(sub))
            optv = np.array([o[0] for o in opt])
            exact = np.array([o[1] == "exact" for o in opt])
            cand = {r: res[r][sel] for r in res}
            cand["Soft-Q (best of 16)"] = bo
            # reference: exact optimum where the DP is tractable; otherwise the best route
            # found by any method (OR-Tools 3 s GLS, heuristics, Soft-Q) = 'best known'
            ref = np.minimum.reduce([optv] + list(cand.values()))
            ref = np.where(exact, optv, ref)
            g = {"layout": lname, "waves": len(sub), "share_exact": float(exact.mean()),
                 "reference_mean": ref.mean()}
            for rname, v in cand.items():
                rel = (v - ref) / np.maximum(ref, 1) * 100
                g[f"{rname} mean"] = v.mean()
                g[f"{rname} gap% (exact subset)"] = float(rel[exact].mean()) if exact.any() else np.nan
                g[f"{rname} gap% (all, vs best known)"] = float(rel.mean())
            ov = (optv - ref) / np.maximum(ref, 1) * 100
            g["OR-Tools gap% (large waves, vs best known)"] = float(ov[~exact].mean()) if (~exact).any() else np.nan
            gap_rows.append(g)
        print(f"{lname:28s}", {k: round(float(v.mean()), 1) for k, v in res.items()}, flush=True)
    pool.close()

    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS / ("quick_eval_layout_router.csv" if QUICK else "eval_layout_router.csv"), index=False)
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(C.RESULTS / ("quick_eval_gap_to_optimum.csv" if QUICK else "eval_gap_to_optimum.csv"), index=False)
    tim = {k: float(np.mean(v)) * 1000 for k, v in timing.items()}

    # ------------------------------------------------------------- sensitivity checks (NN router)
    sens = {}
    test_s = list(rng.choice(test, SENS_SAMPLE, replace=False))
    check_layouts = list(C.LAYOUT_FILES) + [f"{n} + SA-1000" for n in C.LAYOUT_FILES] + [f"{n} + RL-best-of-9" for n in C.LAYOUT_FILES]
    for dep in C.DEPOTS:
        w2 = Warehouse(ds.stops_xy, depot=dep)
        sens[f"depot={dep}"] = {l: float(np.mean([w2.route_length(nearest_neighbour(make_instance(layouts[l], ds.filtered_wave(w)), w2))
                                                  for w in test_s if make_instance(layouts[l], ds.filtered_wave(w)).n]))
                                for l in check_layouts}
    # z as floors
    fw, node = floor_warehouse(wh, C.FLOOR_PENALTY_LU)
    for n in C.LAYOUT_FILES:
        s = ds.layouts[n].copy()
        s["z"] = s["loc"].map(ds.loc_z)
        s["stop"] = [node[(a, int(b))] for a, b in zip(s.stop, s.z)]
        ist = ds.layout_item_stops(s)
        sens.setdefault(f"z=floor (penalty {C.FLOOR_PENALTY_LU:.0f} LU/floor)", {})[n] = float(np.mean(
            [fw.route_length(nearest_neighbour(make_instance(ist, ds.filtered_wave(w)), fw))
             for w in test_s if make_instance(ist, ds.filtered_wave(w)).n]))
    # coverage rule: each layout on all items it holds (instead of the common set)
    for n in C.LAYOUT_FILES:
        ist = layouts[n]
        v = [wh.route_length(nearest_neighbour(make_instance(ist, ds.wave_items[w]), wh))
             for w in test_s if make_instance(ist, ds.wave_items[w]).n]
        sens.setdefault("coverage=own items (not common set)", {})[n] = float(np.mean(v))
    for k, d in sens.items():
        order = sorted(d, key=d.get)
        sens[k] = {"mean_length": d, "ranking": order}

    json.dump({"timing_ms_per_wave": tim, "sensitivity": sens, "n_test_waves": len(test),
               "n_hist_waves": len(hist_insts), "gap_sample": GAP_SAMPLE,
               "runtime_s": time.time() - t_all},
              open(C.RESULTS / ("quick_eval_summary.json" if QUICK else "eval_summary.json"), "w"), indent=1)
    print(json.dumps(tim, indent=1))
    print(json.dumps({k: v["ranking"] for k, v in sens.items()}, indent=1))


if __name__ == "__main__":
    main()
