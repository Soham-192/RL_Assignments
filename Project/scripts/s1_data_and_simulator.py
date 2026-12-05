"""Stage 1+2: build the cleaned dataset, verify the simulator, sanity-check routers."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from whrl import config as C
from whrl.data import build_dataset
from whrl.routers import (ROUTERS, check_route, exact_dp, make_instance, ortools_route)
from whrl.sim import Warehouse, verify_with_networkx

ds = build_dataset(force="--force" in sys.argv)
wh = Warehouse(ds.stops_xy)
err = verify_with_networkx(wh)
ds.stats["closed_form_vs_networkx_max_abs_error"] = err
print("closed-form vs NetworkX max |error|:", err)

# items per wave after the coverage rule
n_items = [len(ds.filtered_wave(w)) for w in ds.waves.waveNumber]
ds.stats["items_per_wave_median"] = float(np.median(n_items))
ds.stats["items_per_wave_max"] = int(np.max(n_items))
ds.stats["waves_empty_after_common_rule"] = int(sum(n == 0 for n in n_items))

rng = np.random.default_rng(0)
test = ds.waves.waveNumber[ds.waves.split == "test"].values
sample = rng.choice(test, 60, replace=False)
for lname in C.LAYOUT_FILES:
    ist = ds.layout_item_stops(ds.layouts[lname])
    res = {k: [] for k in list(ROUTERS) + ["OR-Tools", "Exact"]}
    nmerged = []
    for w in sample:
        inst = make_instance(ist, ds.filtered_wave(w))
        if inst.n == 0:
            continue
        nmerged.append(inst.n)
        for k, f in ROUTERS.items():
            seq = f(inst, wh)
            assert check_route(inst, seq), (k, w)
            res[k].append(wh.route_length(seq))
        seq = ortools_route(inst, wh, 0.3)
        assert check_route(inst, seq)
        res["OR-Tools"].append(wh.route_length(seq))
        t = time.time()
        ex = exact_dp(inst, wh, max_items=12)
        res["Exact"].append(np.nan if ex is None else ex)
    or_ = np.array(res["OR-Tools"]); ex = np.array(res["Exact"])
    ok = ~np.isnan(ex)
    print(lname, {k: round(float(np.nanmean(v)), 1) for k, v in res.items()},
          "merged items median", np.median(nmerged),
          "| OR-Tools==exact on", int((np.abs(or_[ok] - ex[ok]) < 1e-6).sum()), "/", int(ok.sum()),
          "min(exact-or)", float((ex[ok] - or_[ok]).min()) if ok.any() else None)

json.dump({k: v for k, v in ds.stats.items()}, open(C.RESULTS / "data_stats.json", "w"), indent=1, default=str)
print(json.dumps(ds.stats, indent=1, default=str)[:3000])
