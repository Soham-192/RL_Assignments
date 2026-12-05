"""Figures for the report."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from whrl import config as C
from whrl.data import build_dataset
from whrl.routers import make_instance, ortools_route, s_shape
from whrl.sim import Warehouse
from whrl.softq import QNet, route_greedy

ds = build_dataset()
wh = Warehouse(ds.stops_xy)

# 1. warehouse graph + example routes ------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 11))
aisles = sorted(set(ds.stops_xy[:, 1]))
for a in aisles:
    ax.plot([C.CROSS_AISLES_X[0], C.CROSS_AISLES_X[2]], [a, a], color="#ccc", lw=.8, zorder=0)
for c in C.CROSS_AISLES_X:
    ax.plot([c, c], [min(aisles), max(aisles)], color="#ccc", lw=.8, zorder=0)
sl = pd.read_csv(C.DATA / "Storage_Location.csv")
ax.scatter(sl.x, sl.y, s=2, c="#999", marker="s", label="storage locations")
ist = ds.layout_item_stops(ds.layouts["Hybrid"])
test = [w for w in ds.waves.waveNumber[ds.waves.split == "test"] if ds.filtered_wave(w)]
inst = None
for w in test:
    inst = make_instance(ist, ds.filtered_wave(w))
    if 10 <= inst.n <= 12:
        break
net = QNet(); net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt"))
routes = {"S-shape": s_shape(inst, wh), "Soft-Q": route_greedy(net, [inst], wh)[0][1],
          "OR-Tools": ortools_route(inst, wh, 3.0)}
cols = {"S-shape": "#d95f02", "Soft-Q": "#1b9e77", "OR-Tools": "#7570b3"}


def walk(seq):
    pts = [wh.xy[wh.depot]]
    for s in list(seq) + [wh.depot]:
        p, q = pts[-1], wh.xy[s]
        if p[1] != q[1]:
            c = min(C.CROSS_AISLES_X, key=lambda c: abs(p[0] - c) + abs(q[0] - c))
            pts += [np.array([c, p[1]]), np.array([c, q[1]])]
        pts.append(q)
    return np.array(pts)


for k, (name, seq) in enumerate(routes.items()):
    P = walk(seq) + (k - 1) * 6
    ax.plot(P[:, 0], P[:, 1], color=cols[name], lw=1.4, label=f"{name}: {wh.route_length(seq):.0f} LU")
ax.scatter(*wh.xy[inst.U].T, s=14, c="k", zorder=3, label="candidate stops")
ax.scatter(*wh.xy[wh.depot], s=80, marker="*", c="red", zorder=4, label="depot (assumed CC-01)")
ax.set_title(f"Hybrid layout, test wave {w}: {inst.n} item groups")
ax.legend(loc="upper right", fontsize=7); ax.set_aspect("equal")
plt.tight_layout(); plt.savefig(C.FIGS / "warehouse_routes.png", dpi=140); plt.close()

# 2. routing training curve -------------------------------------------------------------
rt = json.load(open(C.RESULTS / "routing_training.json"))
h = np.array(rt["history"])
plt.figure(figsize=(6, 3.5))
plt.plot(h[:, 0], h[:, 1], label="Soft-Q greedy (validation, July)")
plt.axhline(rt["val_nn"], ls="--", c="gray", label="nearest-neighbour")
plt.axhline(rt["val_sshape"], ls=":", c="k", label="S-shape")
plt.xlabel("iteration"); plt.ylabel("mean route length (LU)"); plt.legend(); plt.tight_layout()
plt.savefig(C.FIGS / "routing_training.png", dpi=140); plt.close()

# 3. PPO curve ------------------------------------------------------------------------
sr = json.load(open(C.RESULTS / "slotting_results.json"))
hh = np.array(sr["ppo_history"])
k = 20
ma = np.convolve(hh[:, 1], np.ones(k) / k, mode="valid")
plt.figure(figsize=(6, 3.5))
plt.plot(hh[:, 0], hh[:, 1], alpha=.25, label="episode")
plt.plot(hh[k - 1:, 0], ma, label=f"moving average ({k})")
plt.axhline(0, c="k", lw=.6)
plt.xlabel("episode"); plt.ylabel("route length reduction in episode (%)"); plt.legend(); plt.tight_layout()
plt.savefig(C.FIGS / "slotting_ppo_training.png", dpi=140); plt.close()

# 4. layout x router table chart --------------------------------------------------------
t = pd.read_csv(C.RESULTS / "eval_layout_router.csv")
lays = list(C.LAYOUT_FILES) + [f"{n} + RL-best-of-9" for n in C.LAYOUT_FILES] + \
    [f"{n} + SA-1000" for n in C.LAYOUT_FILES]
routers = ["S-shape", "Largest-gap", "Nearest-neighbour", "Soft-Q (greedy)"]
piv = t.pivot(index="layout", columns="router", values="mean").loc[lays, routers]
ax = piv.plot.bar(figsize=(12, 4.5), width=.8)
ax.set_ylabel("mean route length per wave (LU), Aug-Oct"); ax.set_xlabel("")
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
plt.xticks(rotation=25, ha="right"); plt.tight_layout()
plt.savefig(C.FIGS / "layout_router_test.png", dpi=140); plt.close()
# 5. slotting: improvement vs number of layout evaluations ---------------------------------
res = sr["results"]
fig, ax = plt.subplots(figsize=(7, 4))
mk = {"Random": "o", "Class": "s", "Dedicated": "^", "Hybrid": "D"}
for n, r in res.items():
    b = r["base"]
    sa = [(10, r["SA-10"]), (100, r["SA-100"]), (1000, r["SA-1000"])]
    ax.plot([x for x, _ in sa], [(b - c) / b * 100 for _, c in sa], marker=mk[n], color="#4c72b0", alpha=.8,
            label="SA" if n == "Random" else None)
    ax.scatter([9], [(b - r["RL-best-of-9"]) / b * 100], marker=mk[n], color="#c44e52", s=60,
               label="PPO best-of-9" if n == "Random" else None, zorder=3)
    ax.scatter([100], [(b - r["RL-proposal-HC-100"]) / b * 100], marker=mk[n], color="#55a868", s=60,
               label="PPO-proposal local search" if n == "Random" else None, zorder=3)
    ax.annotate(n, (1000, (b - r["SA-1000"]) / b * 100), xytext=(5, 0), textcoords="offset points", fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("layout evaluations (log)"); ax.set_ylabel("route length reduction vs base (%)")
ax.set_title("Slotting on RBM-sampled waves (Hybrid unseen in PPO training)")
ax.legend(fontsize=8); plt.tight_layout()
plt.savefig(C.FIGS / "slotting_budget.png", dpi=140); plt.close()
print("figures written to", C.FIGS)
