"""Evidence that the soft-Q router actually learned (before vs after training).

1. Iteration-0 point: the untrained network (exactly the initial weights of the training run,
   torch seed 0, plus seeds 1-4 for spread) is routed greedily on the same 300 July validation
   instances used in s3. Added to the training curve -> figures/routing_training_with_init.png
2. Before/after routes: untrained vs trained network on the same Hybrid test waves
   (the three s12 case-study waves) -> figures/route_before_after_<wave>.png
Numbers -> results/routing_learning_evidence.json
"""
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
from whrl.routers import make_instance, nearest_neighbour, s_shape
from whrl.sim import Warehouse
from whrl.softq import QNet, route_greedy

ds = build_dataset()
wh = Warehouse(ds.stops_xy)
W = ds.waves

# ---- same validation set as scripts/s3_routing_agent.py
va = W.waveNumber[W.month == 7].values
item_stops = {n: ds.layout_item_stops(ds.layouts[n]) for n in C.LAYOUT_FILES}
rng0 = np.random.default_rng(1)
val_insts = [make_instance(item_stops[n], ds.filtered_wave(w))
             for n in item_stops for w in rng0.choice(va, 75, replace=False)]
val_insts = [i for i in val_insts if i.n > 0]


def mean_len(net, insts):
    return float(np.mean([l for l, _ in route_greedy(net, insts, wh)]))


def untrained(seed):
    torch.manual_seed(seed)          # train_softq does torch.manual_seed(seed) then QNet()
    net = QNet(); net.eval()
    return net


trained = QNet(); trained.load_state_dict(torch.load(C.CACHE / "softq_routing.pt")); trained.eval()
rt = json.load(open(C.RESULTS / "routing_training.json"))

init_runs = {s: mean_len(untrained(s), val_insts) for s in range(5)}
trained_val = mean_len(trained, val_insts)
print("untrained (iteration 0) July validation:", {k: round(v, 1) for k, v in init_runs.items()})
print(f"trained: {trained_val:.1f}  S-shape {rt['val_sshape']:.1f}  NN {rt['val_nn']:.1f}")

# ---- 1. training curve with the iteration-0 point
h = np.array([[0, init_runs[0]]] + rt["history"])
plt.figure(figsize=(6.5, 3.8))
plt.plot(h[:, 0], h[:, 1], marker="o", ms=3, label="Soft-Q greedy (July validation)")
plt.scatter([0], [init_runs[0]], s=60, c="tab:red", zorder=5, label="untrained network (iteration 0)")
plt.axhline(rt["val_nn"], ls="--", c="gray", label="nearest-neighbour")
plt.axhline(rt["val_sshape"], ls=":", c="k", label="S-shape")
plt.xlabel("training iteration (32 episodes each)"); plt.ylabel("mean route length (LU)")
plt.title("Soft-Q router: route length on unseen July waves during training", fontsize=10)
plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(C.FIGS / "routing_training_with_init.png", dpi=140); plt.close()

# ---- 2. before/after routes on the s12 case-study waves (Hybrid layout)
ist = item_stops["Hybrid"]
aisles = sorted(set(ds.stops_xy[:, 1]))
sl = pd.read_csv(C.DATA / "Storage_Location.csv")


def walk(seq):
    pts = [wh.xy[wh.depot]]
    for s in list(seq) + [wh.depot]:
        p, q = pts[-1], wh.xy[s]
        if p[1] != q[1]:
            c = min(C.CROSS_AISLES_X, key=lambda c: abs(p[0] - c) + abs(q[0] - c))
            pts += [np.array([c, p[1]]), np.array([c, q[1]])]
        pts.append(q)
    return np.array(pts)


def background(ax):
    for a in aisles:
        ax.plot([C.CROSS_AISLES_X[0], C.CROSS_AISLES_X[2]], [a, a], color="#e3e3e3", lw=.8, zorder=0)
    for c in C.CROSS_AISLES_X:
        ax.plot([c, c], [min(aisles), max(aisles)], color="#e3e3e3", lw=.8, zorder=0)
    ax.scatter(sl.x, sl.y, s=1.5, c="#c8c8c8", marker="s", zorder=0)


cases = {}
net0 = untrained(0)
for w in [42425, 42342, 42970]:
    inst = make_instance(ist, ds.filtered_wave(w))
    r = {"Untrained network (iteration 0)": list(route_greedy(net0, [inst], wh)[0][1]),
         "Trained Soft-Q (after learning)": list(route_greedy(trained, [inst], wh)[0][1])}
    L = {m: wh.route_length(s) for m, s in r.items()}
    cases[w] = {m: round(v, 1) for m, v in L.items()}
    cols = ["#b2182b", "#1b9e77"]
    used = np.concatenate([walk(s) for s in r.values()])
    x0, y0 = used.min(0) - 40
    x1, y1 = used.max(0) + 40
    fig, axs = plt.subplots(1, 2, figsize=(9, 8), sharey=True)
    for ax, (m, seq), col in zip(axs, r.items(), cols):
        background(ax)
        ax.scatter(*wh.xy[inst.U].T, s=12, c="#9a9a9a", alpha=.45, zorder=2, label="unused candidate")
        P = walk(seq)
        ax.plot(P[:, 0], P[:, 1], color=col, lw=2, zorder=3)
        chosen = list(dict.fromkeys(seq))
        ax.scatter(*wh.xy[chosen].T, s=55, c=col, edgecolor="k", lw=.6, zorder=4, label="chosen pick stop")
        for i, s in enumerate(chosen, 1):
            ax.annotate(str(i), wh.xy[s], xytext=(4, 4), textcoords="offset points", fontsize=8,
                        weight="bold", zorder=5)
        ax.scatter(*wh.xy[wh.depot], s=160, marker="*", c="red", zorder=5, label="depot")
        ax.set_title(f"{m}\n{L[m]:.0f} LU, {len(chosen)} stops, {len({wh.xy[x][1] for x in seq})} aisles",
                     color=col, fontsize=10)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    hnd, lab = axs[0].get_legend_handles_labels()
    fig.legend(hnd, lab, loc="lower center", ncol=3, fontsize=8, frameon=False)
    a, b = L.values()
    fig.suptitle(f"Same network, same wave, before vs after training: Hybrid layout, test wave {w} "
                 f"({inst.n} item groups)\nLearning shortened this route by {a - b:.0f} LU ({(a - b) / a * 100:.1f}%)",
                 fontsize=11)
    plt.tight_layout(rect=(0, .04, 1, .93)); plt.savefig(C.FIGS / f"route_before_after_{w}.png", dpi=140)
    plt.close()
    print(w, cases[w])

json.dump({"val_untrained_by_seed": init_runs, "val_trained": trained_val,
           "val_sshape": rt["val_sshape"], "val_nn": rt["val_nn"], "case_waves": cases},
          open(C.RESULTS / "routing_learning_evidence.json", "w"), indent=1)
