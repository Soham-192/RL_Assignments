"""Route figures that explain *why* the routers differ (follow-up to s6 warehouse_routes.png).

Outputs (results/figures/):
  route_panels_<case>.png   one panel per router, zoomed to the visited area: chosen pick stops
                            coloured and numbered in visit order, unused candidate stops faded,
                            extra length vs OR-Tools in each title. Three cases are picked
                            automatically from the Hybrid test waves:
                              tie        - all three routers equal (like the s6 example)
                              softq_loss - Soft-Q clearly longer than OR-Tools
                              softq_win  - Soft-Q beats S-shape
  route_gap_distribution.png  per-wave gap to OR-Tools for S-shape and Soft-Q (how typical each case is)
  route_choice_stats.png      gap vs wave size, and how many stops/aisles each router visits
"""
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

N_WAVES = 150          # Hybrid test waves sampled for the statistics
ORT_SECONDS = 1.0      # OR-Tools time limit per wave (reference route)
COLS = {"S-shape": "#d95f02", "Soft-Q": "#1b9e77", "OR-Tools": "#7570b3"}

ds = build_dataset()
wh = Warehouse(ds.stops_xy)
sl = pd.read_csv(C.DATA / "Storage_Location.csv")
aisles = sorted(set(ds.stops_xy[:, 1]))
ist = ds.layout_item_stops(ds.layouts["Hybrid"])
net = QNet(); net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt")); net.eval()

# ------------------------------------------------------------------ solve sample of test waves
test = [w for w in ds.waves.waveNumber[ds.waves.split == "test"] if ds.filtered_wave(w)]
rng = np.random.default_rng(0)
sample = rng.choice(test, size=min(N_WAVES, len(test)), replace=False)
insts = [make_instance(ist, ds.filtered_wave(w)) for w in sample]
keep = [k for k, i in enumerate(insts) if i.n >= 2]
sample, insts = [sample[k] for k in keep], [insts[k] for k in keep]

sq = route_greedy(net, insts, wh)
rows, routes = [], {}
for k, (w, inst) in enumerate(zip(sample, insts)):
    r = {"S-shape": s_shape(inst, wh), "Soft-Q": list(sq[k][1]), "OR-Tools": ortools_route(inst, wh, ORT_SECONDS)}
    L = {m: wh.route_length(s) for m, s in r.items()}
    ref = min(L.values())                     # best known (OR-Tools is not always optimal)
    routes[w] = (inst, r, L)
    rows.append({"wave": w, "groups": inst.n, "candidates": len(inst.U), **{f"L_{m}": v for m, v in L.items()},
                 **{f"gap_{m}": (v - ref) / ref * 100 for m, v in L.items()},
                 **{f"stops_{m}": len(set(s)) for m, s in r.items()},
                 **{f"aisles_{m}": len({wh.xy[x][1] for x in s}) for m, s in r.items()}})
    if (k + 1) % 25 == 0:
        print(f"{k + 1}/{len(insts)} waves solved", flush=True)
df = pd.DataFrame(rows)
df.to_csv(C.RESULTS / "route_case_study.csv", index=False)


# ------------------------------------------------------------------ helpers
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


def panels(w, tag, why):
    inst, r, L = routes[w]
    ref = min(L.values())
    used = np.concatenate([walk(s) for s in r.values()])
    x0, y0 = used.min(0) - 40
    x1, y1 = used.max(0) + 40
    width = float(np.clip(3 * 6.0 * (x1 - x0) / (y1 - y0) + 1.5, 8, 15))
    fig, axs = plt.subplots(1, 3, figsize=(width, 7), sharey=True)
    for ax, (m, seq) in zip(axs, r.items()):
        background(ax)
        ax.scatter(*wh.xy[inst.U].T, s=12, c="#9a9a9a", alpha=.45, zorder=2, label="unused candidate")
        P = walk(seq)
        ax.plot(P[:, 0], P[:, 1], color=COLS[m], lw=2, zorder=3)
        chosen = list(dict.fromkeys(seq))
        ax.scatter(*wh.xy[chosen].T, s=55, c=COLS[m], edgecolor="k", lw=.6, zorder=4, label="chosen pick stop")
        for i, s in enumerate(chosen, 1):
            ax.annotate(str(i), wh.xy[s], xytext=(4, 4), textcoords="offset points", fontsize=8,
                        weight="bold", zorder=5)
        ax.scatter(*wh.xy[wh.depot], s=160, marker="*", c="red", zorder=5, label="depot")
        gap = (L[m] - ref) / ref * 100
        ax.set_title(f"{m}: {L[m]:.0f} LU  ({'best' if gap < .05 else f'+{L[m] - ref:.0f} LU, +{gap:.1f}%'})\n"
                     f"{len(chosen)} stops, {len({wh.xy[x][1] for x in seq})} aisles", color=COLS[m], fontsize=10)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"Hybrid layout, test wave {int(w)}: {inst.n} item groups, {len(inst.U)} candidate stops\n{why}",
                 fontsize=11)
    plt.tight_layout(rect=(0, .04, 1, .93)); plt.savefig(C.FIGS / f"route_panels_{tag}.png", dpi=140); plt.close()


# ------------------------------------------------------------------ pick the three cases
mid = df[(df.groups >= 6) & (df.groups <= 14)]
pool = mid if len(mid) > 10 else df
tie = df[(df["gap_S-shape"] < .05) & (df["gap_Soft-Q"] < .05) & (df["gap_OR-Tools"] < .05) & (df.groups >= 3)]
cases = []
if len(tie):
    cases.append((tie.sort_values("groups").iloc[len(tie) // 2].wave, "tie",
                  "Easy wave: all picks fit in two aisles, so every router reaches the same length "
                  "(stops/order differ, the outer loop is identical)"))
loss = pool.sort_values("gap_Soft-Q", ascending=False)
if len(loss) and loss.iloc[0]["gap_Soft-Q"] > 1:
    cases.append((loss.iloc[0].wave, "softq_loss",
                  "Soft-Q picks a far-away copy of an item / extra aisle, so its tour is longer"))
win = pool.assign(d=pool["L_S-shape"] - pool["L_Soft-Q"]).sort_values("d", ascending=False)
if len(win) and win.iloc[0].d > 0:
    cases.append((win.iloc[0].wave, "softq_win",
                  "Soft-Q beats the S-shape heuristic by choosing closer pick locations / a better order"))
for w, tag, why in cases:
    panels(w, tag, why)

# ------------------------------------------------------------------ gap distribution
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
bins = np.arange(0, max(5, df[["gap_S-shape", "gap_Soft-Q"]].max().max()) + 5, 2.5)
for m in ["S-shape", "Soft-Q"]:
    g = df[f"gap_{m}"]
    axs[0].hist(g, bins=bins, alpha=.55, color=COLS[m],
                label=f"{m}: mean {g.mean():.1f}%, ties {np.mean(g < .05) * 100:.0f}% of waves")
axs[0].set_xlabel("extra length vs best known route (%)"); axs[0].set_ylabel("number of waves")
axs[0].set_title(f"Gap to best route, {len(df)} Hybrid test waves"); axs[0].legend(fontsize=8)
lim = [df[["L_S-shape", "L_Soft-Q"]].min().min() * .95, df[["L_S-shape", "L_Soft-Q"]].max().max() * 1.03]
sc = axs[1].scatter(df["L_S-shape"], df["L_Soft-Q"], c=df.groups, cmap="viridis", s=18)
axs[1].plot(lim, lim, "k--", lw=.8)
n_b, n_w = (df["L_Soft-Q"] < df["L_S-shape"] - .5).sum(), (df["L_Soft-Q"] > df["L_S-shape"] + .5).sum()
axs[1].text(.03, .95, f"above line: Soft-Q longer ({n_w} waves)\nbelow line: Soft-Q shorter ({n_b} waves)\n"
            f"on line: equal ({len(df) - n_b - n_w})", transform=axs[1].transAxes, va="top", fontsize=8)
axs[1].set_xlim(lim); axs[1].set_ylim(lim)
axs[1].set_xlabel("S-shape route length (LU)"); axs[1].set_ylabel("Soft-Q route length (LU)")
axs[1].set_title("Soft-Q vs S-shape, per wave"); plt.colorbar(sc, ax=axs[1], label="item groups")
plt.tight_layout(); plt.savefig(C.FIGS / "route_gap_distribution.png", dpi=140); plt.close()

# ------------------------------------------------------------------ gap vs size, stops/aisles visited
df["size_bin"] = pd.cut(df.groups, [0, 5, 10, 15, 20, 30, 1000], labels=["≤5", "6-10", "11-15", "16-20", "21-30", ">30"])
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
g = df.groupby("size_bin", observed=True)
xs = np.arange(len(g)); wbar = .38
for j, m in enumerate(["S-shape", "Soft-Q"]):
    axs[0].bar(xs + (j - .5) * wbar, g[f"gap_{m}"].mean(), wbar, color=COLS[m], label=m)
axs[0].set_xticks(xs, [f"{b}\n(n={len(v)})" for b, v in g])
axs[0].set_xlabel("item groups in wave"); axs[0].set_ylabel("mean gap to best route (%)")
axs[0].set_title("When do the routers diverge?"); axs[0].legend(fontsize=8)
ms = ["S-shape", "Soft-Q", "OR-Tools"]
for j, m in enumerate(ms):
    axs[1].bar(np.arange(2) + (j - 1) * .27, [df[f"stops_{m}"].mean(), df[f"aisles_{m}"].mean()], .27,
               color=COLS[m], label=m)
axs[1].set_xticks([0, 1], ["pick stops visited", "aisles entered"])
axs[1].set_ylabel("mean per wave"); axs[1].set_title("Where the extra distance comes from"); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(C.FIGS / "route_choice_stats.png", dpi=140); plt.close()

print(df[[c for c in df if c.startswith("gap_")]].describe().round(2))
print("cases:", [(int(w), t) for w, t, _ in cases])
print("figures written to", C.FIGS)
