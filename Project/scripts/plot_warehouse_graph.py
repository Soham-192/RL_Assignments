"""Draw the navigation graph built by the simulator (Stage 2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from whrl import config as C
from whrl.data import build_dataset, load_support_points
from whrl.sim import Warehouse

ds = build_dataset()
wh = Warehouse(ds.stops_xy)
sp = load_support_points()
sl = pd.read_csv(C.DATA / "Storage_Location.csv")
aisles = sorted(set(ds.stops_xy[:, 1]))

fig, ax = plt.subplots(figsize=(8, 12))
for a in aisles:      # horizontal picking aisles
    ax.plot([C.CROSS_AISLES_X[0], C.CROSS_AISLES_X[2]], [a, a], color="#4c72b0", lw=1, zorder=1)
for c in C.CROSS_AISLES_X:   # vertical cross aisles
    ax.plot([c, c], [min(aisles), max(aisles)], color="#4c72b0", lw=2, zorder=1)
ax.scatter(sl.x, sl.y, s=6, marker="s", c="#bbb", label="storage locations (rack faces)", zorder=2)
ax.scatter(ds.stops_xy[:, 0], ds.stops_xy[:, 1], s=5, c="#dd8452", label=f"pick stops ({len(ds.stops_xy)})", zorder=3)
given = [(x, y) for x, y in sp.values()]
ax.scatter(*zip(*given), s=30, facecolors="none", edgecolors="k", label=f"support points in file ({len(given)})", zorder=4)
missing = [(686.0, a) for a in aisles if (686.0, a) not in given]
ax.scatter(*zip(*missing), s=30, marker="x", c="crimson", label=f"RC points missing from file, assumed ({len(missing)})", zorder=4)
ax.scatter(*wh.xy[wh.depot], s=180, marker="*", c="red", label="depot (assumed CC-01)", zorder=5)
for lab, (x, y) in sp.items():
    if lab.endswith(("-01", "-09", "-17")):
        ax.annotate(lab, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
ax.set_title("Navigation graph used by the simulator\n3 cross aisles (LC, CC, RC) x 17 picking aisles; units = layout units")
ax.set_xlabel("x (LU)"); ax.set_ylabel("y (LU)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=8)
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig(C.FIGS / "navigation_graph.png", dpi=140)
print("saved", C.FIGS / "navigation_graph.png")
