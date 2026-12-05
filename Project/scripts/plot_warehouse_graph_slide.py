"""Presentation version of the navigation graph: landscape, deck colours, labelled aisles,
and the worked example from the "How each file is transformed" slide (bay A-14 -> depot).

Output: results/figures/navigation_graph_slide.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from whrl import config as C
from whrl.data import build_dataset, load_support_points
from whrl.sim import Warehouse

CRIMSON = "#A4123F"
BLUE = "#3B5B92"
RACK = "#C8C8C8"
INK = "#222222"
GOLD = "#F2B705"

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

ds = build_dataset()
wh = Warehouse(ds.stops_xy)
sp = load_support_points()
sl = pd.read_csv(C.DATA / "Storage_Location.csv")
sl["originalLocation"] = sl.originalLocation.str.strip()
aisles = sorted(set(ds.stops_xy[:, 1]))
LC, CC, RC = C.CROSS_AISLES_X
dx, dy = C.DEPOTS[C.DEFAULT_DEPOT]

# Landscape: horizontal axis = warehouse y (length), vertical axis = warehouse x (width).
fig = plt.figure(figsize=(8.45, 4.45))
ax = fig.add_axes([0.115, 0.25, 0.64, 0.73])

for a in aisles:                                   # picking aisles
    ax.plot([a, a], [LC, RC], color=BLUE, lw=1.1, zorder=1)
for c in C.CROSS_AISLES_X:                         # cross aisles
    ax.plot([min(aisles), max(aisles)], [c, c], color=BLUE, lw=2.6, zorder=1)

ax.scatter(sl.y, sl.x, s=5, marker="s", c=RACK, lw=0, zorder=0.5)
ax.scatter(ds.stops_xy[:, 1], ds.stops_xy[:, 0], s=7, c=CRIMSON, lw=0, zorder=3)
given = list(sp.values())
ax.scatter([y for x, y in given], [x for x, y in given], s=34, facecolors="white",
           edgecolors=INK, lw=1, zorder=4)
missing = [(RC, a) for a in aisles if (RC, a) not in given]
ax.scatter([a for _, a in missing], [RC] * len(missing), s=34, c="#9AA5B8",
           edgecolors=INK, lw=1, zorder=4)
ax.scatter([dy], [dx], s=260, marker="*", c=GOLD, edgecolors=INK, lw=1, zorder=6)

# aisle numbers along the top, cross-aisle names on the left
for i, a in enumerate(aisles, 1):
    ax.text(a, RC + 38, str(i), ha="center", va="bottom", fontsize=10)
ax.text((aisles[0] + aisles[-1]) / 2, RC + 92, "Picking aisle", ha="center", va="bottom", fontsize=11, weight="bold")
ax.set_yticks([LC, CC, RC], [f"LC  x = {LC:.0f}", f"CC  x = {CC:.0f}", f"RC  x = {RC:.0f}"])
ax.set_xticks([0, 200, 400, 600, 800, 1000, 1200, 1400])
ax.set_xlabel("y (layout units)")

# worked example (zoomed inset): bay A-14 -> pick stop (368, -29) -> depot CC-01, 35 LU
a14 = sl[sl.originalLocation.str.startswith("A-14-")].drop_duplicates(["x", "y"])
ins = fig.add_axes([0.80, 0.33, 0.185, 0.43])
ins.set_facecolor("white")
ins.plot([dy, dy], [310, 425], color=BLUE, lw=2, zorder=1)            # picking aisle 1
ins.plot([-75, 60], [CC, CC], color=BLUE, lw=3, zorder=1)              # cross aisle CC
ins.scatter(a14.y, a14.x, s=70, marker="s", c=RACK, edgecolors=INK, lw=0.6, zorder=2)
for xv in sorted(set(a14.x)):
    ins.annotate("", xy=(dy + 4, xv), xytext=(-4, xv),
                 arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, ls="--"), zorder=2)
ins.scatter([dy] * len(set(a14.x)), sorted(set(a14.x)), s=45, c=CRIMSON, zorder=4)
ins.plot([dy, dy], [368, dx], color=GOLD, lw=5, solid_capstyle="round", zorder=3)
ins.scatter([dy], [dx], s=380, marker="*", c=GOLD, edgecolors=INK, lw=1, zorder=5)
ins.text(-6, 326, "bay A-14", fontsize=10, va="top", ha="left")
ins.text(dy - 7, 386, "35 LU", fontsize=11, weight="bold", color=CRIMSON, ha="right", va="center")
ins.text(dy + 9, dx + 6, "depot", fontsize=10, ha="left", va="bottom")
ins.set_xlim(-72, 28); ins.set_ylim(305, 428)
ins.set_xticks([]); ins.set_yticks([])
for sp_ in ins.spines.values():
    sp_.set_edgecolor(CRIMSON); sp_.set_linewidth(1.2)
ins.set_title("Zoom: bay A-14\n→ stop (368, −29)\n→ depot = 35 LU",
              fontsize=10.5, color=CRIMSON, weight="bold", pad=6, loc="left")
zoom = ax.indicate_inset_zoom(ins, edgecolor=CRIMSON, lw=1.2, alpha=1)
for cp in getattr(zoom, "connectors", None) or zoom[1]:   # keep the box, drop the lines across the grid
    cp.set_visible(False)

ax.set_xlim(min(aisles) - 45, max(aisles) + 45)
ax.set_ylim(LC - 45, RC + 150)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

handles = [
    Line2D([], [], color=BLUE, lw=2.6, label="aisles (3 cross, 17 picking)"),
    Line2D([], [], marker="s", ls="", ms=5, mfc=RACK, mec=RACK, label="storage locations (2,292)"),
    Line2D([], [], marker="o", ls="", ms=5, mfc=CRIMSON, mec=CRIMSON, label="pick stops (466)"),
    Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec=INK, label="support points in file (44)"),
    Line2D([], [], marker="o", ls="", ms=7, mfc="#9AA5B8", mec=INK, label="RC points assumed (7)"),
    Line2D([], [], marker="*", ls="", ms=15, mfc=GOLD, mec=INK, label="depot CC-01 (assumed)"),
]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
           frameon=False, fontsize=10.5, handletextpad=0.4, columnspacing=1.4)
out = C.FIGS / "navigation_graph_slide.png"
fig.savefig(out, dpi=300)
print("saved", out)
