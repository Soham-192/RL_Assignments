"""Architecture and network diagrams for the report and the presentation.

Drawn in inch coordinates at the printed width (6.0 in) so every label stays readable.
Writes figures/fig_architecture.png, fig_softq_net.png, fig_slot_net.png, fig_batch_net.png.

    python make_diagrams.py            # all four
    python make_diagrams.py arch softq # a subset
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
W = 6.0
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 300, "mathtext.fontset": "dejavusans"})

# role palette: (header / border colour, body fill)
ROLE = {
    "data": ("#4A5563", "#F2F4F7"),
    "env": ("#1E6B66", "#E4F2F0"),
    "agent": ("#1F3A5F", "#E9EFF7"),
    "ebm": ("#5B3F8C", "#F0EBF7"),
    "eval": ("#8A5A00", "#FBF4E4"),
    "loss": ("#8A2E3B", "#F8E9EC"),
}
INK = "#1D2430"
MUTED = "#5F6B7A"
LINE = "#3B4452"


def canvas(h):
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", name)


def block(ax, x, y, w, h, title, body=None, role="agent", fs=7.6, bfs=None, hh=0.24, align="center"):
    """Card with a coloured title band and an optional body. (x, y) is the lower-left corner."""
    ec, fc = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec=ec, lw=0.9, zorder=2))
    if body is None:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, color=INK,
                weight="bold", zorder=3, linespacing=1.25)
        return
    # title band: square bottom, rounded top
    ax.add_patch(FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=ec, ec=ec, lw=0.9, zorder=3))
    ax.add_patch(Rectangle((x, y + h - hh), w, hh / 2, fc=ec, ec="none", zorder=3))
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", fontsize=fs, color="white",
            weight="bold", zorder=4)
    bx = x + w / 2 if align == "center" else x + 0.08
    ax.text(bx, y + (h - hh) / 2, body, ha=align, va="center", fontsize=bfs or fs - 0.6, color=INK,
            zorder=4, linespacing=1.3)


def chip(ax, x, y, w, h, text, role="env", fs=6.8):
    ec, fc = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                fc="white", ec=ec, lw=0.7, zorder=4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, zorder=5,
            linespacing=1.25)


def group(ax, x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07",
                                fc="none", ec="#9AA3AF", lw=0.8, ls=(0, (4, 3)), zorder=1))
    ax.text(x + 0.12, y + h, f" {label} ", ha="left", va="center", fontsize=6.6, color=MUTED,
            weight="bold", zorder=2, bbox=dict(fc="white", ec="none", pad=0.5))


def conn(ax, pts, label=None, lpos=None, color=LINE, ls="-", lw=0.9, head=True, lfs=6.4, lha="center"):
    """Orthogonal connector through the given points; arrowhead on the last segment."""
    for p, q in zip(pts[:-2], pts[1:-1]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, ls=ls, zorder=1.5, solid_capstyle="butt")
    p, q = pts[-2], pts[-1]
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>" if head else "-", mutation_scale=8, lw=lw,
                                 color=color, linestyle=ls, shrinkA=0, shrinkB=0, zorder=1.5))
    if label:
        lx, ly = lpos
        ax.text(lx, ly, label, fontsize=lfs, color=color if color != LINE else MUTED, ha=lha, va="center",
                style="italic", zorder=6, bbox=dict(fc="white", ec="none", pad=0.6))


def shape(ax, x, y, text):
    ax.text(x, y, text, ha="center", va="top", fontsize=6.2, color=MUTED, style="italic")


# ================================================================== system architecture
def arch():
    H = 6.3
    fig, ax = canvas(H)
    # --- data layer
    group(ax, 0.05, 5.0, 5.9, 1.2, "DATA LAYER")
    block(ax, 0.2, 5.15, 1.65, 0.85, "Raw dataset", "de Assis et al. (2025)\nwaves · orders · locations\naisle points · 4 layouts", "data")
    block(ax, 2.17, 5.15, 1.65, 0.85, "1  Data preparation", "join files · item = ref + size\ncommon item set (2,907)\nre-map waves per layout", "data")
    block(ax, 4.14, 5.15, 1.65, 0.85, "Temporal split", "train  Jan–Jul 2023\nvalidate  Jul (router)\ntest  Aug–Oct 2023", "data")
    conn(ax, [(1.85, 5.57), (2.17, 5.57)])
    conn(ax, [(3.82, 5.57), (4.14, 5.57)])

    # --- environment
    group(ax, 0.05, 3.75, 5.9, 1.05, "SIMULATION ENVIRONMENT")
    ec, fc = ROLE["env"]
    ax.add_patch(FancyBboxPatch((0.2, 3.88), 5.6, 0.78, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec=ec, lw=0.9, zorder=2))
    ax.text(0.32, 4.27, "2  Warehouse\n    simulator", ha="left", va="center", fontsize=7.6, weight="bold", color=ec, zorder=3)
    chip(ax, 1.45, 3.98, 1.35, 0.58, "Aisle graph\n3 cross × 17 picking aisles\n466 pick stops")
    chip(ax, 2.9, 3.98, 1.35, 0.58, "Route length\nL(w, σ, h) for any wave,\nlayout and router")
    chip(ax, 4.35, 3.98, 1.35, 0.58, "Baseline routers\nS-shape · largest-gap · NN\nexact DP · OR-Tools")
    conn(ax, [(3.0, 5.15), (3.0, 4.66)], "train / test waves", (3.1, 4.93), lha="left")

    # --- learning components
    group(ax, 0.05, 1.55, 5.9, 1.95, "LEARNING COMPONENTS")
    xs = [0.2, 1.55, 3.25, 4.65]; bw, by, bh = 1.15, 1.8, 0.98
    block(ax, xs[0], by, bw, bh, "3  Routing agent", "soft Q-learning\nπ(a|s) ∝ exp(Q/α)\nattention over stops", "agent")
    block(ax, xs[1], by, bw, bh, "4  Demand model", "RBM (energy-based)\n190 visible · 64 hidden\nGibbs sampling", "ebm")
    block(ax, xs[2], by, bw, bh, "5  Slotting agent", "PPO over swap moves\nreward on RBM waves\nSA baseline", "agent")
    block(ax, xs[3], by, bw, bh, "6  Batching agent", "PPO: add order or\nclose the cart\nFCFS · seed baselines", "agent")
    # simulator -> agents (bus), route length as reward
    bus_y = 3.2
    conn(ax, [(3.0, 3.88), (3.0, bus_y)], head=False)
    ax.plot([xs[0] + bw / 2, xs[3] + bw / 2], [bus_y, bus_y], color=LINE, lw=0.9, zorder=1.5)
    for x in (xs[0], xs[2], xs[3]):
        conn(ax, [(x + bw / 2, bus_y), (x + bw / 2, by + bh)])
    ax.text(5.8, bus_y + 0.11, "route length → reward", ha="right", va="bottom", fontsize=6.4, color=MUTED, style="italic")
    # data -> RBM (training waves) shown as label on the RBM drop
    conn(ax, [(xs[1] + bw / 2, bus_y), (xs[1] + bw / 2, by + bh)])
    # RBM -> slotting
    conn(ax, [(xs[1] + bw, by + 0.42), (xs[2], by + 0.42)], color=ROLE["ebm"][0])
    ax.text((xs[1] + bw + xs[2]) / 2, by + 0.68, "synthetic\nwaves", ha="center", va="center", fontsize=6.2,
            color=ROLE["ebm"][0], style="italic", zorder=6)
    # router -> slotting v3 reward (dashed, below)
    conn(ax, [(xs[0] + bw / 2, by), (xs[0] + bw / 2, 1.62), (xs[2] + bw / 2, 1.62), (xs[2] + bw / 2, by)],
         ls=(0, (3, 2)), color=ROLE["agent"][0])
    ax.text(xs[1] + bw / 2, 1.62, " trained router scores layouts (v3) ", ha="center", va="center", fontsize=6.2,
            color=ROLE["agent"][0], style="italic", zorder=6, bbox=dict(fc="white", ec="none", pad=0.3))

    # --- evaluation
    group(ax, 0.05, 0.05, 5.9, 1.2, "EVALUATION  (held-out Aug–Oct 2023)")
    ec, fc = ROLE["eval"]
    ax.add_patch(FancyBboxPatch((0.2, 0.18), 5.6, 0.85, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec=ec, lw=0.9, zorder=2))
    labels = ["2,438 unseen\ntest waves", "every layout ×\nevery router", "gap to the\nexact optimum",
              "saving vs\nRandom + S-shape", "routing / slotting\nsplit · batching"]
    cw = 1.04
    for i, t in enumerate(labels):
        chip(ax, 0.3 + i * (cw + 0.07), 0.3, cw, 0.6, t, role="eval", fs=6.6)
    conn(ax, [(3.0, 1.55), (3.0, 1.03)], "learned policies and layouts", (3.1, 1.4), lha="left")
    save(fig, "fig_architecture.png")


# ================================================================== shared network-diagram parts
def layer(ax, x, y, w, h, title, sub, role="agent", fs=7.0):
    block(ax, x, y, w, h, title + ("\n" if sub else "") + (sub or ""), None, role, fs=fs)


def layer2(ax, x, y, w, h, title, sub, role="agent"):
    ec, fc = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec=ec, lw=0.9, zorder=2))
    ax.text(x + w / 2, y + h / 2 + (0.09 if sub else 0), title, ha="center", va="center", fontsize=7.0,
            weight="bold", color=INK, zorder=3, linespacing=1.2)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.13, sub, ha="center", va="center", fontsize=6.3, color=MUTED, zorder=3)


# ================================================================== soft-Q routing network
QBAR = r"$\bar{Q}$"


def softq():
    H = 3.3
    fig, ax = canvas(H)
    group(ax, 0.05, 1.55, 5.9, 1.6, r"ONLINE Q-NETWORK  $Q_\phi$")
    y, h = 2.12, 0.72
    xs = [0.2, 1.35, 2.5, 3.65, 4.8]; w = 1.0
    layer2(ax, xs[0], y, w, h, "Candidate\nfeatures", "K × 13")
    layer2(ax, xs[1], y, w, h, "Linear + ReLU", "13 → 64")
    layer2(ax, xs[2], y, w, h, "Transformer\nencoder × 2", "d = 64, 4 heads")
    layer2(ax, xs[3], y, w, h, "Concat\n[hᵢ ; mean h]", "K × 128")
    layer2(ax, xs[4], y, w, h, "MLP head", "Q(s, aᵢ) : K × 1")
    for a, b in zip(xs[:-1], xs[1:]):
        conn(ax, [(a + w, y + h / 2), (b, y + h / 2)])
    ax.text(1.0, 1.82, "K ≈ 21 candidate stops (3 nearest copies per remaining item); "
            "attention lets each candidate see all others", fontsize=6.2, color=MUTED, style="italic", va="center")

    by, bh = 0.1, 1.05
    block(ax, 0.2, by, 1.45, bh, "Simulator (env)", "state: current stop,\nitems left, candidates\nreward: −d / 1000", "env", bfs=6.4)
    block(ax, 1.9, by, 1.2, bh, "Policy", "π(a|s) ∝ exp(Q/α)\nα: 0.05 → 0.003\ngreedy or best-of-16", "agent", bfs=6.4)
    block(ax, 3.35, by, 1.0, bh, "Target net " + QBAR, "Polyak copy\nof " + r"$Q_\phi$" + ", τ = 0.01", "data", bfs=6.4)
    block(ax, 4.6, by, 1.2, bh, "Soft Bellman loss",
          r"$y = r + \mathbb{E}_\pi[\bar{Q}(s',\cdot)]$" + "\n" + r"$+\ \alpha\,H(\pi(\cdot|s'))$" + "\nHuber(Q, y)", "loss", bfs=6.2)
    conn(ax, [(0.7, by + bh), (0.7, y)], "state", (0.7, 1.4))
    conn(ax, [(5.05, y), (5.05, 1.38), (2.5, 1.38), (2.5, by + bh)], "Q-values", (3.75, 1.38))
    conn(ax, [(5.55, y), (5.55, by + bh)], "Q", (5.55, 1.38))
    conn(ax, [(1.9, 0.55), (1.65, 0.55)])
    conn(ax, [(4.35, 0.55), (4.6, 0.55)])
    save(fig, "fig_softq_net.png")


# ================================================================== slotting network
def slotnet():
    H = 3.75
    fig, ax = canvas(H)
    group(ax, 0.05, 1.42, 5.9, 2.18, "PPO ACTOR–CRITIC")
    w, h, y = 1.0, 0.62, 2.25
    layer2(ax, 0.2, y, w, h, "Reference\nfeatures", "30 × 8")
    layer2(ax, 1.35, y, w, h, "Linear + ReLU", "8 → 64")
    layer2(ax, 2.5, y, w, h, "Transformer\nencoder × 1", "4 heads → hᵢ")
    layer2(ax, 3.65, y, 1.05, h, "Pair head", "[hᵢ+hⱼ, |hᵢ−hⱼ|, pair]")
    layer2(ax, 4.85, y, 0.95, h, "Swap logits", "435 + no-op")
    layer2(ax, 3.65, 3.05, 1.05, 0.38, "Pair features  435 × 6", None)
    layer2(ax, 2.5, 1.55, 1.0, 0.48, "Value head", "[mean h ; t/T] → V(s)")
    for a, b in [(1.2, 1.35), (2.35, 2.5), (3.5, 3.65), (4.7, 4.85)]:
        conn(ax, [(a, y + h / 2), (b, y + h / 2)])
    conn(ax, [(4.17, 3.05), (4.17, y + h)])
    conn(ax, [(3.0, y), (3.0, 2.03)])

    by, bh = 0.32, 0.92
    block(ax, 0.2, by, 1.75, bh, "Slotting env", "swap slots of top-30 refs\nroute 64 RBM waves\nreward: % route cut", "env", bfs=6.4)
    block(ax, 2.2, by, 1.75, bh, "PPO update", "clip ε = 0.2, entropy 0.01\nadvantages from V(s)\nupdates actor and critic", "loss", bfs=6.4)
    block(ax, 4.2, by, 1.6, bh, "Policy", "v1: softmax, 436 actions\nv2, v3: Plackett–Luce,\n≤ 4 swaps per step", "agent", bfs=6.4)
    conn(ax, [(5.32, y), (5.32, by + bh)])
    conn(ax, [(3.0, 1.55), (3.0, by + bh)], "V(s)", (3.0, 1.38))
    conn(ax, [(1.95, 0.78), (2.2, 0.78)])
    conn(ax, [(5.0, by), (5.0, 0.13), (1.07, 0.13), (1.07, by)], "action: swap(s)", (3.0, 0.13))
    conn(ax, [(0.7, by + bh), (0.7, y)], "state", (0.7, 1.42))
    save(fig, "fig_slot_net.png")


# ================================================================== batching network
def batchnet():
    H = 3.15
    fig, ax = canvas(H)
    group(ax, 0.05, 1.42, 5.9, 1.58, "PPO ACTOR–CRITIC")
    y, h, w = 1.85, 0.8, 1.0
    xs = [0.2, 1.35, 2.5]
    layer2(ax, xs[0], y, w, h, "Order\nfeatures", "N × 10")
    layer2(ax, xs[1], y, w, h, "Linear + ReLU", "10 → 64")
    layer2(ax, xs[2], y, w, h, "Transformer\nencoder × 2", "4 heads")
    layer2(ax, 3.65, y + 0.44, 1.0, 0.36, "Order scores", None)
    layer2(ax, 3.65, y, 1.0, 0.36, "Close-cart score", None)
    for a, b in zip(xs[:2], xs[1:]):
        conn(ax, [(a + w, y + h / 2), (b, y + h / 2)])
    conn(ax, [(3.5, y + 0.62), (3.65, y + 0.62)]); conn(ax, [(3.5, y + 0.18), (3.65, y + 0.18)])
    layer2(ax, 4.8, y, 1.0, h, "Masked softmax", "orders that fit\nin 24 units")
    conn(ax, [(4.65, y + 0.62), (4.8, y + 0.62)]); conn(ax, [(4.65, y + 0.18), (4.8, y + 0.18)])
    ax.text(1.0, 1.6, "per order: units, slack, mean / max distance to the cart's stops, own route, depot distance, items",
            fontsize=6.1, color=MUTED, style="italic", va="center")

    by, bh = 0.32, 0.92
    block(ax, 0.2, by, 1.75, bh, "Batching env", "one day of orders\nopen cart, capacity 24 units\nreward: −route of closed cart", "env", bfs=6.4)
    block(ax, 2.2, by, 1.75, bh, "PPO update", "clip ε = 0.2, entropy 0.01\ncritic: value head\n3,000 episodes", "loss", bfs=6.4)
    block(ax, 4.2, by, 1.6, bh, "Action", "add a feasible order\nor close the cart", "agent", bfs=6.4)
    conn(ax, [(5.3, y), (5.3, by + bh)])
    conn(ax, [(1.95, 0.78), (2.2, 0.78)])
    conn(ax, [(5.0, by), (5.0, 0.13), (1.07, 0.13), (1.07, by)], "next state", (3.0, 0.13))
    conn(ax, [(0.7, by + bh), (0.7, y)], "state", (0.7, 1.45))
    save(fig, "fig_batch_net.png")


DIAGRAMS = {"arch": arch, "softq": softq, "slotnet": slotnet, "batchnet": batchnet}

if __name__ == "__main__":
    for k in (sys.argv[1:] or DIAGRAMS):
        DIAGRAMS[k]()
