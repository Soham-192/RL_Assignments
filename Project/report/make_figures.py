"""Figures for the end-semester report, drawn at the size they are printed (6.0 in text
width) so that every label stays readable. Data come from ../results; nothing is retrained.

Run with the project venv:  ..\\.venv\\Scripts\\python make_figures.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from whrl import config as C

OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
RES = ROOT / "results"
W = 6.0                     # text width in inches
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "legend.fontsize": 8.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "font.family": "DejaVu Sans",
                     "savefig.dpi": 220, "axes.spines.top": False, "axes.spines.right": False})
LAY = ["Random", "Class", "Dedicated", "Hybrid"]
RC = {"S-shape": "#d95f02", "Largest-gap": "#e6ab02", "Nearest-neighbour": "#7f7f7f",
      "Soft-Q": "#1b9e77", "Soft-Q (greedy)": "#1b9e77", "OR-Tools": "#7570b3"}
ONLY = set(sys.argv[1:])


def want(name):
    return not ONLY or name in ONLY


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("saved", name)


# ====================================================================== diagrams
def box(ax, x, y, w, h, text, fc="#eef3fb", ec="#33558b", fs=8.5, bold=False, lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                                fc=fc, ec=ec, lw=lw, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q, text=None, fs=7.5, rad=0.0, color="#333", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1.0, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, text, fontsize=fs, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.6))


def canvas(h):
    fig, ax = plt.subplots(figsize=(W, h))
    ax.set_xlim(-0.015, 1.015); ax.set_ylim(-0.02, 1.02); ax.axis("off")
    return fig, ax


# architecture and network diagrams live in make_diagrams.py
import make_diagrams as _D
for _k in ("arch", "softq", "slotnet", "batchnet"):
    if want(_k):
        _D.DIAGRAMS[_k]()

# ====================================================================== training curves
if want("train"):
    rt = json.load(open(RES / "routing_training.json"))
    h = np.array(rt["history"])
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.7))
    ax.plot(h[:, 0], h[:, 1], "-o", ms=3, color=RC["Soft-Q"], label="Soft-Q greedy (July validation)")
    ax.axhline(rt["val_sshape"], ls=":", c=RC["S-shape"], label=f"S-shape ({rt['val_sshape']:.0f} LU)")
    ax.axhline(rt["val_nn"], ls="--", c="gray", label=f"nearest-neighbour ({rt['val_nn']:.0f} LU)")
    ax.set_xlabel("training iteration (32 episodes each)"); ax.set_ylabel("mean route length (LU)")
    ax.legend(loc="center right"); save(fig, "fig_routing_training.png")

    sr = json.load(open(RES / "slotting_results.json"))
    v2 = json.load(open(RES / "slotting_v2_training.json"))
    k = 40
    def ma(x):
        return np.convolve(x, np.ones(k) / k, mode="valid")
    h1 = np.array(sr["ppo_history"])[:, 1]
    h2 = np.array(v2["v2"]["history"])[:, 1]
    h3 = np.array(v2["v3"]["history"])[:, 1]
    fig, ax = plt.subplots(figsize=(W, 2.8))
    ax.plot(np.arange(len(h1)), h1, color="#4c72b0", alpha=.15, lw=.6)
    ax.plot(np.arange(k - 1, len(h1)), ma(h1), color="#4c72b0", label="v1: single swap, NN-router reward")
    o = len(h1)
    ax.plot(o + np.arange(len(h2)), h2, color="#c44e52", alpha=.15, lw=.6)
    ax.plot(o + np.arange(k - 1, len(h2)), ma(h2), color="#c44e52", label="v2: + multi-swap, longer training")
    o2 = o + len(h2)
    ax.plot(o2 + np.arange(len(h3)), h3, color="#2f7d55", alpha=.25, lw=.6)
    ax.plot(o2 + np.arange(k - 1, len(h3)), ma(h3), color="#2f7d55", label="v3: + soft-Q-router reward")
    ax.axhline(0, c="k", lw=.6)
    ax.set_xlabel("PPO episode (v2 continues v1, v3 continues v2)"); ax.set_ylabel("route cut in episode (%)")
    ax.legend(loc="lower right", fontsize=7.5); save(fig, "fig_slotting_training.png")

    bt = json.load(open(RES / "batching_training.json"))
    hb = [(e, (s - c) / s * 100) for e, c, s in bt["history"] if s]
    hb = np.array(hb)
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.6))
    ax.plot(hb[:, 0], hb[:, 1], ".", ms=3, color="#2b6cb0", alpha=.35)
    kk = 10
    ax.plot(hb[kk - 1:, 0], np.convolve(hb[:, 1], np.ones(kk) / kk, "valid"), color="#2b6cb0",
            label="moving average (10 checks)")
    ax.axhline(0, c="k", lw=.6)
    ax.set_xlabel("training episode (48-order window)"); ax.set_ylabel("walking saved vs\nseed heuristic (%)")
    ax.legend(loc="lower right"); save(fig, "fig_batching_training.png")

# ====================================================================== results charts
if want("layout"):
    t = pd.read_csv(RES / "eval_layout_router.csv")
    lays = LAY + [f"{n} + RL-best-of-9" for n in LAY] + [f"{n} + SA-1000" for n in LAY]
    routers = ["S-shape", "Largest-gap", "Nearest-neighbour", "Soft-Q (greedy)"]
    piv = t.pivot(index="layout", columns="router", values="mean").loc[lays, routers]
    fig, ax = plt.subplots(figsize=(W, 3.6))
    x = np.arange(len(lays)); bw = .2
    for i, r in enumerate(routers):
        ax.bar(x + (i - 1.5) * bw, piv[r], bw, color=RC[r], label=r)
    ax.set_xticks(x, [l.split(" + ")[0] for l in lays], fontsize=7.5, rotation=35, ha="right", rotation_mode="anchor")
    for b in (3.5, 7.5):
        ax.axvline(b, c="#999", lw=.7, ls="--")
    for cx, t_ in ((1.5, "provided"), (5.5, "+ PPO slotting"), (9.5, "+ SA-1000 slotting")):
        ax.text(cx, 4080, t_, ha="center", fontsize=8, weight="bold", color="#444")
    ax.set_ylabel("mean route length per wave (LU)"); ax.set_ylim(0, 4250)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    save(fig, "fig_layout_router.png")

    # savings decomposition (Table 7.x)
    rows = []
    for n in LAY:
        g = lambda lay, r: float(t[(t.layout == lay) & (t.router == r)]["mean"].iloc[0])
        base = g(n, "S-shape")
        rows.append([n, base, g(n, "Soft-Q (greedy)"), g(f"{n} + SA-1000", "S-shape"), g(f"{n} + SA-1000", "Soft-Q (greedy)")])
    d = pd.DataFrame(rows, columns=["layout", "base", "route", "slot", "both"])
    fig, ax = plt.subplots(figsize=(W, 2.9))
    x = np.arange(4); bw = .2
    lab = ["provided layout + S-shape", "routing only (Soft-Q)", "slotting only (SA-1000 + S-shape)", "both"]
    cols = ["#bbbbbb", RC["Soft-Q"], "#4c72b0", "#7b4a99"]
    for i, c in enumerate(["base", "route", "slot", "both"]):
        bars = ax.bar(x + (i - 1.5) * bw, d[c], bw, color=cols[i], label=lab[i])
        if c != "base":
            for xi, v, b0 in zip(x, d[c], d["base"]):
                ax.text(xi + (i - 1.5) * bw, v + 30, f"{(b0 - v) / b0 * 100:.1f}", ha="center", fontsize=6.5)
    ref = d.base[0]
    ax.axhline(ref, c="#d95f02", ls=":", lw=1)
    ax.text(3.62, ref + 40, "reference: Random + S-shape", fontsize=7, color="#d95f02", ha="right")
    ax.set_xticks(x, LAY); ax.set_ylabel("mean route length (LU)"); ax.set_ylim(0, 3900)
    ax.legend(ncol=2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    save(fig, "fig_decomposition.png")

if want("budget"):
    sr = json.load(open(RES / "slotting_results.json"))["results"]
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.6), sharey=False)
    for ax, n in zip(axs, LAY):
        r = sr[n]; b = r["base"]
        p = lambda c: (b - c) / b * 100
        ax.plot([10, 100, 1000], [p(r["SA-10"]), p(r["SA-100"]), p(r["SA-1000"])], "o-", color="#4c72b0", label="SA")
        ax.scatter([9], [p(r["RL-best-of-9"])], color="#c44e52", s=40, zorder=3, label="PPO best-of-9")
        ax.scatter([1], [p(r["RL-greedy"])], color="#c44e52", marker="x", s=40, zorder=3, label="PPO greedy (0 eval.)")
        ax.scatter([100], [p(r["RL-proposal-HC-100"])], color="#2f7d55", marker="s", s=34, zorder=3,
                   label="PPO-proposal search")
        ax.scatter([100], [p(r["Uniform-HC-100"])], color="#999", marker="^", s=34, zorder=3, label="uniform search")
        ax.set_xscale("log"); ax.set_xticks([1, 10, 100, 1000], ["0", "10", "100", "1k"])
        ax.set_title(n + (" (unseen)" if n == "Hybrid" else ""), fontsize=9)
        ax.axhline(0, c="k", lw=.5)
    axs[0].set_ylabel("route cut on RBM waves (%)")
    for ax in axs:
        ax.set_xlabel("evaluations", fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=7, frameon=False)
    plt.tight_layout(); save(fig, "fig_slotting_budget.png")

if want("k"):
    k = json.load(open(RES / "routing_k_study.json"))
    df = pd.DataFrame(k["rows"])
    df["config"] = df.net + " @ K=" + df.K.astype(str)
    g = df.groupby("config", sort=False)[["greedy gap%", "best-of-16 gap%"]].mean()
    labels = [c.replace("fine-tuned", "fine-tuned").replace("K=3 net", "K=3 net").replace("None", "all") for c in g.index]
    fig, ax = plt.subplots(figsize=(W * 0.85, 2.7))
    x = np.arange(len(g))
    ax.plot(x, g["greedy gap%"], "o-", color=RC["Soft-Q"], label="greedy")
    ax.plot(x, g["best-of-16 gap%"], "s--", color="#4c72b0", label="best of 16 samples")
    short = [("K=6 net (FT)" if "fine" in c else "K=3 net") + "\n@ K=" + c.split("K=")[-1] for c in labels]
    ax.set_xticks(x, short, fontsize=7.5)
    ax.set_ylabel("mean gap to exact optimum (%)"); ax.legend()
    save(fig, "fig_routing_k.png")

if want("batch"):
    b = json.load(open(RES / "batching_summary.json"))["summary"]
    meths = [("FCFS", "#bbbbbb"), ("Seed", "#888888"), ("RL greedy", "#2b6cb0")]
    fig, ax = plt.subplots(figsize=(W * 0.85, 2.7))
    x = np.arange(4)
    for i, (m, c) in enumerate(meths):
        v = [b[n][m]["vs_historical_%"] for n in LAY]
        ax.bar(x + (i - 1) * .27, v, .27, color=c, label={"Seed": "seed heuristic", "RL greedy": "PPO batching (greedy)"}.get(m, m))
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 1) * .27, vi + (0.3 if vi >= 0 else -0.9), f"{vi:.1f}", ha="center", fontsize=6.8)
    ax.axhline(0, c="k", lw=.7)
    ax.set_xticks(x, LAY); ax.set_ylabel("walking saved vs\nhistorical waves (%)"); ax.set_ylim(-13.5, 10.5)
    ax.legend(fontsize=7.5, loc="lower right"); save(fig, "fig_batching.png")

if want("casestats"):
    df = pd.read_csv(RES / "route_case_study.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.8))
    bins = np.arange(0, 75, 5)
    for m in ["S-shape", "Soft-Q"]:
        g = df[f"gap_{m}"]
        axs[0].hist(g, bins=bins, alpha=.55, color=RC[m], label=f"{m}: mean {g.mean():.1f}%")
    axs[0].set_xlabel("extra length vs best known route (%)"); axs[0].set_ylabel("number of waves")
    axs[0].legend(fontsize=7.5); axs[0].set_title("(a) gap distribution, 145 waves", fontsize=9)
    lim = [1000, df[["L_S-shape", "L_Soft-Q"]].max().max() * 1.03]
    sc = axs[1].scatter(df["L_S-shape"], df["L_Soft-Q"], c=df.groups, cmap="viridis", s=10)
    axs[1].plot(lim, lim, "k--", lw=.8)
    nb, nw = (df["L_Soft-Q"] < df["L_S-shape"] - .5).sum(), (df["L_Soft-Q"] > df["L_S-shape"] + .5).sum()
    axs[1].text(.03, .97, f"Soft-Q shorter: {nb}\nSoft-Q longer: {nw}\nequal: {len(df) - nb - nw}",
                transform=axs[1].transAxes, va="top", fontsize=7.5)
    axs[1].set_xlim(lim); axs[1].set_ylim(lim)
    axs[1].set_xlabel("S-shape route (LU)"); axs[1].set_ylabel("Soft-Q route (LU)")
    axs[1].set_title("(b) per wave", fontsize=9)
    cb = plt.colorbar(sc, ax=axs[1]); cb.set_label("item groups", fontsize=8)
    plt.tight_layout(); save(fig, "fig_route_gap_dist.png")

    df["size_bin"] = pd.cut(df.groups, [0, 5, 10, 15, 20, 1000], labels=["≤5", "6–10", "11–15", "16–20", ">20"])
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6))
    g = df.groupby("size_bin", observed=True)
    xs = np.arange(len(g))
    for j, m in enumerate(["S-shape", "Soft-Q"]):
        axs[0].bar(xs + (j - .5) * .38, g[f"gap_{m}"].mean(), .38, color=RC[m], label=m)
    axs[0].set_xticks(xs, [f"{b}\n(n={len(v)})" for b, v in g], fontsize=7.5)
    axs[0].set_xlabel("item groups in wave"); axs[0].set_ylabel("mean gap to best (%)")
    axs[0].legend(fontsize=7.5); axs[0].set_title("(a) gap by wave size", fontsize=9)
    for j, m in enumerate(["S-shape", "Soft-Q", "OR-Tools"]):
        axs[1].bar(np.arange(2) + (j - 1) * .27, [df[f"stops_{m}"].mean(), df[f"aisles_{m}"].mean()], .27,
                   color=RC[m], label=m)
    axs[1].set_xticks([0, 1], ["pick stops visited", "aisles entered"])
    axs[1].set_ylabel("mean per wave"); axs[1].legend(fontsize=7.5); axs[1].set_title("(b) stops and aisles", fontsize=9)
    plt.tight_layout(); save(fig, "fig_route_choice.png")

# ====================================================================== figures that need the dataset
if want("demand") or want("graph") or want("routes"):
    import torch
    from whrl.data import build_dataset, load_support_points
    from whrl.sim import Warehouse
    ds = build_dataset()
    wh = Warehouse(ds.stops_xy)
    sl = pd.read_csv(C.DATA / "Storage_Location.csv")
    aisles = sorted(set(ds.stops_xy[:, 1]))

if want("demand"):
    from whrl.rbm import RBM, ref_matrix, sample_ref_sets
    tr = ds.waves.waveNumber[ds.waves.split == "train"].values
    te = ds.waves.waveNumber[ds.waves.split == "test"].values
    Vtr, Vte = ref_matrix(ds, tr, ds.refs), ref_matrix(ds, te, ds.refs)
    rbm = RBM(len(ds.refs), 64); rbm.load_state_dict(torch.load(C.CACHE / "rbm.pt")); rbm.eval()
    S = sample_ref_sets(rbm, 20000)
    rng = np.random.default_rng(0)
    indep = rng.random((20000, len(ds.refs))) < Vtr.mean(0)
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.9))
    bins = np.arange(0, 22)
    axs[0, 0].hist(Vte.sum(1), bins, alpha=.6, density=True, label="real (Aug–Oct)", color="#4c72b0")
    axs[0, 0].hist(S.sum(1), bins, alpha=.6, density=True, label="RBM samples", color="#dd8452")
    axs[0, 0].set_xlabel("distinct references per wave"); axs[0, 0].set_ylabel("share of waves"); axs[0, 0].legend()
    axs[0, 0].set_title("(a) wave size", fontsize=9)
    axs[0, 1].scatter(Vte.mean(0), S.mean(0), s=7, color="#dd8452"); axs[0, 1].plot([0, .42], [0, .42], "k--", lw=.8)
    axs[0, 1].set_xlabel("real frequency"); axs[0, 1].set_ylabel("RBM frequency"); axs[0, 1].set_title("(b) product frequency", fontsize=9)
    iu = np.triu_indices(len(ds.refs), 1)
    Cr = (Vte.T @ Vte) / len(Vte)
    Cs = (S.T.astype(float) @ S.astype(float)) / len(S)
    Ci = (indep.T.astype(float) @ indep.astype(float)) / len(indep)
    axs[1, 0].scatter(Cr[iu], Ci[iu], s=2, alpha=.35, label="independent products", color="#999")
    axs[1, 0].scatter(Cr[iu], Cs[iu], s=2, alpha=.45, label="RBM", color="#dd8452")
    axs[1, 0].plot([0, .15], [0, .15], "k--", lw=.8)
    axs[1, 0].set_xlabel("real pair co-occurrence"); axs[1, 0].set_ylabel("model"); axs[1, 0].legend(markerscale=4, fontsize=7.5)
    axs[1, 0].set_title("(c) pair co-occurrence", fontsize=9)
    m = json.load(open(RES / "demand_model_validation.json"))
    keys = [("wave_refs_KS", "wave-size KS\n(lower better)"), ("cooc_pearson", "co-occurrence\nPearson"),
            ("cov_pearson", "covariance\nPearson")]
    src = [("rbm_vs_test", "RBM", "#dd8452"), ("independent_vs_test", "independent", "#999"),
           ("train_vs_test", "real Jan–Jul", "#4c72b0")]
    x = np.arange(3)
    for i, (s, lab, c) in enumerate(src):
        v = [m[s][k] for k, _ in keys]
        axs[1, 1].bar(x + (i - 1) * .27, v, .27, color=c, label=lab)
        for xi, vi in zip(x, v):
            axs[1, 1].text(xi + (i - 1) * .27, max(vi, 0) + .02, f"{vi:.2f}", ha="center", fontsize=6.3)
    axs[1, 1].set_xticks(x, [l for _, l in keys], fontsize=7.3); axs[1, 1].set_ylim(-0.05, 1.42)
    axs[1, 1].axhline(0, c="k", lw=.5); axs[1, 1].legend(fontsize=6.8, loc="upper center", ncol=3,
                                                         handlelength=1.0, columnspacing=0.8, frameon=False)
    axs[1, 1].set_title("(d) agreement with Aug–Oct waves", fontsize=9)
    plt.tight_layout(); save(fig, "fig_demand_validation.png")

if want("graph"):
    sp = load_support_points()
    fig, ax = plt.subplots(figsize=(4.6, 6.9))
    for a in aisles:
        ax.plot([C.CROSS_AISLES_X[0], C.CROSS_AISLES_X[2]], [a, a], color="#4c72b0", lw=.9, zorder=1)
    for c in C.CROSS_AISLES_X:
        ax.plot([c, c], [min(aisles), max(aisles)], color="#4c72b0", lw=1.8, zorder=1)
    ax.scatter(sl.x, sl.y, s=3, marker="s", c="#bbb", label="storage locations (2,292)", zorder=2)
    ax.scatter(ds.stops_xy[:, 0], ds.stops_xy[:, 1], s=4, c="#dd8452", label=f"pick stops ({len(ds.stops_xy)})", zorder=3)
    given = [(x, y) for x, y in sp.values()]
    ax.scatter(*zip(*given), s=22, facecolors="none", edgecolors="k", label=f"navigation points in file ({len(given)})", zorder=4)
    missing = [(686.0, a) for a in aisles if (686.0, a) not in given]
    ax.scatter(*zip(*missing), s=22, marker="x", c="crimson", label=f"RC points added ({len(missing)})", zorder=4)
    ax.scatter(*wh.xy[wh.depot], s=130, marker="*", c="red", label="depot (assumed CC-01)", zorder=5)
    for lab, (x, y) in sp.items():
        if lab.endswith(("-01", "-17")):
            ax.annotate(lab, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("x (LU)"); ax.set_ylabel("y (LU)"); ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=7, frameon=False)
    save(fig, "fig_navigation_graph.png")

if want("routes"):
    from whrl.routers import make_instance, ortools_route, s_shape
    from whrl.softq import QNet, route_greedy
    ist = ds.layout_item_stops(ds.layouts["Hybrid"])
    net = QNet(); net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt")); net.eval()

    def walk(seq):
        pts = [wh.xy[wh.depot]]
        for s in list(seq) + [wh.depot]:
            p, q = pts[-1], wh.xy[s]
            if p[1] != q[1]:
                c = min(C.CROSS_AISLES_X, key=lambda c: abs(p[0] - c) + abs(q[0] - c))
                pts += [np.array([c, p[1]]), np.array([c, q[1]])]
            pts.append(q)
        return np.array(pts)

    def panels(w, fname, ort_s):
        inst = make_instance(ist, ds.filtered_wave(w))
        r = {"S-shape": s_shape(inst, wh), "Soft-Q": list(route_greedy(net, [inst], wh)[0][1]),
             "OR-Tools": ortools_route(inst, wh, ort_s)}
        L = {m: wh.route_length(s) for m, s in r.items()}
        ref = min(L.values())
        used = np.concatenate([walk(s) for s in r.values()] + [wh.xy[inst.U]])
        x0, y0 = used.min(0) - 30
        x1, y1 = used.max(0) + 30
        aspect = (y1 - y0) / (x1 - x0)
        pw = (W - 0.5) / 3
        fig, axs = plt.subplots(1, 3, figsize=(W, 4.1), sharey=True)
        for ax, (m, seq) in zip(axs, r.items()):
            for a in aisles:
                ax.plot([C.CROSS_AISLES_X[0], C.CROSS_AISLES_X[2]], [a, a], color="#e6e6e6", lw=.6, zorder=0)
            for c in C.CROSS_AISLES_X:
                ax.plot([c, c], [min(aisles), max(aisles)], color="#e6e6e6", lw=.6, zorder=0)
            ax.scatter(sl.x, sl.y, s=.6, c="#d0d0d0", marker="s", zorder=0)
            ax.scatter(*wh.xy[inst.U].T, s=7, c="#9a9a9a", alpha=.5, zorder=2, label="unused candidate stop")
            P = walk(seq)
            ax.plot(P[:, 0], P[:, 1], color=RC[m], lw=1.6, zorder=3)
            chosen = list(dict.fromkeys(seq))
            ax.scatter(*wh.xy[chosen].T, s=26, c=RC[m], edgecolor="k", lw=.5, zorder=4, label="chosen pick stop")
            for i, s in enumerate(chosen, 1):
                ax.annotate(str(i), wh.xy[s], xytext=(2, 3), textcoords="offset points", fontsize=6.5, weight="bold", zorder=5)
            ax.scatter(*wh.xy[wh.depot], s=90, marker="*", c="red", zorder=5, label="depot")
            gap = (L[m] - ref) / ref * 100
            ax.set_title(f"{m}: {L[m]:.0f} LU\n{'shortest' if gap < .05 else f'+{gap:.1f}%'}, {len(chosen)} stops, "
                         f"{len({wh.xy[x][1] for x in seq})} aisles", color=RC[m], fontsize=8.3)
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
            ax.tick_params(labelsize=7)
        axs[0].set_ylabel("y (LU)")
        h, lab = axs[0].get_legend_handles_labels()
        plt.tight_layout(w_pad=0.6)
        top = min(a.get_position().y0 for a in axs)
        fig.legend(h, lab, loc="upper center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, top - 0.035))
        save(fig, fname)
        print(w, inst.n, len(inst.U), {m: round(v) for m, v in L.items()})

    panels(40588, "fig_route_example.png", 3.0)      # the overlapping example of the earlier report, one panel per router
    panels(42970, "fig_route_tie.png", 1.0)
    panels(42425, "fig_route_softq_win.png", 1.0)
