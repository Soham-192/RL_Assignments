"""Interactive demo of the warehouse RL project.

Run from the project root:
    .venv/Scripts/python -m streamlit run app/app.py

Tabs
  Route a pick list   give a wave (or type items) -> route by every router, drawn on the map
  Slotting            pick a layout and a slotting method -> where the top-30 products go
  Order batching      pick a test day -> carts formed by FCFS / seed / RL, and the walking
"""
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

torch.set_num_threads(4)
from whrl import config as C
from whrl.batching import DayInstance, BatchPolicy, fcfs, load_orders, run_policy, seed_batching
from whrl.data import build_dataset
from whrl.routers import Instance, exact_dp, largest_gap, make_instance, nearest_neighbour, s_shape
from whrl.sim import Warehouse
from whrl.slotting import SlotEnv, SlotPolicy, SlotState, rl_improve, simulated_annealing
from whrl.softq import QNet, rollout, route_greedy

st.set_page_config(page_title="Warehouse RL demo", layout="wide")
LAYOUTS = list(C.LAYOUT_FILES)
LU = "LU"


# ------------------------------------------------------------------ cached resources
@st.cache_resource
def load_all():
    ds = build_dataset()
    wh = Warehouse(ds.stops_xy)
    meta = pickle.load(open(C.CACHE / "slot_meta.pkl", "rb"))
    envs = {n: SlotEnv(ds, wh, ds.layouts[n], meta["top"], meta["cooc"], meta["freq"]) for n in LAYOUTS}
    states = {}
    for f in ("slot_states.pkl", "slot_states_v2.pkl"):
        p = C.CACHE / f
        if p.exists():
            for (n, m), (it, ow) in pickle.load(open(p, "rb")).items():
                states.setdefault(n, {})[m] = SlotState(it, ow)
    net = QNet(); net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt")); net.eval()
    pols = {}
    for name, f, M, T in (("v1 (single swap)", "slot_policy.pt", 1, 16),
                          ("v3 (multi-swap, soft-Q reward)", "slot_policy_v3.pt", 4, 8)):
        if (C.CACHE / f).exists():
            p = SlotPolicy(30); p.load_state_dict(torch.load(C.CACHE / f)); p.eval(); pols[name] = (p, M, T)
    dm = pickle.load(open(C.CACHE / "demand.pkl", "rb"))
    pool = [w for w in dm["synth_waves"] if w]
    rng = np.random.default_rng(123)
    sel_waves = [pool[k] for k in rng.choice(len(pool), 96, replace=False)]
    stop_locs = {}
    for loc, s in ds.loc_stop.items():
        stop_locs.setdefault(s, []).append(loc)
    sl = pd.read_csv(C.DATA / "Storage_Location.csv")
    test = [w for w in ds.waves.waveNumber[ds.waves.split == "test"] if ds.filtered_wave(w)]
    return dict(ds=ds, wh=wh, meta=meta, envs=envs, states=states, net=net, pols=pols, sel_waves=sel_waves,
                stop_locs=stop_locs, sl=sl, test=test)


@st.cache_resource
def load_batching():
    ds = R["ds"]
    days, co, _ = load_orders(ds)
    hist = {}
    for w, g in co.groupby("waveNumber"):
        hist.setdefault(g.day.iloc[0], []).append([(int(i), int(u)) for i, u in zip(g.item, g.units)])
    pol = BatchPolicy(); pol.load_state_dict(torch.load(C.CACHE / "batch_policy.pt")); pol.eval()
    return days, hist, pol


R = load_all()
ds, wh, net = R["ds"], R["wh"], R["net"]


def item_stops_for(layout, method):
    env = R["envs"][layout]
    if method == "Provided layout":
        return ds.layout_item_stops(ds.layouts[layout])
    return env.decode(R["states"][layout][method])


def slot_methods(layout):
    return ["Provided layout"] + [m for m in R["states"].get(layout, {}) if m != "base"]


# ------------------------------------------------------------------ drawing
def base_map(height=760):
    fig = go.Figure()
    aisles = sorted(set(ds.stops_xy[:, 1]))
    x0, x1 = C.CROSS_AISLES_X[0], C.CROSS_AISLES_X[2]
    for a in aisles:
        fig.add_trace(go.Scatter(x=[x0, x1], y=[a, a], mode="lines", line=dict(color="#ddd", width=1),
                                 hoverinfo="skip", showlegend=False))
    for c in C.CROSS_AISLES_X:
        fig.add_trace(go.Scatter(x=[c, c], y=[min(aisles), max(aisles)], mode="lines",
                                 line=dict(color="#ddd", width=1), hoverinfo="skip", showlegend=False))
    sl = R["sl"]
    fig.add_trace(go.Scatter(x=sl.x, y=sl.y, mode="markers", marker=dict(size=3, color="#bbb", symbol="square"),
                             name="storage locations", text=sl.originalLocation.str.strip(), hoverinfo="text"))
    d = wh.xy[wh.depot]
    fig.add_trace(go.Scatter(x=[d[0]], y=[d[1]], mode="markers", marker=dict(size=14, color="red", symbol="star"),
                             name="depot (assumed CC-01)"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      legend=dict(orientation="h", y=1.02))
    return fig


def walk(seq):
    pts = [wh.xy[wh.depot]]
    for s in list(seq) + [wh.depot]:
        p, q = pts[-1], wh.xy[s]
        if p[1] != q[1]:
            c = min(C.CROSS_AISLES_X, key=lambda c: abs(p[0] - c) + abs(q[0] - c))
            pts += [np.array([c, p[1]]), np.array([c, q[1]])]
        pts.append(q)
    return np.array(pts)


COLORS = {"S-shape": "#d95f02", "Largest-gap": "#e7298a", "Nearest-neighbour": "#66a61e",
          "Soft-Q (RL, greedy)": "#1f6feb", "Soft-Q (RL, best of 16)": "#7570b3"}


def softq_best(inst, k=16):
    l0, s0 = route_greedy(net, [inst], wh)[0]
    rng = np.random.default_rng(0)
    ls, ss, _ = rollout(net, [inst] * (k - 1), wh, alpha=0.01, rng=rng)
    j = int(np.argmin(ls))
    return (ls[j], ss[j]) if ls[j] < l0 else (l0, s0)


# ------------------------------------------------------------------ UI
st.title("Warehouse RL: routing, slotting and batching")
st.caption("Footwear warehouse dataset (de Assis et al., 2025). Distances in layout units (LU); 1 LU ≈ 1 dm. "
           "All models were trained on Jan–Jul 2023; the test waves are Aug–Oct 2023.")
tab1, tab2, tab3 = st.tabs(["Route a pick list", "Slotting", "Order batching"])

# ================================================================== tab 1: routing
with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        layout = st.selectbox("Storage layout", LAYOUTS, index=3, key="r_layout")
        method = st.selectbox("Slotting applied to it", slot_methods(layout), key="r_method")
        src = st.radio("Pick list", ["A real Aug–Oct test wave", "Type my own items"], key="r_src")
        if src.startswith("A real"):
            w = st.selectbox("Wave number", R["test"], index=0, key="r_wave")
            wave = ds.wave_items[w]
        else:
            txt = st.text_area("One item per line: REFERENCE;SIZE;UNITS",
                               "8N10W9;9;1\n2T1DJM;13;1\nW25EZN;11;2\n0LNUOV;10;1", height=150, key="r_txt")
            wave, bad = [], []
            for line in txt.strip().splitlines():
                parts = [p.strip() for p in line.split(";")]
                try:
                    k = ds.item_index.get((parts[0], float(parts[1])))
                except (IndexError, ValueError):
                    k = None
                if k is None:
                    bad.append(line)
                else:
                    wave.append((k, int(parts[2]) if len(parts) > 2 and parts[2] else 1))
            if bad:
                st.warning("Not found in the dataset: " + ", ".join(bad))
        ist = item_stops_for(layout, method)
        missing = [ds.items[i] for i, _ in wave if i not in ist]
        if missing:
            st.info(f"{len(missing)} item(s) are not stored in this layout and are skipped: "
                    + ", ".join(f"{r} size {s:g}" for r, s in missing[:8]))
        inst = make_instance(ist, wave)
        st.write(f"**{len(wave)}** item lines, **{inst.n}** item groups, **{len(inst.U)}** candidate stops "
                 "(an item is usually stored in several places).")
        show = st.multiselect("Draw on the map", list(COLORS), default=["S-shape", "Soft-Q (RL, greedy)"])
    if inst.n == 0:
        c2.warning("Nothing to pick in this layout.")
    else:
        routes, times = {}, {}
        for name, f in (("S-shape", s_shape), ("Largest-gap", largest_gap), ("Nearest-neighbour", nearest_neighbour)):
            t = time.time(); seq = f(inst, wh); times[name] = time.time() - t
            routes[name] = (wh.route_length(seq), seq)
        t = time.time(); routes["Soft-Q (RL, greedy)"] = route_greedy(net, [inst], wh)[0]
        times["Soft-Q (RL, greedy)"] = time.time() - t
        t = time.time(); routes["Soft-Q (RL, best of 16)"] = softq_best(inst); times["Soft-Q (RL, best of 16)"] = time.time() - t
        opt = None
        if inst.n <= 14:
            t = time.time(); opt = exact_dp(inst, wh, max_items=14); t_opt = time.time() - t
        rows = [{"router": k, f"route length ({LU})": round(v[0]), "stops": len(v[1]),
                 "gap to optimum": f"{(v[0] / opt - 1) * 100:.1f}%" if opt else "–",
                 "time (ms)": round(times[k] * 1000, 1)} for k, v in routes.items()]
        if opt:
            rows.append({"router": "Exact optimum (DP)", f"route length ({LU})": round(opt), "stops": None,
                         "gap to optimum": "0.0%", "time (ms)": round(t_opt * 1000, 1)})
        with c1:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            if opt is None:
                st.caption("Exact optimum shown only for waves with ≤ 14 item groups (it gets slow above that).")
        with c2:
            fig = base_map()
            fig.add_trace(go.Scatter(x=wh.xy[inst.U, 0], y=wh.xy[inst.U, 1], mode="markers",
                                     marker=dict(size=8, color="black"), name="stops holding a wanted item",
                                     text=[", ".join(R["stop_locs"].get(int(s), [])[:4]) for s in inst.U],
                                     hoverinfo="text"))
            for k, name in enumerate(show):
                P = walk(routes[name][1]) + (k - len(show) / 2) * 5
                fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode="lines", line=dict(color=COLORS[name], width=2.5),
                                         name=f"{name}: {routes[name][0]:.0f} LU"))
            st.plotly_chart(fig, use_container_width=True)
        pick = st.selectbox("Show the stop-by-stop list for", list(routes), index=3)
        seq = routes[pick][1]
        cov = {int(s): k for k, s in enumerate(inst.U)}
        lines, cur = [], wh.depot
        for i, s in enumerate(seq, 1):
            items_here = [f"{ds.items[it][0]} size {ds.items[it][1]:g}" for it, _ in wave
                          if it in ist and s in set(ist[it].tolist())]
            lines.append({"#": i, "walk to": ", ".join(R["stop_locs"].get(int(s), [])[:3]),
                          f"walk ({LU})": round(wh.D[cur, s]), "items available here": "; ".join(items_here[:6])})
            cur = s
        lines.append({"#": len(seq) + 1, "walk to": "depot", f"walk ({LU})": round(wh.D[cur, wh.depot]),
                      "items available here": ""})
        st.dataframe(pd.DataFrame(lines), hide_index=True, use_container_width=True)

# ================================================================== tab 2: slotting
with tab2:
    c1, c2 = st.columns([1, 2])
    with c1:
        layout2 = st.selectbox("Start layout", LAYOUTS, index=0, key="s_layout")
        env = R["envs"][layout2]
        how = st.radio("How to re-slot the top-30 products",
                       ["Saved result", "Run the RL policy now", "Run simulated annealing now"], key="s_how")
        if how == "Saved result":
            opts = [x for x in slot_methods(layout2) if x != "Provided layout"]
            m = st.selectbox("Saved method", opts, key="s_saved",
                             index=opts.index("v3 RL+SA-1000") if "v3 RL+SA-1000" in opts else 0)
            new = R["states"][layout2][m]
            label = m
        elif how == "Run the RL policy now":
            pname = st.selectbox("Policy (greedy rollout, no search)", list(R["pols"]), index=0)
            pol, M, T = R["pols"][pname]
            new = rl_improve(pol, env, T, m_swaps=M)
            label = f"RL policy {pname}, greedy"
        else:
            budget = st.slider("Layout evaluations (about 0.07 s each)", 10, 1000, 100, step=10)
            if st.button("Run simulated annealing"):
                with st.spinner("Searching..."):
                    s, _ = simulated_annealing(env, R["sel_waves"], budget, seed=1)
                st.session_state["sa"] = (layout2, budget, s)
            got = st.session_state.get("sa")
            if got and got[0] == layout2:
                new, label = got[2], f"SA, {got[1]} evaluations"
            else:
                new, label = env.reset(), "not run yet"
        n_eval = st.slider("Test waves used to score it", 100, 2438, 400, step=100)
    base = env.reset()
    ib, inew = env.decode(base), env.decode(new)
    test = R["test"][:n_eval]

    def mean_len(ist):
        insts = [i for w in test if (i := make_instance(ist, ds.filtered_wave(w))).n > 0]
        return float(np.mean([l for l, _ in route_greedy(net, insts, wh)]))

    lb, ln = mean_len(ib), mean_len(inew)
    with c1:
        st.metric("Mean route per wave, soft-Q router", f"{ln:.0f} LU", f"{(ln / lb - 1) * 100:+.1f}% vs provided",
                  delta_color="inverse")
        st.caption(f"{label}. Scored on the first {len(test)} Aug–Oct test waves.")
    top = R["meta"]["top"]
    rows = []
    for r, ref in enumerate(top):
        a, b = base.owner == r, new.owner == r
        rows.append({"rank": r + 1, "product": ref, "slots": int(a.sum()),
                     f"mean depot distance before ({LU})": round(env.pool_dd[a].mean()),
                     "after": round(env.pool_dd[b].mean()),
                     "change": round(env.pool_dd[b].mean() - env.pool_dd[a].mean()),
                     "new locations (first 5)": ", ".join(sorted(set(env.pool_loc[b]))[:5])})
    tab = pd.DataFrame(rows)
    with c2:
        prod = st.selectbox("Highlight a product on the map", ["(all moved products)"] + top)
        fig = base_map(700)
        moved = tab.loc[tab["change"] != 0, "product"].tolist() if prod.startswith("(") else [prod]
        for ref in moved[:12]:
            r = top.index(ref)
            for st_, name, sym in ((base, "before", "circle-open"), (new, "after", "circle")):
                xy = wh.xy[env.pool_stop[st_.owner == r]]
                fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", marker=dict(size=9, symbol=sym),
                                         name=f"{ref} {name}", legendgroup=ref))
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(tab, hide_index=True, use_container_width=True)
    st.caption("Only the 30 most-ordered products are re-slotted; every other slot stays where the layout puts it. "
               "Open circles = before, filled = after (up to 12 products drawn).")

# ================================================================== tab 3: batching
with tab3:
    days, hist, bpol = load_batching()
    test_days = [d for d in sorted(days) if d.month > C.TRAIN_LAST_MONTH]
    c1, c2 = st.columns([1, 2])
    with c1:
        labels = {d.strftime("%a %d %b %Y"): d for d in test_days}
        day = labels[st.selectbox("Test day", list(labels), key="b_day")]
        layout3 = st.selectbox("Storage layout", LAYOUTS, index=3, key="b_layout")
        ist = ds.layout_item_stops(ds.layouts[layout3])
        di = DayInstance(days[day], ist, wh, ds.common_items)
        st.write(f"**{len(days[day])}** order chunks, **{int(di.units.sum())}** units, cart capacity 24 units.")
    with st.spinner("Batching and routing every cart..."):
        methods = {"Historical (warehouse)": [[ist[i] for i, _ in w if i in ds.common_items and i in ist]
                                              for w in hist[day]]}
        plans = {"FCFS": fcfs(di), "Seed heuristic": seed_batching(di), "RL batching agent": run_policy(bpol, di)[0]}
        for k, b in plans.items():
            methods[k] = [[c for o in cart for c in di.cands[o]] for cart in b]
        res = []
        for k, carts in methods.items():
            insts = [Instance(c) for c in carts if c]
            tot = sum(l for l, _ in route_greedy(net, insts, wh)) if insts else 0
            res.append({"method": k, "carts": len(carts), f"total walking ({LU})": round(tot),
                        "km (1 LU ≈ 1 dm)": round(tot / 1e4, 1)})
    res = pd.DataFrame(res)
    h = res.iloc[0, 2]
    res["vs historical"] = [f"{(1 - v / h) * 100:+.1f}%" if i else "–" for i, v in enumerate(res.iloc[:, 2])]
    with c1:
        st.dataframe(res, hide_index=True, use_container_width=True)
        st.caption("Positive = less walking than the warehouse's own waves. Every cart routed by the soft-Q agent.")
    with c2:
        which = st.selectbox("Show the carts of", list(plans), index=2)
        rows = []
        for k, cart in enumerate(plans[which], 1):
            cl = [c for o in cart for c in di.cands[o]]
            L = route_greedy(net, [Instance(cl)], wh)[0][0] if cl else 0
            rows.append({"cart": k, "orders": ", ".join(str(di.orders[o]["order"]) for o in cart),
                         "units": int(di.units[cart].sum()), f"route ({LU})": round(L)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=560)
