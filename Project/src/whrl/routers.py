"""Routing problem instances and baseline routing methods.

A wave instance is a set of items; each item can be picked at any of several stops
(an item may be stored in many locations). A route must visit, for every item, at least
one stop that holds it. Routers return the visiting sequence of stops; length is computed
by the simulator on shortest paths between consecutive stops.

Baselines
  * nearest neighbour (NN)
  * S-shape and largest-gap, block-wise for this 2-block layout (after Roodbergen & de Koster),
    with the pick location of each item chosen by a greedy aisle cover
  * exact dynamic programming over item subsets (small instances)
  * OR-Tools routing with one disjunction per item (generalised TSP), guided local search
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .sim import Warehouse

MID_X = C.CROSS_AISLES_X[1]


class Instance:
    __slots__ = ("U", "cover", "n")

    def __init__(self, cand_lists):
        U = np.unique(np.concatenate(cand_lists)) if cand_lists else np.zeros(0, int)
        cover = np.zeros((len(U), len(cand_lists)), dtype=bool)
        pos = {s: k for k, s in enumerate(U)}
        for j, c in enumerate(cand_lists):
            for s in c:
                cover[pos[s], j] = True
        # merge items with identical candidate sets (picked together at any stop)
        if cover.shape[1] > 1:
            cover = np.unique(cover, axis=1)
        self.U, self.cover, self.n = U.astype(int), cover, cover.shape[1]


def make_instance(item_stops: dict, wave_items) -> Instance:
    cands = [item_stops[i] for i, _ in wave_items if i in item_stops]
    return Instance(cands)


# --------------------------------------------------------------------------- NN
def nearest_neighbour(inst: Instance, wh: Warehouse):
    rem = np.ones(inst.n, bool)
    cur, seq = wh.depot, []
    D = wh.D
    while rem.any():
        useful = inst.cover[:, rem].any(1)
        idx = np.flatnonzero(useful)
        d = D[cur, inst.U[idx]] - 1e-6 * inst.cover[idx][:, rem].sum(1)
        k = idx[np.argmin(d)]
        seq.append(inst.U[k])
        rem &= ~inst.cover[k]
        cur = inst.U[k]
    return seq


# --------------------------------------------------------------------------- aisle heuristics
def _assign_by_aisle_cover(inst: Instance, wh: Warehouse):
    """Greedy: repeatedly open the (aisle, block) that covers most uncovered items (ties: nearest
    to depot), then pick each item at a stop inside the opened units."""
    xy = wh.xy[inst.U]
    unit = np.stack([xy[:, 1], (xy[:, 0] > MID_X).astype(float)], 1)
    keys, uid = np.unique(unit, axis=0, return_inverse=True)
    rem = np.ones(inst.n, bool)
    chosen = []
    dep = wh.D[wh.depot, inst.U]
    while rem.any():
        best, bestk = None, None
        for k in range(len(keys)):
            m = uid == k
            cnt = (inst.cover[m][:, rem].any(0)).sum()
            if cnt == 0:
                continue
            score = (cnt, -dep[m].min())
            if best is None or score > best:
                best, bestk = score, k
        m = np.flatnonzero(uid == bestk)
        # within the unit: greedily take stops covering most remaining items
        while True:
            gain = inst.cover[m][:, rem].sum(1)
            if gain.max() == 0:
                break
            k = m[np.argmax(gain)]
            chosen.append(k)
            rem &= ~inst.cover[k]
    return np.array(sorted(set(chosen)))


def _blocks(inst, wh, ks):
    xy = wh.xy[inst.U[ks]]
    left = ks[xy[:, 0] <= MID_X]
    right = ks[xy[:, 0] > MID_X]
    return left, right


def s_shape(inst: Instance, wh: Warehouse):
    ks = _assign_by_aisle_cover(inst, wh)
    left, right = _blocks(inst, wh, ks)
    seq = []
    for block, asc in ((left, True), (right, False)):
        if len(block) == 0:
            continue
        xy = wh.xy[inst.U[block]]
        aisles = sorted(set(xy[:, 1]), reverse=not asc)
        outward = True          # first aisle traversed from the central cross aisle outwards
        for a in aisles:
            m = block[xy[:, 1] == a]
            xs = wh.xy[inst.U[m], 0]
            # left block: outward = decreasing x ; right block: outward = increasing x
            dec = outward if block is left else not outward
            order = m[np.argsort(-xs if dec else xs, kind="stable")]
            seq.extend(inst.U[order].tolist())
            outward = not outward
    return seq


def largest_gap(inst: Instance, wh: Warehouse):
    ks = _assign_by_aisle_cover(inst, wh)
    left, right = _blocks(inst, wh, ks)
    lc, cc, rc = C.CROSS_AISLES_X
    seq = []
    for block, (inner, outer) in ((left, (cc, lc)), (right, (cc, rc))):
        if len(block) == 0:
            continue
        xy = wh.xy[inst.U[block]]
        aisles = sorted(set(xy[:, 1]))
        top = aisles[-1]
        up, down = [], []
        for a in aisles:
            m = block[xy[:, 1] == a]
            xs = wh.xy[inst.U[m], 0]
            dist_in = np.abs(xs - inner)            # distance from inner cross aisle
            o = np.argsort(dist_in)
            m, dist_in = m[o], dist_in[o]
            if a == top:
                up.append(m)                      # traverse the farthest aisle completely
                continue
            span = abs(outer - inner)
            pts = np.concatenate([[0.0], dist_in, [span]])
            gaps = np.diff(pts)
            g = int(np.argmax(gaps))              # picks before the gap: from inner side
            up.append(m[:g])
            down.append(m[g:][::-1])
        for m in up:
            seq.extend(inst.U[m].tolist())
        for m in reversed(down):
            seq.extend(inst.U[m].tolist())
    return seq


# --------------------------------------------------------------------------- exact DP
def exact_dp(inst: Instance, wh: Warehouse, max_items=13):
    """Held-Karp style DP over subsets of items; state = (covered set, last stop).
    Exact because an optimal tour only visits stops that cover a new item."""
    n = inst.n
    if n > max_items:
        return None
    full = (1 << n) - 1
    U = inst.U
    cm = (inst.cover * (1 << np.arange(n))).sum(1).astype(np.int64)
    Dsub = wh.D[np.ix_(U, U)]
    dp = np.full((1 << n, len(U)), np.inf)
    dp[cm, np.arange(len(U))] = np.minimum(dp[cm, np.arange(len(U))], wh.D[wh.depot, U])
    for mask in range(1, full):
        row = dp[mask]
        fin = np.isfinite(row)
        if not fin.any():
            continue
        cand = np.flatnonzero((cm & ~mask) != 0)
        val = (row[fin][:, None] + Dsub[np.ix_(fin, cand)]).min(0)
        new = mask | cm[cand]
        dp[new, cand] = np.minimum(dp[new, cand], val)
    return float((dp[full] + wh.D[U, wh.depot]).min())


# --------------------------------------------------------------------------- OR-Tools
def ortools_route(inst: Instance, wh: Warehouse, time_limit_s=1.0):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    copies = [(j, s) for j in range(inst.n) for s in np.flatnonzero(inst.cover[:, j])]
    stops = np.array([wh.depot] + [inst.U[s] for _, s in copies])
    M = np.rint(wh.D[np.ix_(stops, stops)]).astype(np.int64)
    mgr = pywrapcp.RoutingIndexManager(len(stops), 1, 0)
    rt = pywrapcp.RoutingModel(mgr)
    cb = rt.RegisterTransitCallback(lambda i, j: int(M[mgr.IndexToNode(i), mgr.IndexToNode(j)]))
    rt.SetArcCostEvaluatorOfAllVehicles(cb)
    for j in range(inst.n):
        nodes = [mgr.NodeToIndex(k + 1) for k, (jj, _) in enumerate(copies) if jj == j]
        rt.AddDisjunction(nodes)            # exactly one copy per item is visited
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromMilliseconds(int(time_limit_s * 1000))
    sol = rt.SolveWithParameters(p)
    seq, i = [], rt.Start(0)
    while not rt.IsEnd(i):
        node = mgr.IndexToNode(i)
        if node:
            seq.append(int(stops[node]))
        i = sol.Value(rt.NextVar(i))
    # drop consecutive duplicates (several items at one stop)
    out = [s for k, s in enumerate(seq) if k == 0 or s != seq[k - 1]]
    return out


ROUTERS = {"S-shape": s_shape, "Largest-gap": largest_gap, "Nearest-neighbour": nearest_neighbour}


def check_route(inst: Instance, seq) -> bool:
    pos = {s: k for k, s in enumerate(inst.U)}
    got = np.zeros(inst.n, bool)
    for s in seq:
        got |= inst.cover[pos[s]]
    return bool(got.all())
