"""Stage 2: warehouse simulator.

The navigation graph is the support-point grid (3 vertical cross aisles x 17 horizontal
picking aisles). A pick stop is the point (x, aisle_y) in front of a rack face: both
rack rows that face the same aisle, and every rack level z, share the stop.

Shortest distance between two stops has a closed form on this grid; `verify_with_networkx`
checks it against Dijkstra on an explicit NetworkX graph.
"""
from __future__ import annotations

import itertools

import networkx as nx
import numpy as np

from . import config as C


class Warehouse:
    def __init__(self, stops_xy: np.ndarray, depot=C.DEFAULT_DEPOT, z_of_stop=None):
        self.stops_xy = stops_xy
        self.depot_name = depot
        dx, dy = C.DEPOTS[depot]
        self.xy = np.vstack([stops_xy, [dx, dy]])       # last row = depot
        self.depot = len(self.xy) - 1
        self.D = self._closed_form(self.xy)

    @staticmethod
    def _closed_form(xy):
        x, a = xy[:, 0], xy[:, 1]
        same = a[:, None] == a[None, :]
        via = np.full((len(xy), len(xy)), np.inf)
        for c in C.CROSS_AISLES_X:
            via = np.minimum(via, np.abs(x[:, None] - c) + np.abs(x[None, :] - c))
        D = np.where(same, np.abs(x[:, None] - x[None, :]), via + np.abs(a[:, None] - a[None, :]))
        return D.astype(np.float64)

    def route_length(self, seq) -> float:
        """seq: stop indices visited in order (depot added at both ends)."""
        if len(seq) == 0:
            return 0.0
        path = np.concatenate([[self.depot], np.asarray(seq, dtype=int), [self.depot]])
        return float(self.D[path[:-1], path[1:]].sum())


def verify_with_networkx(wh: Warehouse, sample=400, seed=0) -> float:
    """Build explicit graph: cross-aisle lines + picking-aisle lines, every stop and support
    point as a node. Return max abs difference with the closed-form matrix on a sample."""
    G = nx.Graph()
    xy = wh.xy
    aisles = sorted(set(xy[:, 1]))
    pts = {tuple(p) for p in xy}
    for c in C.CROSS_AISLES_X:
        for a in aisles:
            pts.add((c, a))
    # horizontal edges along each picking aisle
    for a in aisles:
        row = sorted(p for p in pts if p[1] == a)
        for p, q in zip(row, row[1:]):
            G.add_edge(p, q, weight=abs(q[0] - p[0]))
    # vertical edges along each cross aisle
    for c in C.CROSS_AISLES_X:
        col = sorted((p for p in pts if p[0] == c), key=lambda p: p[1])
        for p, q in zip(col, col[1:]):
            G.add_edge(p, q, weight=abs(q[1] - p[1]))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xy), size=min(sample, len(xy)), replace=False)
    worst = 0.0
    for i in idx[:40]:
        dist = nx.single_source_dijkstra_path_length(G, tuple(xy[i]))
        for j in idx:
            worst = max(worst, abs(dist[tuple(xy[j])] - wh.D[i, j]))
    return worst
