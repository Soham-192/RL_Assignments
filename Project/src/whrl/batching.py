"""Extension: order batching (the third order-picking decision), with a PPO batching agent.

Data facts used (Customer_Order.csv):
  * a wave is one cart; 75% of waves hold exactly 24 units, so capacity Q = 24 units;
  * waves never mix days, so batching is done per day over that day's orders;
  * orders larger than a cart are split by the warehouse (12% of orders span several waves).
    Here an order of more than Q units is pre-split into chunks of Q units (lines in their
    picking sequence, a line split across chunks when needed); each chunk is a batching unit.
Capacity counts every unit of an order; routes visit only the items all four layouts hold
(the common-set coverage rule of the routing study), exactly as for the routing results.

MDP (one episode = the orders of one day, or a window of them during training)
  state   the open cart (its stops and units) and every unassigned order
  action  add a feasible order to the open cart, or close the cart
  reward  -(route length of the cart) / 1000 when it is closed (nearest-neighbour router)
The return is minus the total walking distance of the day.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config as C
from .routers import Instance, nearest_neighbour

Q = 24
NFB = 10


def load_orders(ds):
    """Order chunks (batching units) per day: list of dicts with units and item list."""
    co = pd.read_csv(C.DATA / "Customer_Order.csv", sep=";", encoding="utf-8-sig")
    co.columns = [c.strip() for c in co.columns]
    co["dt"] = pd.to_datetime(co.creationDate.str.strip(), format="%d/%m/%Y %H:%M")
    co["day"] = co.dt.dt.normalize()
    co["units"] = co["quantity (units)"].astype(int)
    co = co[co.units > 0]
    co["item"] = [ds.item_index.get((r.strip(), float(s)), -1) for r, s in zip(co.Reference, co["Size (US)"])]
    co = co.sort_values(["day", "orderNumber", "orderToCollect"])
    days = {}
    for (day, onum), g in co.groupby(["day", "orderNumber"], sort=False):
        chunks, cur, cu = [], [], 0
        for it, u in zip(g.item.values, g.units.values):
            while u > 0:
                take = min(u, Q - cu)
                cur.append((int(it), int(take)))
                cu += take; u -= take
                if cu == Q:
                    chunks.append(cur); cur, cu = [], 0
        if cur:
            chunks.append(cur)
        for k, ch in enumerate(chunks):
            days.setdefault(day, []).append({"order": int(onum), "chunk": k, "units": sum(u for _, u in ch),
                                             "items": ch, "wave": None})
    # historical cart of each order line (for the 'historical' baseline we use waves directly)
    wv = co.groupby("waveNumber").agg(day=("day", "first"))
    return days, co, wv


class DayInstance:
    """Precomputed geometry for one day's orders on one layout."""

    def __init__(self, orders, item_stops, wh, common):
        self.orders = orders
        self.wh = wh
        self.units = np.array([o["units"] for o in orders])
        self.cands = []                       # per order: list of candidate-stop arrays (routable items)
        trip_o, trip_i, trip_s = [], [], []
        gi = 0
        for k, o in enumerate(orders):
            cl = []
            for it, _ in o["items"]:
                if it in common and it in item_stops:
                    st = item_stops[it]
                    cl.append(st)
                    trip_o += [k] * len(st); trip_i += [gi] * len(st); trip_s += list(st)
                    gi += 1
            self.cands.append(cl)
        self.trip_o, self.trip_i, self.trip_s = map(np.array, (trip_o, trip_i, trip_s))
        self.item_order = np.zeros(gi, int)
        if gi:
            self.item_order[self.trip_i] = self.trip_o
        self.n_items = np.bincount(self.item_order, minlength=len(orders)) if gi else np.zeros(len(orders), int)
        D = wh.D
        dep = D[wh.depot, self.trip_s] if gi else np.zeros(0)
        self.depot_item = self._item_min(dep)
        self.depot_mean = self._order_mean(self.depot_item)
        self.solo = np.array([self.route_len(self.cands[k]) for k in range(len(orders))])

    def _item_min(self, v):
        if len(v) == 0:
            return np.zeros(0)
        out = np.full(self.item_order.shape[0], np.inf)
        np.minimum.at(out, self.trip_i, v)
        return out

    def _order_mean(self, item_v):
        n = np.maximum(self.n_items, 1)
        return np.bincount(self.item_order, weights=item_v, minlength=len(self.orders)) / n if len(item_v) else \
            np.zeros(len(self.orders))

    def _order_max(self, item_v):
        out = np.zeros(len(self.orders))
        if len(item_v):
            np.maximum.at(out, self.item_order, item_v)
        return out

    def route_len(self, cand_lists, router=None):
        if not cand_lists:
            return 0.0
        inst = Instance(cand_lists)
        if router is not None:
            return router([inst])[0]
        return self.wh.route_length(nearest_neighbour(inst, self.wh))

    def proxy(self, cart_stops):
        """Per order: mean and max over its items of the distance from the item's nearest copy to
        the cart's nearest stop (the depot when the cart is empty)."""
        if len(self.trip_s) == 0:
            z = np.zeros(len(self.orders))
            return z, z
        cs = np.array(cart_stops) if len(cart_stops) else np.array([self.wh.depot])
        v = self.wh.D[np.ix_(cs, self.trip_s)].min(0)
        iv = self._item_min(v)
        return self._order_mean(iv), self._order_max(iv)


def batch_cost(day: DayInstance, batches, router=None):
    """Total route length of a list of batches (lists of order indices)."""
    tot = 0.0
    for b in batches:
        cl = [c for k in b for c in day.cands[k]]
        tot += day.route_len(cl, router)
    return tot


# ------------------------------------------------------------------ baselines
def fcfs(day: DayInstance):
    """Orders in arrival (order number) sequence, next-fit into carts of Q units."""
    out, cur, cu = [], [], 0
    for k in range(len(day.orders)):
        u = day.units[k]
        if cu + u > Q and cur:
            out.append(cur); cur, cu = [], 0
        cur.append(k); cu += u
    if cur:
        out.append(cur)
    return out


def seed_batching(day: DayInstance):
    """Seed algorithm (de Koster et al. 1999): seed = unassigned order farthest from the depot;
    then repeatedly add the feasible order whose items lie closest to the cart's stops."""
    left = np.ones(len(day.orders), bool)
    out = []
    while left.any():
        idx = np.flatnonzero(left)
        seed = idx[np.argmax(day.depot_mean[idx] + 1e-6 * day.units[idx])]
        cart, cu = [seed], day.units[seed]
        left[seed] = False
        stops = [s for c in day.cands[seed] for s in c[:1]]
        while True:
            feas = np.flatnonzero(left & (day.units <= Q - cu))
            if len(feas) == 0:
                break
            m, _ = day.proxy(stops)
            k = feas[np.argmin(m[feas])]
            cart.append(k); cu += day.units[k]; left[k] = False
            stops += _near_copies(day, k, stops)
        out.append(cart)
    return out


def _near_copies(day, k, stops):
    cs = np.array(stops) if stops else np.array([day.wh.depot])
    return [int(c[np.argmin(day.wh.D[np.ix_(cs, c)].min(0))]) for c in day.cands[k]]


# ------------------------------------------------------------------ RL environment
class BatchEnv:
    def __init__(self, day: DayInstance):
        self.day = day
        self.left = np.ones(len(day.orders), bool)
        self.cart, self.cu, self.stops = [], 0, []
        self.batches, self.total = [], 0.0

    def done(self):
        return not self.left.any() and not self.cart

    def features(self):
        d = self.day
        m, mx = d.proxy(self.stops)
        idx = np.flatnonzero(self.left & (d.units <= Q - self.cu))
        n = len(d.orders)
        F = np.stack([d.units[idx] / Q, (Q - self.cu - d.units[idx]) / Q, m[idx] / 1000, mx[idx] / 1000,
                      d.solo[idx] / 1000, d.depot_mean[idx] / 1000, d.n_items[idx] / 10,
                      np.full(len(idx), self.cu / Q), np.full(len(idx), len(self.stops) / 20),
                      np.full(len(idx), self.left.sum() / n)], 1).astype(np.float32)
        g = np.array([self.cu / Q, len(self.stops) / 20, self.left.sum() / n, len(self.cart) / 10], np.float32)
        return idx, F, g

    def close(self):
        d = self.day
        L = d.route_len([c for k in self.cart for c in d.cands[k]])
        self.batches.append(self.cart)
        self.total += L
        self.cart, self.cu, self.stops = [], 0, []
        return -L / 1000

    def step(self, k):
        """k = order index, or -1 to close the cart. Returns reward."""
        if k < 0:
            return self.close()
        self.cart.append(k); self.cu += self.day.units[k]; self.left[k] = False
        self.stops += _near_copies(self.day, k, self.stops)
        if not (self.left & (self.day.units <= Q - self.cu)).any():
            r = self.close()
            return r
        return 0.0


class BatchPolicy(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(NFB, d), nn.ReLU(), nn.Linear(d, d))
        self.att = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True), 2)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.close = nn.Sequential(nn.Linear(d + 4, d), nn.ReLU(), nn.Linear(d, 1))
        self.val = nn.Sequential(nn.Linear(d + 4, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, F, M, G, can_close):
        """F (B,N,NFB), M (B,N) mask, G (B,4), can_close (B,) -> logits (B, N+1), value (B,)"""
        h = self.att(self.inp(F), src_key_padding_mask=~M)
        g = (h * M[..., None]).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
        lo = self.out(torch.cat([h, g[:, None].expand_as(h)], -1)).squeeze(-1).masked_fill(~M, -1e9)
        gc = torch.cat([g, G], -1)
        cl = self.close(gc).squeeze(-1).masked_fill(~can_close, -1e9)
        return torch.cat([lo, cl[:, None]], -1), self.val(gc).squeeze(-1)


def _pad(Fs):
    n = max(1, max(len(f) for f in Fs))
    X = np.zeros((len(Fs), n, NFB), np.float32); M = np.zeros((len(Fs), n), bool)
    for i, f in enumerate(Fs):
        X[i, :len(f)] = f; M[i, :len(f)] = True
    return torch.from_numpy(X), torch.from_numpy(M)


@torch.no_grad()
def run_policy(pol, day: DayInstance, greedy=True, seed=0, record=False):
    gen = torch.Generator().manual_seed(seed)
    env = BatchEnv(day)
    traj = []
    while not env.done():
        idx, F, g = env.features()
        X, M = _pad([F])
        cc = torch.tensor([len(env.cart) > 0])
        lg, v = pol(X, M, torch.from_numpy(g)[None], cc)
        if len(idx) == 0:
            a = X.shape[1]                     # only closing is possible
        elif greedy:
            a = int(lg[0].argmax())
        else:
            a = int(torch.multinomial(torch.softmax(lg[0], -1), 1, generator=gen))
        k = int(idx[a]) if a < len(idx) else -1
        r = env.step(k)
        if record:
            traj.append((F, g, bool(cc[0]), a, float(torch.log_softmax(lg[0], -1)[a]), float(v[0]), r))
    return env.batches, env.total, traj


def train_batching(days, episodes=2000, window=48, lr=3e-4, epochs=4, clip=0.2, ent=0.01,
                   update_every=8, seed=0, log=print):
    """days: list of DayInstance (training days x layouts). Each episode takes a window of
    consecutive orders from a random day so that episodes stay short."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pol = BatchPolicy()
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    batch, hist = [], []
    t0 = time.time()
    for ep in range(episodes):
        d = days[rng.integers(len(days))]
        n = len(d.orders)
        s = rng.integers(0, max(1, n - window + 1))
        sub = _subday(d, range(s, min(n, s + window)))
        _, total, traj = run_policy(pol, sub, greedy=False, seed=int(rng.integers(1 << 30)), record=True)
        G, rets = 0.0, []
        for tr in reversed(traj):
            G += tr[6]; rets.append(G)
        rets.reverse()
        batch += [tr + (g,) for tr, g in zip(traj, rets)]
        base = batch_cost(sub, seed_batching(sub)) if ep % 20 == 0 else None
        hist.append((ep, total, base))
        if (ep + 1) % update_every == 0:
            X, M = _pad([b[0] for b in batch])
            Gt = torch.from_numpy(np.stack([b[1] for b in batch]))
            CC = torch.tensor([b[2] for b in batch])
            A = torch.tensor([b[3] if b[3] < len(b[0]) else -1 for b in batch])
            A = torch.where(A < 0, torch.full_like(A, X.shape[1]), A)      # close = last column
            LP = torch.tensor([b[4] for b in batch]); V = torch.tensor([b[5] for b in batch])
            RET = torch.tensor([b[7] for b in batch], dtype=torch.float32)
            adv = RET - V
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ in range(epochs):
                for idx in torch.randperm(len(batch)).split(128):
                    lg, v = pol(X[idx], M[idx], Gt[idx], CC[idx])
                    dist = torch.distributions.Categorical(logits=lg)
                    ratio = torch.exp(dist.log_prob(A[idx]) - LP[idx])
                    loss = -torch.min(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx]).mean() \
                        + 0.5 * ((v - RET[idx]) ** 2).mean() - ent * dist.entropy().mean()
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                    opt.step()
            batch = []
        if (ep + 1) % 100 == 0:
            h = [x for x in hist[-100:] if x[2] is not None]
            log(f"  batching ep {ep + 1:5d}  RL sample / seed heuristic on the same windows "
                f"{np.mean([x[1] / max(x[2], 1) for x in h]):.3f}  t {time.time() - t0:5.0f}s")
    return pol, hist


def _subday(d: DayInstance, ks):
    """A DayInstance restricted to a subset of orders (shares geometry, no recomputation)."""
    ks = list(ks)
    s = DayInstance.__new__(DayInstance)
    s.orders = [d.orders[k] for k in ks]
    s.wh = d.wh
    s.units = d.units[ks]
    s.cands = [d.cands[k] for k in ks]
    keep = np.isin(d.trip_o, ks)
    remap = {k: i for i, k in enumerate(ks)}
    items = np.unique(d.trip_i[keep])
    imap = {it: i for i, it in enumerate(items)}
    s.trip_o = np.array([remap[o] for o in d.trip_o[keep]], int)
    s.trip_i = np.array([imap[i] for i in d.trip_i[keep]], int)
    s.trip_s = d.trip_s[keep]
    s.item_order = np.array([remap[o] for o in d.item_order[items]], int) if len(items) else np.zeros(0, int)
    s.n_items = np.bincount(s.item_order, minlength=len(ks)) if len(items) else np.zeros(len(ks), int)
    s.depot_item = d.depot_item[items] if len(items) else np.zeros(0)
    s.depot_mean = d.depot_mean[ks]
    s.solo = d.solo[ks]
    return s
