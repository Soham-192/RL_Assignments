"""Stage 5: storage assignment (slotting) as an MDP, solved with PPO; simulated annealing baseline.

Layout encoding (addresses 'swap two products' being ill-defined when a reference has many
sizes spread over many 18-slot locations):
  * the top-N references by training demand are re-slotted; all other slots stay fixed;
  * the 'pool' is every slot those references occupy in the base layout;
  * the state is the slot assignment itself, starting from the base layout exactly;
  * swap(A, B): let m = min(|slots(A)|, |slots(B)|). The m slots of the smaller reference are
    exchanged with m slots of the larger one taken at evenly spaced quantiles of its
    depot-distance order. The smaller reference therefore takes over the larger one's spatial
    footprint (spread kept: an item stays replicated over several locations), and the larger
    one inherits the vacated slots. Slot counts, sizes and capacity are preserved.
  (A first version that stored each reference contiguously was 10-60% worse than the base
   layouts, because it destroyed the replication of items across locations.)

MDP: state = current assignment (as per-reference features incl. RBM co-occurrence);
action = swap pair (i, j) or no-op; reward = % reduction of mean route length on a fixed
set of RBM-sampled waves (common random numbers within an episode), routed by
nearest-neighbour (fast and deterministic). The learned RL router is used only at evaluation.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .routers import make_instance, nearest_neighbour
from .sim import Warehouse



class SlotState:
    __slots__ = ("items", "owner")

    def __init__(self, items, owner):
        self.items, self.owner = items, owner

    def copy(self):
        return SlotState(self.items.copy(), self.owner.copy())


class SlotEnv:
    def __init__(self, ds, wh: Warehouse, base_slots: pd.DataFrame, top_refs, cooc, freq):
        self.ds, self.wh = ds, wh
        self.top = list(top_refs)
        self.N = len(self.top)
        rid = {r: k for k, r in enumerate(self.top)}
        s = base_slots.copy()
        s["item"] = [ds.item_index[k] for k in zip(s.ref, s["size"])]
        is_top = s.ref.isin(rid)
        self.fixed_item_stops = {int(it): np.unique(g.stop.values)
                                 for it, g in s[~is_top].groupby("item")}
        pool = s[is_top].copy()
        pool["dd"] = wh.D[wh.depot, pool.stop.values]
        pool = pool.sort_values(["dd", "stop", "loc", "slot"]).reset_index(drop=True)
        self.pool_stop = pool.stop.values.astype(int)
        self.pool_loc = pool["loc"].values                # location code of each pool slot (for display)
        self.pool_dd = pool.dd.values
        self.base = SlotState(pool.item.values.astype(int), pool.ref.map(rid).values.astype(int))
        self.ref_count = np.bincount(self.base.owner, minlength=self.N)
        self.cooc, self.freq = cooc, freq

    def reset(self):
        return self.base.copy()

    def swap(self, st: SlotState, i, j) -> SlotState:
        st = st.copy()
        Pi = np.flatnonzero(st.owner == i)       # pool is sorted by depot distance
        Pj = np.flatnonzero(st.owner == j)
        if len(Pi) > len(Pj):
            Pi, Pj = Pj, Pi
        m = len(Pi)
        q = np.round(np.linspace(0, len(Pj) - 1, m)).astype(int) if m > 1 else np.array([len(Pj) // 2])
        Pq = Pj[q]
        st.items[Pi], st.items[Pq] = st.items[Pq].copy(), st.items[Pi].copy()
        st.owner[Pi], st.owner[Pq] = st.owner[Pq].copy(), st.owner[Pi].copy()
        return st

    def decode(self, st: SlotState):
        key = np.unique(np.stack([st.items, self.pool_stop], 1), axis=0)
        out = dict(self.fixed_item_stops)
        cut = np.flatnonzero(np.diff(key[:, 0])) + 1
        for grp in np.split(key, cut):
            out[int(grp[0, 0])] = grp[:, 1]
        return out

    router = None        # None -> nearest-neighbour; else callable(list[Instance]) -> list of lengths

    def cost(self, st, waves):
        ist = self.decode(st)
        insts = [i for w in waves if (i := make_instance(ist, w)).n > 0]
        if self.router is not None:
            return float(np.mean(self.router(insts))) if insts else 0.0
        tot = sum(self.wh.route_length(nearest_neighbour(i, self.wh)) for i in insts)
        return tot / max(len(insts), 1)

    def features(self, st):
        N = self.N
        cnt = np.bincount(st.owner, minlength=N).astype(float)
        dd = np.bincount(st.owner, weights=self.pool_dd, minlength=N) / np.maximum(cnt, 1)
        xy = self.wh.xy[self.pool_stop]
        cx = np.bincount(st.owner, weights=xy[:, 0], minlength=N) / np.maximum(cnt, 1)
        cy = np.bincount(st.owner, weights=xy[:, 1], minlength=N) / np.maximum(cnt, 1)
        # nearest copy: 10th percentile depot distance of each reference's slots
        near = np.array([np.percentile(self.pool_dd[st.owner == r], 10) for r in range(N)])
        dist = np.abs(cx[:, None] - cx[None, :]) + np.abs(cy[:, None] - cy[None, :])
        w = self.cooc.copy(); np.fill_diagonal(w, 0)
        partner = (w * dist).sum(1) / np.maximum(w.sum(1), 1e-9)
        f = self.freq / self.freq.max()
        R = np.stack([f, dd / 1000, near / 1000, cx / 700, cy / 1500,
                      cnt / cnt.max(), partner / 1000, f * dd / 1000], 1)
        cw = w / max(w.max(), 1e-9)
        P = np.stack([np.minimum(cnt[:, None], cnt[None, :]) / cnt.max(), cw,
                      f[:, None] - f[None, :], (dd[:, None] - dd[None, :]) / 1000,
                      (f[:, None] - f[None, :]) * (dd[None, :] - dd[:, None]) / 1000,
                      dist / 1000], -1)
        return R.astype(np.float32), P.astype(np.float32)


class SlotPolicy(nn.Module):
    def __init__(self, N, d=64):
        super().__init__()
        self.N = N
        self.enc = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.att = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True)
        self.pair = nn.Sequential(nn.Linear(2 * d + 6, d), nn.ReLU(), nn.Linear(d, 1))
        self.noop = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.val = nn.Sequential(nn.Linear(d + 1, d), nn.ReLU(), nn.Linear(d, 1))
        self.register_buffer("iu", torch.triu_indices(N, N, 1))

    def forward(self, R, P, t_frac):
        """R: (B,N,8) P: (B,N,N,6) t_frac: (B,) -> logits (B, npairs+1), value (B,)"""
        h = self.att(self.enc(R))
        i, j = self.iu
        hi, hj = h[:, i], h[:, j]
        logit = self.pair(torch.cat([hi + hj, (hi - hj).abs(), P[:, i, j]], -1)).squeeze(-1)
        g = h.mean(1)
        logit = torch.cat([logit, self.noop(g)], -1)
        v = self.val(torch.cat([g, t_frac[:, None]], -1)).squeeze(-1)
        return logit, v


def apply_action(env, st, a, iu):
    if a >= iu.shape[1]:
        return st                                   # no-op
    return env.swap(st, int(iu[0, a]), int(iu[1, a]))


def apply_multi(env, st, acts, iu):
    """Apply a set of swaps (-1 = padding after a stop)."""
    for a in acts:
        if a < 0 or a >= iu.shape[1]:
            break
        st = env.swap(st, int(iu[0, a]), int(iu[1, a]))
    return st


def sample_multi(logits, M, greedy=False):
    """Pick up to M distinct actions without replacement (Plackett-Luce). Choosing the no-op
    (last logit) ends the set. Returns actions padded with -1 to length M."""
    lg = logits.clone()
    out = []
    for _ in range(M):
        a = int(lg.argmax()) if greedy else int(torch.distributions.Categorical(logits=lg).sample())
        out.append(a)
        if a == len(lg) - 1:
            break
        lg[a] = -float("inf")
    return out + [-1] * (M - len(out))


def multi_logprob(lg, A):
    """lg: (B, L) logits; A: (B, M) actions padded with -1. Log-probability of the ordered set
    under sampling without replacement, and the entropy of the first pick."""
    mask = torch.zeros_like(lg, dtype=torch.bool)
    lp = torch.zeros(lg.shape[0])
    for k in range(A.shape[1]):
        a = A[:, k]
        valid = a >= 0
        logp = torch.log_softmax(lg.masked_fill(mask, -1e9), -1)
        lp = lp + torch.where(valid, logp.gather(1, a.clamp(min=0)[:, None]).squeeze(1), torch.zeros(()))
        mask = mask | (nn.functional.one_hot(a.clamp(min=0), lg.shape[1]).bool() & valid[:, None])
    ent = torch.distributions.Categorical(logits=lg).entropy()
    return lp, ent


def train_ppo(envs, wave_pool, T=20, episodes=400, n_waves=96, lr=3e-4, epochs=4, clip=0.2,
              ent=0.01, seed=0, log=print, perturb=6, update_every=8, pol=None, m_swaps=1):
    """envs: training base layouts. Episodes start from a base layout, perturbed by a few random
    swaps for diversity; waves are a fresh RBM sample per episode (fixed within the episode).
    m_swaps > 1: each action is a set of up to m_swaps distinct swaps (multi-swap policy)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pol = SlotPolicy(envs[0].N) if pol is None else pol
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    iu = pol.iu.numpy()
    hist, batch = [], []
    t0 = time.time()
    for ep in range(episodes):
        env = envs[rng.integers(len(envs))]
        st = env.reset()
        for _ in range(rng.integers(0, perturb + 1)):
            st = apply_action(env, st, rng.integers(iu.shape[1]), iu)
        waves = [wave_pool[k] for k in rng.choice(len(wave_pool), n_waves, replace=False)]
        c = c0 = env.cost(st, waves)
        traj = []
        for t in range(T):
            R, P = env.features(st)
            with torch.no_grad():
                lg, v = pol(torch.from_numpy(R)[None], torch.from_numpy(P)[None], torch.tensor([t / T]))
                acts = sample_multi(lg[0], m_swaps)
                lp, _ = multi_logprob(lg, torch.tensor([acts]))
            st2 = apply_multi(env, st, acts, iu)
            c2 = env.cost(st2, waves) if st2 is not st else c
            r = (c - c2) / c0 * 100
            traj.append((R, P, t / T, acts, float(lp[0]), float(v[0]), r))
            st, c = st2, c2
        G, rets = 0.0, []
        for tr in reversed(traj):
            G += tr[6]
            rets.append(G)
        rets.reverse()
        batch += [tr + (g,) for tr, g in zip(traj, rets)]
        hist.append((ep, (c0 - c) / c0 * 100))
        if (ep + 1) % update_every == 0:
            R = torch.from_numpy(np.stack([b[0] for b in batch]))
            P = torch.from_numpy(np.stack([b[1] for b in batch]))
            tf = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            A = torch.tensor([b[3] for b in batch])
            LP = torch.tensor([b[4] for b in batch])
            V = torch.tensor([b[5] for b in batch])
            RET = torch.tensor([b[7] for b in batch], dtype=torch.float32)
            adv = RET - V
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            for _ in range(epochs):
                for idx in torch.randperm(len(batch)).split(64):
                    lg, v = pol(R[idx], P[idx], tf[idx])
                    lp, H = multi_logprob(lg, A[idx])
                    ratio = torch.exp(lp - LP[idx])
                    loss = -torch.min(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx]).mean() \
                        + 0.5 * ((v - RET[idx]) ** 2).mean() - ent * H.mean()
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                    opt.step()
            batch = []
        if (ep + 1) % 40 == 0:
            log(f"  ppo ep {ep + 1:4d} mean episode improvement {np.mean([h[1] for h in hist[-40:]]):5.2f}%"
                f"  t {time.time() - t0:5.0f}s")
    return pol, hist


@torch.no_grad()
def rl_improve(pol, env, T=20, greedy=True, seed=0, start=None, m_swaps=1):
    """Roll the trained policy out from a layout. Uses no layout evaluations."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    iu = pol.iu.numpy()
    st = env.reset() if start is None else start
    for t in range(T):
        R, P = env.features(st)
        lg, _ = pol(torch.from_numpy(R)[None], torch.from_numpy(P)[None], torch.tensor([t / T]))
        st = apply_multi(env, st, sample_multi(lg[0], m_swaps, greedy=greedy), iu)
    return st


@torch.no_grad()
def rl_best_of(pol, env, waves, k=8, T=20, seed=0, m_swaps=1):
    """Sample k policy rollouts (plus greedy) and keep the best on `waves`: k+1 evaluations."""
    cands = [rl_improve(pol, env, T, greedy=True, m_swaps=m_swaps)]
    cands += [rl_improve(pol, env, T, greedy=False, seed=seed + s, m_swaps=m_swaps) for s in range(k)]
    costs = [env.cost(c, waves) for c in cands]
    b = int(np.argmin(costs))
    return cands[b], costs[b]


@torch.no_grad()
def hill_climb(env, waves, budget, pol=None, T=16, seed=0, start=None):
    """Local search with `budget` evaluations. Proposals are uniform random swaps, or sampled
    from the trained policy (RL as a learned proposal distribution); improving moves accepted."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    st = env.reset() if start is None else start.copy()
    c = env.cost(st, waves)
    iu = None if pol is None else pol.iu.numpy()
    for k in range(budget):
        if pol is None:
            i, j = rng.choice(env.N, 2, replace=False)
        else:
            R, P = env.features(st)
            lg, _ = pol(torch.from_numpy(R)[None], torch.from_numpy(P)[None], torch.tensor([min(k / T, 1.0)]))
            a = int(torch.distributions.Categorical(logits=lg[0, :-1]).sample())
            i, j = int(iu[0, a]), int(iu[1, a])
        st2 = env.swap(st, i, j)
        c2 = env.cost(st2, waves)
        if c2 < c:
            st, c = st2, c2
    return st, c


@torch.no_grad()
def simulated_annealing(env, waves, budget, t0=1.0, t1=0.01, seed=0, start=None, pol=None, mix=0.5):
    """Same swap moves; budget = number of layout evaluations; temperature in % of cost.
    pol: optional trained policy used as a learned proposal distribution (with probability
    `mix` a proposal is sampled from the policy's pair logits, otherwise uniformly)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    st = env.reset() if start is None else start.copy()
    c = c0 = env.cost(st, waves)
    best, best_c = st, c
    iu = None if pol is None else pol.iu.numpy()
    for k in range(budget):
        T = t0 * (t1 / t0) ** (k / max(1, budget - 1))
        if pol is not None and rng.random() < mix:
            R, P = env.features(st)
            lg, _ = pol(torch.from_numpy(R)[None], torch.from_numpy(P)[None], torch.tensor([0.5]))
            a = int(torch.distributions.Categorical(logits=lg[0, :-1]).sample())
            i, j = int(iu[0, a]), int(iu[1, a])
        else:
            i, j = rng.choice(env.N, 2, replace=False)
        st2 = env.swap(st, i, j)
        c2 = env.cost(st2, waves)
        dpct = (c2 - c) / c0 * 100
        if dpct <= 0 or rng.random() < math.exp(-dpct / T):
            st, c = st2, c2
            if c < best_c:
                best, best_c = st, c
    return best, best_c
