"""Stage 3: soft Q-learning routing agent.

MDP
  state   current stop, items still to pick, and every stop that holds a remaining item
  action  move to one candidate stop (picks every remaining item stored there)
  reward  -(distance walked) / 1000; the last action also pays the walk back to the depot
Policy    pi(a|s) = exp(Q(s,a)/alpha) / sum_b exp(Q(s,b)/alpha)      (energy-based policy)
Target    Q(s,a) <- r + V(s'),  V(s') = alpha * logsumexp_b Q_target(s', b) / alpha
Network   per-candidate features -> Transformer encoder over the candidate set (attention,
          as in Kool et al.) -> scalar Q per candidate. The action set is small and discrete,
          so the Boltzmann distribution and the soft value are computed exactly.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from .routers import Instance
from .sim import Warehouse

SCALE = 1000.0
NF = 13


K_PER_ITEM = 3      # action-space pruning: each remaining item's K nearest stops (None = no pruning)


def set_k(k):
    """Change the action-space pruning used by featurize (module-wide)."""
    global K_PER_ITEM
    K_PER_ITEM = k


def featurize(inst: Instance, wh: Warehouse, cur: int, rem: np.ndarray):
    cov = inst.cover[:, rem]
    useful = cov.any(1)
    idx = np.flatnonzero(useful)
    if K_PER_ITEM is not None and len(idx) > 8:
        d = wh.D[cur, inst.U[idx]]
        keep = np.zeros(len(idx), bool)
        for j in range(cov.shape[1]):
            hj = np.flatnonzero(cov[idx, j])
            keep[hj[np.argsort(d[hj], kind="stable")[:K_PER_ITEM]]] = True
        idx = idx[keep]
    S = inst.U[idx]
    cnt = cov.sum(0)                                   # candidates per remaining item
    c_rem = cov[idx].sum(1)
    uniq = (cov[idx] & (cnt == 1)).sum(1)
    xy, cxy = wh.xy[S], wh.xy[cur]
    Dc = wh.D[np.ix_(S, S)]
    n_rem = rem.sum()
    if len(S) > 1:
        Dmask = Dc + np.eye(len(S)) * 1e9
        nn_other = Dmask.min(1)
        mean_other = Dc.sum(1) / (len(S) - 1)
    else:
        nn_other = mean_other = np.zeros(1)
    F = np.stack([
        wh.D[cur, S] / SCALE,
        wh.D[S, wh.depot] / SCALE,
        (xy[:, 0] - cxy[0]) / 700.0,
        (xy[:, 1] - cxy[1]) / 1500.0,
        xy[:, 0] / 700.0,
        xy[:, 1] / 1500.0,
        c_rem / n_rem,
        c_rem / 5.0,
        uniq / 3.0,
        (xy[:, 1] == cxy[1]).astype(float),
        nn_other / SCALE,
        mean_other / SCALE,
        np.full(len(S), n_rem / 20.0),
    ], 1).astype(np.float32)
    return idx, F


class QNet(nn.Module):
    def __init__(self, d=64, layers=2, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(NF, d), nn.ReLU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, F, mask):
        """F: (B, N, NF); mask: (B, N) True for real candidates. Returns Q (B, N)."""
        h = self.inp(F)
        h = self.enc(h, src_key_padding_mask=~mask)
        g = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        q = self.out(torch.cat([h, g[:, None].expand_as(h)], -1)).squeeze(-1)
        return q.masked_fill(~mask, -1e9)


def pad(feats):
    n = max(len(f) for f in feats)
    B = len(feats)
    X = np.zeros((B, n, NF), np.float32)
    M = np.zeros((B, n), bool)
    for i, f in enumerate(feats):
        X[i, :len(f)] = f
        M[i, :len(f)] = True
    return torch.from_numpy(X), torch.from_numpy(M)


def soft_value(q, mask, alpha):
    return alpha * torch.logsumexp(q.masked_fill(~mask, -1e9) / alpha, 1)


class Episode:
    def __init__(self, inst, wh):
        self.inst, self.wh = inst, wh
        self.cur = wh.depot
        self.rem = np.ones(inst.n, bool)
        self.seq, self.length = [], 0.0
        self.idx, self.F = featurize(inst, wh, self.cur, self.rem)

    def step(self, a):
        k = self.idx[a]
        s = int(self.inst.U[k])
        d = self.wh.D[self.cur, s]
        self.rem &= ~self.inst.cover[k]
        self.cur = s
        self.seq.append(s)
        done = not self.rem.any()
        if done:
            d += self.wh.D[s, self.wh.depot]
        self.length += d
        if not done:
            self.idx, self.F = featurize(self.inst, self.wh, self.cur, self.rem)
        return -d / SCALE, done


class Replay:
    def __init__(self, cap=60000, seed=0):
        self.cap, self.data, self.pos = cap, [], 0
        self.rng = np.random.default_rng(seed)

    def add(self, tr):
        if len(self.data) < self.cap:
            self.data.append(tr)
        else:
            self.data[self.pos] = tr
        self.pos = (self.pos + 1) % self.cap

    def sample(self, n):
        ids = self.rng.integers(len(self.data), size=n)
        return [self.data[i] for i in ids]


@torch.no_grad()
def rollout(net, insts, wh, alpha=None, rng=None):
    """Run a batch of episodes. alpha=None -> greedy; else sample from Boltzmann policy.
    Returns lengths, sequences and transitions."""
    eps = [Episode(i, wh) for i in insts]
    trans = []
    live = [e for e in eps if e.inst.n > 0]
    while live:
        X, M = pad([e.F for e in live])
        q = net(X, M)
        if alpha is None:
            acts = q.argmax(1).numpy()
        else:
            p = torch.softmax(q / alpha, 1).numpy().astype(np.float64)
            acts = [rng.choice(p.shape[1], p=pi / pi.sum()) for pi in p]
        nxt = []
        for e, a in zip(live, acts):
            F0 = e.F
            r, done = e.step(int(a))
            trans.append((F0, int(a), r, None if done else e.F))
            if not done:
                nxt.append(e)
        live = nxt
    return [e.length for e in eps], [e.seq for e in eps], trans


def train_softq(make_batch, wh, iters=3000, batch_eps=32, upd_per_iter=4, bs=128, lr=3e-4,
                alpha0=0.05, alpha1=0.003, tau=0.01, seed=0, log=print, eval_fn=None, eval_every=250,
                init=None):
    """init: optional state_dict to warm-start from (used for fine-tuning at a larger K)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net, tgt = QNet(), QNet()
    if init is not None:
        net.load_state_dict(init)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    buf = Replay(seed=seed)
    hist = []
    t0 = time.time()
    for it in range(iters):
        frac = it / max(1, iters - 1)
        alpha = alpha0 * (alpha1 / alpha0) ** frac          # anneal temperature
        insts = make_batch(batch_eps, rng)
        lens, _, trans = rollout(net, insts, wh, alpha=alpha, rng=rng)
        for tr in trans:
            buf.add(tr)
        if len(buf.data) < 2000:
            continue
        for _ in range(upd_per_iter):
            b = buf.sample(bs)
            X, M = pad([t[0] for t in b])
            a = torch.tensor([t[1] for t in b])
            r = torch.tensor([t[2] for t in b], dtype=torch.float32)
            nd = [i for i, t in enumerate(b) if t[3] is not None]
            v = torch.zeros(bs)
            if nd:
                with torch.no_grad():
                    Xn, Mn = pad([b[i][3] for i in nd])
                    # double soft-Q: online net picks the distribution, target net evaluates
                    qn_t = tgt(Xn, Mn)
                    qn_o = net(Xn, Mn)
                    pi = torch.softmax(qn_o / alpha, 1)
                    ent = -(pi * torch.log(pi.clamp(min=1e-12))).sum(1)
                    v[nd] = (pi * qn_t.masked_fill(~Mn, 0)).sum(1) + alpha * ent
            y = r + v
            q = net(X, M).gather(1, a[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(q, y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - tau).add_(tau * p)
        if it % eval_every == 0 or it == iters - 1:
            msg = f"  it {it:5d} alpha {alpha:.4f} train-len {np.mean(lens):7.1f} loss {float(loss):.4f} " \
                  f"t {time.time() - t0:5.0f}s"
            if eval_fn is not None:
                ev = eval_fn(net)
                msg += f" | eval {ev}"
                hist.append((it, ev))
            log(msg)
    return net, hist


@torch.no_grad()
def route_greedy(net, insts, wh, chunk=256):
    out = []
    for i in range(0, len(insts), chunk):
        l, s, _ = rollout(net, insts[i:i + chunk], wh)
        out.extend(zip(l, s))
    return out


@torch.no_grad()
def route_best_of(net, insts, wh, k=16, alpha=0.01, seed=0):
    rng = np.random.default_rng(seed)
    best = [l for l, _ in route_greedy(net, insts, wh)]
    for _ in range(k - 1):
        l, _, _ = rollout(net, insts, wh, alpha=alpha, rng=rng)
        best = [min(a, b) for a, b in zip(best, l)]
    return best
