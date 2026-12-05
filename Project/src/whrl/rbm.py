"""Stage 4: energy-based demand model.

A Bernoulli-Bernoulli restricted Boltzmann machine over reference-level wave contents,
    E(v, h) = -a^T v - b^T h - v^T W h,
trained with persistent contrastive divergence. Synthetic waves are produced by Gibbs
sampling the references, then sampling each reference's sizes and units from its own
historical 'blocks' (the size/unit pattern it had in a real training wave). That second step
addresses the mismatch between reference-level demand and reference-size-level layouts.
"""
from __future__ import annotations

import numpy as np
import torch

MAX_UNITS = 30


class RBM(torch.nn.Module):
    def __init__(self, nv, nh=64, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W = torch.nn.Parameter(0.01 * torch.randn(nv, nh, generator=g))
        self.a = torch.nn.Parameter(torch.zeros(nv))
        self.b = torch.nn.Parameter(torch.zeros(nh))

    def free_energy(self, v):
        return -(v @ self.a) - torch.nn.functional.softplus(v @ self.W + self.b).sum(1)

    def ph(self, v):
        return torch.sigmoid(v @ self.W + self.b)

    def pv(self, h):
        return torch.sigmoid(h @ self.W.T + self.a)

    @torch.no_grad()
    def gibbs(self, v, k=1):
        for _ in range(k):
            h = torch.bernoulli(self.ph(v))
            v = torch.bernoulli(self.pv(h))
        return v


@torch.no_grad()
def pseudo_log_likelihood(rbm: RBM, v: torch.Tensor) -> float:
    """Exact pseudo-log-likelihood per wave: sum_i log P(v_i | v_-i).

    For a binary RBM, log P(v_i | v_-i) = log sigmoid(F(v with bit i flipped) - F(v)).
    Deterministic (no sampling), so monitoring it does not change the training RNG stream.
    """
    n, d = v.shape
    fe = rbm.free_energy(v)                                   # (n,)
    tot = torch.zeros(n)
    for i in range(d):
        vf = v.clone()
        vf[:, i] = 1 - vf[:, i]
        tot += torch.nn.functional.logsigmoid(rbm.free_energy(vf) - fe)
    return float(tot.mean())


@torch.no_grad()
def rbm_metrics(rbm: RBM, v: torch.Tensor) -> dict:
    """Deterministic diagnostics: mean-field reconstruction BCE / error, free energy, PLL."""
    pv = rbm.pv(rbm.ph(v)).clamp(1e-6, 1 - 1e-6)
    bce = -(v * pv.log() + (1 - v) * (1 - pv).log()).sum(1).mean()
    # thresholded reconstruction: references wrongly added or dropped per wave
    err = ((pv > 0.5).float() != v).float().sum(1).mean()
    return {"recon_bce": float(bce), "recon_bit_errors": float(err),
            "free_energy": float(rbm.free_energy(v).mean()),
            "pll": pseudo_log_likelihood(rbm, v)}


def train_rbm(V: np.ndarray, nh=64, epochs=300, lr=3e-3, batch=128, k=5, seed=0, log=print,
              V_val: np.ndarray | None = None, monitor_every: int = 5):
    """Train with persistent CD-k. Per-epoch diagnostics are stored in ``rbm.history``.

    Diagnostics use no random numbers, so the trained weights are identical with or
    without monitoring.
    """
    torch.manual_seed(seed)
    V = torch.tensor(V, dtype=torch.float32)
    Vv = None if V_val is None else torch.tensor(V_val, dtype=torch.float32)
    hist = {"epoch": [], "cd_loss": [], "weight_norm": [],
            "train": {"recon_bce": [], "recon_bit_errors": [], "free_energy": [], "pll": []},
            "val": {"recon_bce": [], "recon_bit_errors": [], "free_energy": [], "pll": []}}
    rbm = RBM(V.shape[1], nh, seed)
    p = V.mean(0).clamp(1e-3, 1 - 1e-3)
    with torch.no_grad():
        rbm.a.copy_(torch.log(p / (1 - p)))
    opt = torch.optim.Adam(rbm.parameters(), lr=lr)
    chains = torch.bernoulli(p.expand(batch, -1).clone())
    for ep in range(epochs):
        perm = torch.randperm(len(V))
        tot = 0.0
        for i in range(0, len(V), batch):
            vb = V[perm[i:i + batch]]
            chains = rbm.gibbs(chains, k)                      # persistent chains (PCD)
            loss = rbm.free_energy(vb).mean() - rbm.free_energy(chains[:len(vb)]).mean()
            loss = loss + 1e-4 * (rbm.W ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(vb)
        if ep % monitor_every == 0 or ep == epochs - 1:
            hist["epoch"].append(ep)
            hist["cd_loss"].append(tot / len(V))
            hist["weight_norm"].append(float(rbm.W.detach().norm()))
            for key, data in (("train", V), ("val", Vv)):
                if data is None:
                    continue
                for m, x in rbm_metrics(rbm, data).items():
                    hist[key][m].append(x)
        if ep % 50 == 0 or ep == epochs - 1:
            msg = f"  rbm epoch {ep:4d} cd-loss {tot / len(V):+.4f}"
            if hist["train"]["pll"]:
                msg += (f"  recon-bce {hist['train']['recon_bce'][-1]:.3f}"
                        f"  PLL train {hist['train']['pll'][-1]:.3f}")
                if Vv is not None:
                    msg += f" val {hist['val']['pll'][-1]:.3f}"
            log(msg)
    rbm.history = hist
    return rbm


@torch.no_grad()
def sample_ref_sets(rbm: RBM, n, burn=1000, thin=20, chains=500, seed=0, init=None):
    torch.manual_seed(seed)
    nv = rbm.a.shape[0]
    v = torch.bernoulli(torch.sigmoid(rbm.a).expand(chains, nv).clone()) if init is None else init.clone()
    v = rbm.gibbs(v, burn)
    out = []
    while sum(len(o) for o in out) < n:
        v = rbm.gibbs(v, thin)
        out.append(v.clone())
    S = torch.cat(out)[:n].numpy().astype(bool)
    return S


class WaveSampler:
    """Turns reference sets into full waves [(item, units)] using historical blocks."""

    def __init__(self, ds, train_waves, refs):
        self.refs = refs
        self.ref_idx = {r: i for i, r in enumerate(refs)}
        blocks = {i: [] for i in range(len(refs))}
        for w in train_waves:
            by_ref = {}
            for it, u in ds.wave_items[w]:
                r = ds.items[it][0]
                if r in self.ref_idx:
                    by_ref.setdefault(self.ref_idx[r], []).append((it, u))
            for r, blk in by_ref.items():
                blocks[r].append(tuple(blk))
        self.blocks = blocks
        # wave size in units is set by cart capacity in the WMS (median 24, max 30), almost
        # independent of content (corr 0.12 with #references), so it is sampled separately
        self.unit_targets = np.array([sum(u for _, u in ds.wave_items[w]) for w in train_waves])

    def waves_from_sets(self, S, seed=0):
        rng = np.random.default_rng(seed)
        waves = []
        for row in S:
            rs = [r for r in np.flatnonzero(row) if self.blocks[r]]
            if not rs:
                continue
            agg = {}
            for r in rs:
                for it, u in self.blocks[r][rng.integers(len(self.blocks[r]))]:
                    agg[it] = agg.get(it, 0) + u
            T = int(self.unit_targets[rng.integers(len(self.unit_targets))])
            keys = list(agg)
            while sum(agg.values()) > T and len(agg) > 1:     # trim to cart capacity:
                mx = max(agg.values())                         # reduce multiplicity first,
                top = [k for k in keys if agg[k] == mx]        # drop items only if all are 1
                k = top[rng.integers(len(top))]
                agg[k] -= 1
                if agg[k] == 0:
                    del agg[k]; keys.remove(k)
            while sum(agg.values()) < T:                       # fill cart with more units
                k = keys[rng.integers(len(keys))]
                agg[k] += 1
            waves.append(sorted(agg.items()))
        return waves


def ref_matrix(ds, waves, refs):
    idx = {r: i for i, r in enumerate(refs)}
    V = np.zeros((len(waves), len(refs)), dtype=np.float32)
    for k, w in enumerate(waves):
        for it, _ in ds.wave_items[w]:
            r = ds.items[it][0]
            if r in idx:
                V[k, idx[r]] = 1
    return V


def validation_metrics(real: np.ndarray, synth: np.ndarray):
    """Compare binary wave matrices on wave size, product frequency and co-occurrence."""
    from scipy.stats import ks_2samp, pearsonr
    out = {}
    sr, ss = real.sum(1), synth.sum(1)
    out["wave_refs_mean_real"], out["wave_refs_mean_synth"] = float(sr.mean()), float(ss.mean())
    out["wave_refs_KS"] = float(ks_2samp(sr, ss).statistic)
    fr, fs = real.mean(0), synth.mean(0)
    out["freq_pearson"] = float(pearsonr(fr, fs)[0])
    Cr = (real.T @ real) / len(real)
    Cs = (synth.T @ synth) / len(synth)
    iu = np.triu_indices(real.shape[1], 1)
    out["cooc_pearson"] = float(pearsonr(Cr[iu], Cs[iu])[0])
    # co-occurrence beyond independence (lift structure): correlation of covariances
    Vr = Cr - np.outer(fr, fr)
    Vs = Cs - np.outer(fs, fs)
    out["cov_pearson"] = float(pearsonr(Vr[iu], Vs[iu])[0])
    top = np.argsort(-Cr[iu])[:200]
    out["top200_pairs_pearson"] = float(pearsonr(Cr[iu][top], Cs[iu][top])[0])
    return out
