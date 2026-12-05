"""Soft-Q measurement of the logged base-PPO run (no new training).

* Soft-Q router = the trained router in results/cache/softq_routing.pt, loaded read-only, greedy routing.
* Training graph: the seed-0 run is replayed. Its per-episode start and end layouts are also routed by Soft-Q
  on the episode's own 64 waves. The replay is checked against the saved run: same nearest-neighbour rewards
  and same final weights.
* Validation graph: every saved checkpoint, greedy 16 decisions from the unchanged Random/Class/Dedicated
  layouts, Soft-Q route length on the 96 synthetic validation waves. The best checkpoint is chosen here.
* Test graph: the same checkpoints on the real Aug-Oct test waves (all four layouts, Hybrid held out).
  Report only: never used to choose a checkpoint.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import ppo_logged as L
from whrl import config as C
from whrl.softq import QNet, route_greedy


def make_softq(ctx):
    net = QNet()
    net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt"))
    net.eval()
    return lambda insts: [l for l, _ in route_greedy(net, insts, ctx.wh)]


def softq_cost_fn(router):
    def f(env, st, waves):
        env.router = router
        try:
            return env.cost(st, waves)
        finally:
            env.router = None
    return f


def test_waves(ctx):
    W = ctx.ds.waves
    return [fw for w in W.waveNumber[W.split == "test"] if (fw := ctx.ds.filtered_wave(w))]


def eval_checkpoints(ctx, router, ck_dir, waves, layouts, wave_set, log=print):
    cost = softq_cost_fn(router)
    files = sorted(Path(ck_dir).glob("policy_ep*.pt"))
    base = {n: cost(ctx.envs[n], ctx.envs[n].reset(), waves) for n in layouts}
    rows = []
    for f in files:
        ep = int(f.stem.split("ep")[1])
        pol = L.load_policy(f)
        for n in layouts:
            st, noops = L.greedy_rollout(pol, ctx.envs[n], L.RUN["VAL_DECISIONS"])
            rows.append({"wave_set": wave_set, "episode": ep, "layout": n, "softq_LU": cost(ctx.envs[n], st, waves),
                         "unchanged_softq_LU": base[n], "noop_decisions": noops})
        last = rows[-len(layouts):]
        log(f"[{wave_set}] checkpoint ep {ep:4d}: " + "  ".join(f"{r['layout']} {r['softq_LU']:.1f}" for r in last))
    return pd.DataFrame(rows)


def summarise(df, layouts):
    """Wide table: one row per checkpoint, mean over `layouts` plus each layout."""
    d = df[df.layout.isin(layouts)]
    w = d.pivot_table(index="episode", columns="layout", values="softq_LU")
    b = d.groupby("layout").unchanged_softq_LU.first()
    out = pd.DataFrame({"episode": w.index, "mean_softq_LU": w[layouts].mean(1).values,
                        "unchanged_mean_softq_LU": float(b[layouts].mean())})
    for n in layouts:
        out[f"{n}_softq_LU"] = w[n].values
        out[f"{n}_unchanged_softq_LU"] = b[n]
    return out.reset_index(drop=True)
