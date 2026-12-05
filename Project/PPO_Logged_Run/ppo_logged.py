"""Logged re-run of the BASE PPO slotting agent (scripts/s4_slotting.py + whrl.slotting.train_ppo).

What is reused (read-only, never re-trained or overwritten):
  * results/cache/dataset.pkl   processed dataset + warehouse geometry
  * results/cache/demand.pkl    RBM demand model outputs: 19,115 RBM-generated synthetic waves
  * whrl.sim.Warehouse, whrl.slotting.SlotEnv / SlotPolicy / swap / features (simulator + base PPO)
  * results/cache/softq_routing.pt  trained Soft-Q router (only loaded for a post-hoc report table;
    the base PPO reward and checkpoint validation use the nearest-neighbour router, as in s4)

What is new (everything is written to PPO_Logged_Run/, nothing in results/ is touched):
  * train_ppo_logged(): line-for-line the base train_ppo() loop with logging added:
      - per episode: initial / final mean NN route length (LU) on that episode's fixed waves
      - per PPO update: policy loss, value loss, entropy (means over all minibatches of the update)
      - fixed-validation checkpoints at episode 0 (untrained), every 50 episodes and after the last
  * validation uses a fixed subset of the RBM waves that is excluded from the PPO training pool.
    Validation never touches the training RNG streams, so the training trajectory is the same as
    it would be without validation.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from whrl import config as C
from whrl.data import build_dataset
from whrl.sim import Warehouse
from whrl.slotting import SlotEnv, SlotPolicy, apply_action, apply_multi, multi_logprob, sample_multi

# --------------------------------------------------------------------------------------------
# Settings. Base-PPO values are copied from scripts/s4_slotting.py and the train_ppo() defaults
# that s4 does not override. Only EPISODES, VAL_* and the logging cadence are new.
# --------------------------------------------------------------------------------------------
BASE = dict(
    TOPN=30,                 # re-slotted references (s4)
    T=16,                    # decisions per episode (s4)
    n_waves=64,              # RBM waves per training episode, fixed within the episode (s4)
    train_pool_size=10000,   # RBM waves drawn into the training pool (s4)
    pool_rng_seed=123,       # rng used by s4 to draw the 96-wave selection set then the train pool
    lr=3e-4, epochs=4, clip=0.2, ent=0.01, perturb=6, update_every=8, minibatch=64,
    value_coef=0.5, grad_clip=1.0, m_swaps=1, gamma=1.0,   # train_ppo defaults (undiscounted returns)
    d_model=64, attn_heads=4,                               # SlotPolicy defaults
    train_layouts=["Random", "Class", "Dedicated"], heldout_layout="Hybrid",
    reward_router="nearest_neighbour", torch_threads=6,
)
RUN = dict(
    EPISODES=960,
    TRAIN_SEED=0,            # seed passed to the PPO loop (np.random.default_rng + torch.manual_seed)
    VAL_N_WAVES=96,          # same size as s4's selection set
    VAL_RNG_SEED=20261124,   # rng used to pick validation waves from waves NOT in the train pool
    VAL_EVERY=50,
    VAL_LAYOUTS=["Random", "Class", "Dedicated"],
    VAL_DECISIONS=16,
    VAL_ROUTER="nearest_neighbour",
    VAL_POLICY="greedy (argmax of policy logits)",
    VAL_START="unperturbed base layout",
    MA_WINDOW=20,
)


class Context:
    """Everything the run needs, built from the existing caches exactly as s4_slotting.py does."""

    def __init__(self, val_n=RUN["VAL_N_WAVES"], val_seed=RUN["VAL_RNG_SEED"]):
        torch.set_num_threads(BASE["torch_threads"])
        self.ds = ds = build_dataset()                      # loads results/cache/dataset.pkl
        self.wh = wh = Warehouse(ds.stops_xy)
        with open(C.CACHE / "demand.pkl", "rb") as f:
            dm = pickle.load(f)
        tr = ds.waves.waveNumber[ds.waves.split == "train"]  # Jan-Jul real waves only
        dem = Counter()
        for w in tr:
            for it, u in ds.wave_items[w]:
                dem[ds.items[it][0]] += u
        top = [r for r, _ in dem.most_common(BASE["TOPN"])]
        self.top_share = sum(dem[r] for r in top) / sum(dem.values())
        ri = [dm["refs"].index(r) for r in top]
        cooc = dm["cooc"][np.ix_(ri, ri)]
        freq = np.array([dem[r] for r in top], float)
        pool = [w for w in dm["synth_waves"] if w]           # RBM-generated synthetic waves
        self.pool_size = len(pool)
        # reproduce s4's draws so the training pool is the identical 10,000 RBM waves
        rng = np.random.default_rng(BASE["pool_rng_seed"])
        _s4_sel_idx = rng.choice(len(pool), 96, replace=False)            # s4 selection set (unused here)
        train_idx = rng.choice(len(pool), BASE["train_pool_size"], replace=False)
        # fixed validation subset: drawn only from RBM waves that are NOT in the training pool
        rest = np.setdiff1d(np.arange(len(pool)), train_idx)
        vrng = np.random.default_rng(val_seed)
        val_idx = np.sort(vrng.choice(rest, val_n, replace=False))
        assert len(np.intersect1d(val_idx, train_idx)) == 0
        self.train_idx, self.val_idx = train_idx, val_idx
        self.train_pool = [pool[k] for k in train_idx]
        self.val_waves = [pool[k] for k in val_idx]
        self.top, self.cooc, self.freq = top, cooc, freq
        self.envs = {n: SlotEnv(ds, wh, ds.layouts[n], top, cooc, freq) for n in C.LAYOUT_FILES}
        # unchanged-layout baseline on the validation waves (constant across the run)
        self.val_base = {n: self.envs[n].cost(self.envs[n].reset(), self.val_waves) for n in C.LAYOUT_FILES}


@torch.no_grad()
def greedy_rollout(pol, env, T):
    """Greedy policy rollout from the unperturbed base layout. Uses no random numbers."""
    iu = pol.iu.numpy()
    st = env.reset()
    n_noop = 0
    for t in range(T):
        R, P = env.features(st)
        lg, _ = pol(torch.from_numpy(R)[None], torch.from_numpy(P)[None], torch.tensor([t / T]))
        acts = sample_multi(lg[0], 1, greedy=True)
        n_noop += int(acts[0] >= iu.shape[1])
        st = apply_multi(env, st, acts, iu)
    return st, n_noop


def validate(pol, ctx, layouts=None, waves=None, T=RUN["VAL_DECISIONS"]):
    """Mean NN route length (LU) of the greedy-policy layout on the fixed validation waves."""
    layouts = layouts or RUN["VAL_LAYOUTS"]
    waves = ctx.val_waves if waves is None else waves
    torch_state = torch.get_rng_state()           # belt and braces: leave the training RNG untouched
    out = {}
    for n in layouts:
        st, n_noop = greedy_rollout(pol, ctx.envs[n], T)
        out[n] = ctx.envs[n].cost(st, waves)
        out[n + "_noops"] = n_noop
    torch.set_rng_state(torch_state)
    out["mean_LU"] = float(np.mean([out[n] for n in layouts]))
    return out


def train_ppo_logged(ctx, out_dir, episodes=RUN["EPISODES"], seed=RUN["TRAIN_SEED"],
                     val_every=RUN["VAL_EVERY"], log=print, log_every=10, episode_hook=None):
    """Base train_ppo() (whrl/slotting.py) with logging. Algorithmic lines are unchanged.

    episode_hook(episode, layout, start_state, end_state, waves): optional, called at the end of each episode
    to RECORD the episode's start/end layouts and waves (no computation inside the loop, so the training
    arithmetic is untouched). Used to measure the episodes with the Soft-Q router after training."""
    out_dir = Path(out_dir)
    ck_dir = out_dir / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    envs = [ctx.envs[n] for n in BASE["train_layouts"]]
    names = BASE["train_layouts"]
    wave_pool, T, n_waves = ctx.train_pool, BASE["T"], BASE["n_waves"]
    lr, epochs, clip, ent = BASE["lr"], BASE["epochs"], BASE["clip"], BASE["ent"]
    perturb, update_every, m_swaps = BASE["perturb"], BASE["update_every"], BASE["m_swaps"]

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pol = SlotPolicy(envs[0].N)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    iu = pol.iu.numpy()
    batch = []
    ep_rows, upd_rows, val_rows = [], [], []
    t0 = time.time()

    def checkpoint(ep_done):
        v = validate(pol, ctx)
        path = ck_dir / f"policy_ep{ep_done:04d}.pt"
        torch.save(pol.state_dict(), path)
        row = {"episode": ep_done, "val_mean_LU": v["mean_LU"],
               "baseline_mean_LU": float(np.mean([ctx.val_base[n] for n in RUN["VAL_LAYOUTS"]]))}
        for n in RUN["VAL_LAYOUTS"]:
            row[f"val_{n}_LU"] = v[n]
            row[f"baseline_{n}_LU"] = ctx.val_base[n]
            row[f"noops_{n}"] = v[n + "_noops"]
        row["n_updates_so_far"] = len(upd_rows)
        row["checkpoint_file"] = str(path.relative_to(out_dir))
        row["wall_s"] = time.time() - t0
        val_rows.append(row)
        log(f"[validation] after episode {ep_done:4d}: mean {v['mean_LU']:8.1f} LU "
            f"(unchanged layout {row['baseline_mean_LU']:8.1f} LU)  "
            + "  ".join(f"{n} {v[n]:.1f}" for n in RUN["VAL_LAYOUTS"]))

    checkpoint(0)                                     # untrained policy
    for ep in range(episodes):
        k_env = rng.integers(len(envs))
        env = envs[k_env]
        st = env.reset()
        n_pert = rng.integers(0, perturb + 1)
        for _ in range(n_pert):
            st = apply_action(env, st, rng.integers(iu.shape[1]), iu)
        waves = [wave_pool[k] for k in rng.choice(len(wave_pool), n_waves, replace=False)]
        c = c0 = env.cost(st, waves)
        st_start = st
        traj = []
        n_noop = 0
        for t in range(T):
            R, P = env.features(st)
            with torch.no_grad():
                lg, v = pol(torch.from_numpy(R)[None], torch.from_numpy(P)[None], torch.tensor([t / T]))
                acts = sample_multi(lg[0], m_swaps)
                lp, _ = multi_logprob(lg, torch.tensor([acts]))
            n_noop += int(acts[0] >= iu.shape[1])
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
        ep_rows.append({"episode": ep + 1, "layout": names[k_env], "n_perturb_swaps": int(n_pert),
                        "initial_mean_LU": c0, "final_mean_LU": c, "reduction_LU": c0 - c,
                        "reduction_pct": (c0 - c) / c0 * 100, "noop_decisions": n_noop,
                        "wall_s": time.time() - t0})
        if episode_hook is not None:
            episode_hook(ep + 1, names[k_env], st_start, st, waves)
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
            pl, vl, hl, tl, nmb = 0.0, 0.0, 0.0, 0.0, 0
            for _ in range(epochs):
                for idx in torch.randperm(len(batch)).split(64):
                    lg, v = pol(R[idx], P[idx], tf[idx])
                    lp, H = multi_logprob(lg, A[idx])
                    ratio = torch.exp(lp - LP[idx])
                    # identical to base: loss = policy + 0.5 * value - ent * entropy
                    pol_loss = -torch.min(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx]).mean()
                    val_loss = ((v - RET[idx]) ** 2).mean()
                    loss = pol_loss + 0.5 * val_loss - ent * H.mean()
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                    opt.step()
                    pl += float(pol_loss); vl += float(val_loss); hl += float(H.mean()); tl += float(loss); nmb += 1
            upd_rows.append({"update": len(upd_rows) + 1, "after_episode": ep + 1, "n_samples": len(batch),
                             "n_minibatches": nmb, "policy_loss": pl / nmb, "value_loss": vl / nmb,
                             "entropy": hl / nmb, "total_loss": tl / nmb})
            batch = []
        if (ep + 1) % log_every == 0:
            last = ep_rows[-log_every:]
            log(f"episode {ep + 1:4d}/{episodes}  mean reduction (last {log_every}) "
                f"{np.mean([r['reduction_LU'] for r in last]):7.1f} LU  "
                f"t {time.time() - t0:6.0f}s")
        if (ep + 1) % val_every == 0 or ep + 1 == episodes:
            checkpoint(ep + 1)

    ep_df, upd_df, val_df = pd.DataFrame(ep_rows), pd.DataFrame(upd_rows), pd.DataFrame(val_rows)
    # best = lowest mean validation distance; ties broken by the earliest episode
    b = int(val_df.val_mean_LU.values.argmin())
    val_df["is_best"] = False
    val_df.loc[b, "is_best"] = True
    best_ep = int(val_df.episode[b])
    best_state = torch.load(ck_dir / f"policy_ep{best_ep:04d}.pt")
    torch.save(best_state, out_dir / "checkpoints" / "best_policy.pt")
    torch.save(pol.state_dict(), out_dir / "checkpoints" / "final_policy.pt")
    ma = RUN["MA_WINDOW"]
    ep_df[f"reduction_LU_MA{ma}"] = ep_df.reduction_LU.rolling(ma, min_periods=ma).mean()
    return pol, ep_df, upd_df, val_df, time.time() - t0


def load_policy(path, N=30):
    p = SlotPolicy(N)
    p.load_state_dict(torch.load(path))
    p.eval()
    return p


def posthoc_eval(ctx, policies: dict, include_test=True, include_softq=True, log=print):
    """Report-only evaluation AFTER checkpoint selection. Nothing here feeds back into selection.

    * all four layouts (Hybrid = held-out layout) on the synthetic validation waves, NN router
    * same layouts routed by the trained Soft-Q router (loaded read-only)
    * real August-October test waves, NN router
    """
    rows = []
    layouts = list(C.LAYOUT_FILES)
    layouts_states = {}
    for n in layouts:
        env = ctx.envs[n]
        layouts_states[(n, "unchanged layout")] = env.reset()
        for name, pol in policies.items():
            layouts_states[(n, name)] = greedy_rollout(pol, env, RUN["VAL_DECISIONS"])[0]
    sets = [("synthetic validation (RBM, 96 waves)", "nearest_neighbour", ctx.val_waves, None)]
    if include_softq:
        from whrl.softq import QNet, route_greedy
        net = QNet(); net.load_state_dict(torch.load(C.CACHE / "softq_routing.pt")); net.eval()
        sq = lambda insts: [l for l, _ in route_greedy(net, insts, ctx.wh)]
        sets.append(("synthetic validation (RBM, 96 waves)", "soft_q (trained, read-only)", ctx.val_waves, sq))
    if include_test:
        W = ctx.ds.waves
        test = [w for w in W.waveNumber[W.split == "test"]]
        test_waves = [fw for w in test if (fw := ctx.ds.filtered_wave(w))]
        sets.append((f"real Aug-Oct test ({len(test_waves)} waves)", "nearest_neighbour", test_waves, None))
    for wave_set, router_name, waves, router in sets:
        for n in layouts:
            env = ctx.envs[n]
            env.router = router
            for (ln, lab), st in layouts_states.items():
                if ln != n:
                    continue
                rows.append({"wave_set": wave_set, "router": router_name, "layout": n,
                             "role": "held-out" if n == BASE["heldout_layout"] else "training layout",
                             "layout_source": lab, "mean_route_LU": env.cost(st, waves)})
            env.router = None
        log(f"post-hoc: done {wave_set} / {router_name}")
    return pd.DataFrame(rows)


def run_config(ctx, extra=None):
    import platform
    cfg = {"description": "Logged re-run of the base PPO slotting agent (single continuous run).",
           "base_settings": BASE, "run_settings": RUN,
           "note_on_original_run": ("The original base policy (results/slotting_results.json) was trained "
                                    "as 320 episodes with seed 0 then a 640-episode warm restart with "
                                    "seed 1. This run trains 960 episodes continuously from scratch with "
                                    "seed 0; all other base settings are unchanged."),
           "top_refs": ctx.top, "top_share_units": ctx.top_share,
           "rbm_pool_size": ctx.pool_size,
           "train_pool_size": len(ctx.train_idx),
           "validation_wave_indices_into_rbm_pool": ctx.val_idx.tolist(),
           "validation_data": "SYNTHETIC: RBM-generated waves from results/cache/demand.pkl, excluded "
                              "from the PPO training pool (asserted disjoint).",
           "validation_baseline_LU": ctx.val_base,
           "test_waves_used_for_selection": False,
           "python": sys.version, "platform": platform.platform(),
           "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
           "torch_num_threads": torch.get_num_threads()}
    if extra:
        cfg.update(extra)
    return cfg
