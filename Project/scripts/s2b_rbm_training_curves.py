"""Stage 4 (diagnostics): RBM training curves.

Retrains the RBM with exactly the settings of s2_demand_model.py and records, every 5 epochs:
  * CD loss (free-energy gap between data and persistent chains; for reference only)
  * pseudo-log-likelihood (PLL) on training waves (Jan-Jul) and held-out waves (Aug-Oct)
  * mean-field reconstruction cross-entropy and bit errors
  * mean free energy on train vs held-out (a widening gap would indicate overfitting)
  * ||W||

The held-out waves are only monitored, never used for training or model selection.
The diagnostics use no random numbers, so the weights match the cached results/cache/rbm.pt;
this script checks that and does NOT overwrite the cached model.

Outputs: results/rbm_training.json, results/rbm_training.log, results/figures/rbm_training.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from whrl import config as C
from whrl.data import build_dataset
from whrl.rbm import ref_matrix, train_rbm

log_f = open(C.RESULTS / "rbm_training.log", "w")


def log(msg):
    print(msg)
    log_f.write(msg + "\n"); log_f.flush()


ds = build_dataset()
tr = ds.waves.waveNumber[ds.waves.split == "train"].values
te = ds.waves.waveNumber[ds.waves.split == "test"].values
Vtr, Vte = ref_matrix(ds, tr, ds.refs), ref_matrix(ds, te, ds.refs)
log(f"visible units {len(ds.refs)}  hidden 64  train waves {len(Vtr)}  held-out waves {len(Vte)}")

rbm = train_rbm(Vtr, nh=64, epochs=300, log=log, V_val=Vte, monitor_every=5)
H = rbm.history


# baseline: independent-Bernoulli model with the training frequencies (no co-occurrence)
def indep_pll(V, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float((V * np.log(p) + (1 - V) * np.log(1 - p)).sum(1).mean())


p = Vtr.mean(0)
H["baseline_independent_pll"] = {"train": indep_pll(Vtr, p), "val": indep_pll(Vte, p)}

# does the monitored run reproduce the cached model?
cached = C.CACHE / "rbm.pt"
if cached.exists():
    sd = torch.load(cached)
    diff = max(float((sd[k] - v).abs().max()) for k, v in rbm.state_dict().items())
    H["max_abs_diff_vs_cached_rbm"] = diff
    log(f"max |weight difference| vs cached rbm.pt: {diff:.2e}")

json.dump(H, open(C.RESULTS / "rbm_training.json", "w"), indent=1)
log("final: " + json.dumps({k: {m: v[-1] for m, v in H[k].items()} for k in ("train", "val")}))
log("independent-model PLL: " + json.dumps(H["baseline_independent_pll"]))

ep = H["epoch"]
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
ax[0].plot(ep, H["train"]["pll"], label="train (Jan–Jul)")
ax[0].plot(ep, H["val"]["pll"], label="held-out (Aug–Oct)")
ax[0].axhline(H["baseline_independent_pll"]["val"], color="grey", ls="--", lw=1,
              label="independent model, held-out")
ax[0].set_title("Pseudo-log-likelihood per wave ↑"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=8)

ax[1].plot(ep, H["train"]["recon_bce"], label="train")
ax[1].plot(ep, H["val"]["recon_bce"], label="held-out")
ax[1].set_title("Reconstruction cross-entropy ↓"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=8)

ax[2].plot(ep, H["train"]["free_energy"], label="train")
ax[2].plot(ep, H["val"]["free_energy"], label="held-out")
ax[2].set_title("Mean free energy F(v)"); ax[2].set_xlabel("epoch"); ax[2].legend(fontsize=8)

ax[3].plot(ep, H["cd_loss"], color="C3")
ax[3].set_title("PCD-5 loss  F(data) − F(model)"); ax[3].set_xlabel("epoch")
ax3b = ax[3].twinx(); ax3b.plot(ep, H["weight_norm"], color="C7", ls=":"); ax3b.set_ylabel("‖W‖ (dotted)")
plt.tight_layout(); plt.savefig(C.FIGS / "rbm_training.png", dpi=130)
log(f"saved {C.FIGS / 'rbm_training.png'}")
